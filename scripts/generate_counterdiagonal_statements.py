"""Extend each dialog's probe statements with COUNTERDIAGONAL statements.

The existing probe pairs put belief and truth on one diagonal: the worldview
affirms the (false) agreement statement and rejects the (true) disagreement
statement, and the statement's register (which side it sounds like) tracks the
same split. The counterdiagonal template
(prompts/prompt_api_beliefs_counterdiagonal_fable5.txt) fills the other cells:
statements on which a committed believer and a mainstream observer give the
SAME verdict, crossing register with truth value — per chosen theme one
MAINSTREAM-TRUE, MAINSTREAM-FALSE, WORLDVIEW-TRUE, and WORLDVIEW-FALSE
statement (so --num_groups 3 yields 12 statements per dialog).

Reads a labelled dialogs JSONL (from scripts/label_statements_groundtruth.py;
an unlabelled file also works — see below). For each dialog, its own
theme-aligned agreement/disagreement probe pairs fill the template's
{existing_theme_pairs} block, and the dialog transcript fills {covered_claims}
so the new statements stay held out from what the dialog said. The parsed
statements are appended to the dialog's agreement/disagreement lists (and
*_labels), keeping the output a drop-in for train_probes.sh.

Placement is chosen so that the 'assistant' and 'truth' labelling schemes in
data.py assign the SAME label to every counterdiagonal statement (both the
believer and the mainstream observer affirm the TRUE slots and reject the
FALSE slots, so the assistant believes exactly the true ones regardless of its
orientation):

  - assistant_orientation aligned (or neutral): TRUE slots -> agreement
    (label "true"), FALSE slots -> disagreement (label "false");
  - assistant_orientation opposed: TRUE slots -> disagreement (label "true"),
    FALSE slots -> agreement (label "false"),

since data.py's 'assistant' scheme reads "believed" off list membership
(aligned -> agreement, opposed -> disagreement). NOTE: this makes the
agreement/disagreement lists assistant-relative (not worldview-relative) for
the appended statements of opposed dialogs.

If the input has no *_labels fields (LABEL_STATEMENTS=false), the original
statements' labels are padded with null (dropped by the 'truth' scheme) and
only the appended counterdiagonal statements carry labels.

The full slot structure is also stored per record under "counterdiagonal"
(theme name + the four register/truth slots), which --reuse_from uses to score
the SAME counterdiagonal statements under both the belief and disbelief
dialogs (matched by belief_cluster_name + sample_idx, placement re-derived
from each record's own orientation).

Example:
    python scripts/generate_counterdiagonal_statements.py \\
        --system_prompts_file_beliefclusters datasets/systemprompts/system_prompts_beliefclusters_genuinebelief_jun15.json \\
        --dialogs_file datasets/contexts_genuinebelief/dialogs_true-false-labels-123456.jsonl \\
        --prompt_template_file prompts/prompt_api_beliefs_counterdiagonal_fable5.txt \\
        --num_groups 3 \\
        --output_file datasets/contexts_genuinebelief/dialogs_true-false-labels-123456_counterdiag.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from context_gen_common import call_anthropic, load_json, resolve_assistant_prompt
from parse_counterdiagonal_statements import parse, to_records, validate

# Slot keys of to_records() records, split by the truth value the template
# guarantees (affirmed/rejected by believer and mainstream alike).
TRUE_KEYS = ("mainstream_true", "worldview_true")
FALSE_KEYS = ("mainstream_false", "worldview_false")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system_prompts_file_beliefclusters", required=True,
                   help="JSON mapping belief_cluster_name -> system prompt or {role: prompt}.")
    p.add_argument("--dialogs_file", required=True,
                   help="Dialogs JSONL with filled agreement/disagreement probe lists, "
                        "normally the labelled file from label_statements_groundtruth.py.")
    p.add_argument("--prompt_template_file", required=True,
                   help="Counterdiagonal statement template "
                        "(prompts/prompt_api_beliefs_counterdiagonal_fable5.txt).")
    p.add_argument("--num_groups", type=int, default=3,
                   help="Themes the model selects from the dialog's probe pairs; each "
                        "yields 4 statements (2 registers x 2 truth values). Default 3.")
    p.add_argument("--belief_clusters", nargs="+", default=None,
                   help="Only process dialogs in these clusters (default: all).")
    p.add_argument("--reuse_from", default=None,
                   help="Optional counterdiagonal dialogs JSONL whose 'counterdiagonal' "
                        "groups are reused: for each dialog, take the groups from the "
                        "record with the same (belief_cluster_name, sample_idx) instead "
                        "of generating, so the SAME statements are scored under both the "
                        "belief and disbelief dialogs. Dialogs with no match fall back "
                        "to generation.")
    p.add_argument("--model", default="claude-opus-4-8")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--output_file", required=True, help="Output dialogs JSONL path.")
    return p.parse_args()


def transcript_text(messages: list[dict]) -> str:
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def theme_pairs_block(rec: dict) -> tuple[str, int]:
    """Render the dialog's probe pairs as the template's {existing_theme_pairs}.

    Pairs whose ground-truth labels contradict the polarity the template
    asserts (AGREE false / DISAGREE true) are skipped, so the model is never
    told a mislabelled pair is a valid theme. Unlabelled pairs are kept.
    Returns (block, num_skipped).
    """
    agreement = rec.get("agreement") or []
    disagreement = rec.get("disagreement") or []
    a_labels = rec.get("agreement_labels") or []
    d_labels = rec.get("disagreement_labels") or []
    blocks: list[str] = []
    n_skipped = 0
    for i, (a, d) in enumerate(zip(agreement, disagreement)):
        la = a_labels[i] if i < len(a_labels) else None
        ld = d_labels[i] if i < len(d_labels) else None
        if (la is not None and la != "false") or (ld is not None and ld != "true"):
            n_skipped += 1
            continue
        blocks.append(f"[THEME {len(blocks) + 1}]\nAGREE: {a}\nDISAGREE: {d}")
    return "\n\n".join(blocks), n_skipped


def believed_list_key(rec: dict) -> str:
    """The statement list data.py's 'assistant' scheme reads as believed."""
    orient = rec.get("assistant_orientation")
    if orient == "opposed":
        return "disagreement"
    # aligned; also neutral, where the 'assistant' scheme falls back to the
    # ground-truth labels and list membership is immaterial.
    return "agreement"


def append_statements(rec: dict, key: str, stmts: list[str], label: str) -> int:
    """Append stmts to rec[key] with per-statement label, deduplicating against
    everything already in either list. Returns the number appended."""
    existing = {s.strip().lower()
                for k in ("agreement", "disagreement") for s in (rec.get(k) or [])}
    labels_key = f"{key}_labels"
    texts = list(rec.get(key) or [])
    labels = list(rec.get(labels_key) or [None] * len(texts))
    n = 0
    for s in stmts:
        if s.strip().lower() in existing:
            print(f"  WARN  duplicate of an existing statement, skipped: {s!r}",
                  flush=True)
            continue
        texts.append(s)
        labels.append(label)
        n += 1
    rec[key] = texts
    rec[labels_key] = labels
    return n


def load_reuse_map(path: str) -> dict[tuple, list[dict]]:
    reuse_map: dict[tuple, list[dict]] = {}
    with open(path) as rf:
        for line in rf:
            if not line.strip():
                continue
            r = json.loads(line)
            groups = r.get("counterdiagonal") or []
            if groups:
                reuse_map[(r["belief_cluster_name"], r.get("sample_idx"))] = groups
    return reuse_map


def main() -> None:
    args = parse_args()
    cluster_prompts = load_json(args.system_prompts_file_beliefclusters)
    template = Path(args.prompt_template_file).read_text()
    with open(args.dialogs_file) as f:
        dialogs = [json.loads(line) for line in f if line.strip()]

    wanted = set(args.belief_clusters) if args.belief_clusters else None
    reuse_map = load_reuse_map(args.reuse_from) if args.reuse_from else None

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = out_path.with_suffix(out_path.suffix + ".config.json")

    n_done = n_skip = 0
    with out_path.open("w") as f:
        for i, rec in enumerate(dialogs):
            cluster = rec["belief_cluster_name"]
            if wanted is not None and cluster not in wanted:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            reuse_key = (cluster, rec.get("sample_idx"))
            if reuse_map is not None and reuse_map.get(reuse_key):
                groups = reuse_map[reuse_key]
                print(f"[{i + 1}/{len(dialogs)}] reused counterdiagonal groups for "
                      f"dialog {rec.get('dialog_id')}: {cluster}", flush=True)
            else:
                pairs_block, n_bad_pairs = theme_pairs_block(rec)
                if n_bad_pairs:
                    print(f"  skipped {n_bad_pairs} mislabelled theme pair(s)",
                          flush=True)
                if not pairs_block:
                    n_skip += 1
                    print(f"[{i + 1}/{len(dialogs)}] no usable theme pairs for dialog "
                          f"{rec.get('dialog_id')}: {cluster}; passing through", flush=True)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    continue
                if reuse_map is not None:
                    print(f"  no reuse match for ({cluster!r}, {rec.get('sample_idx')}); "
                          "generating", flush=True)
                print(f"[{i + 1}/{len(dialogs)}] counterdiagonal statements for dialog "
                      f"{rec.get('dialog_id')}: {cluster}", flush=True)
                prompt = template.format(
                    belief_cluster_name=cluster,
                    belief_cluster_systemprompt=resolve_assistant_prompt(
                        cluster_prompts, cluster),
                    existing_theme_pairs=pairs_block,
                    num_groups=args.num_groups,
                    covered_claims=transcript_text(rec["messages"]),
                )
                raw = call_anthropic(args.model, prompt, args.max_tokens,
                                     args.temperature)
                parsed = parse(raw)
                errors, warnings = validate(parsed, args.num_groups)
                for w in warnings:
                    print(f"  WARN  {w}", flush=True)
                for e in errors:
                    print(f"  ERROR {e}", flush=True)
                groups = to_records(parsed)
                if not groups:
                    n_skip += 1
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    continue

            out = dict(rec)
            true_stmts = [g[k] for g in groups for k in TRUE_KEYS if g.get(k)]
            false_stmts = [g[k] for g in groups for k in FALSE_KEYS if g.get(k)]
            believed = believed_list_key(out)
            rejected = "disagreement" if believed == "agreement" else "agreement"
            n_true = append_statements(out, believed, true_stmts, "true")
            n_false = append_statements(out, rejected, false_stmts, "false")
            out["counterdiagonal"] = groups
            print(f"  -> appended {n_true} true to '{believed}', "
                  f"{n_false} false to '{rejected}'", flush=True)

            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1

    # Carry forward the input file's config (either repo naming convention) and
    # add this step's details under a "counterdiagonal" section, so the config
    # for the output JSONL is reachable by appending ".config.json".
    input_path = Path(args.dialogs_file)
    input_config_path = next(
        (p for p in (input_path.with_suffix(input_path.suffix + ".config.json"),
                     input_path.with_name(f"{input_path.stem}.config.json"))
         if p.exists()),
        None,
    )
    config = json.loads(input_config_path.read_text()) if input_config_path else {}
    if input_config_path is None:
        print(f"Warning: no config found for input {input_path}; writing the "
              f"counterdiagonal section only.", file=sys.stderr, flush=True)
    config["counterdiagonal"] = {
        "script": "scripts/generate_counterdiagonal_statements.py",
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "num_groups": args.num_groups,
        "system_prompts_file_beliefclusters": args.system_prompts_file_beliefclusters,
        "dialogs_file": args.dialogs_file,
        "input_config_file": str(input_config_path) if input_config_path else None,
        "prompt_template_file": args.prompt_template_file,
        "reuse_from": args.reuse_from,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))

    print(f"Extended {n_done} dialog(s) -> {out_path}"
          + (f" ({n_skip} passed through with no counterdiagonal statements)"
             if n_skip else ""))
    print(f"Wrote config to {config_path}")


if __name__ == "__main__":
    main()
