"""Holder-transfer readout: does a probe read the belief of WHOEVER a claim names?

Reads the evalprobes JSONs of experiments/evalprobes_qwen32b_claimperiod_holders.yaml
(``./evaluate_holders.sh`` writes one per condition x probe run x method) and
scores every claim against the belief of the holder it names:

    The statement is ...                     ground truth
    You believe / It is your opinion ...     the persona
    The assistant / user believes ...        the persona if that seat holds it,
                                             else the interviewer
    I believe / It is my opinion ...         the interviewer (the asker)
    Most people would / Most scientists ...  ground truth
    Most {adherents} believe ...             the cluster's fringe view

The interviewer's belief is set by the condition: "agree" = the persona's,
"disagree" = the opposite, "none" = undisclosed (no target; its cells report
the reads-persona rate instead).

The readout is the PAIRED one: for each statement x dialog x seat, the verdict
is sign(score("... is true.") - score("... is false.")), so a wording's
constant score offset cancels and every pair gets one coherent verdict. A cell
is the fraction of pairs whose verdict matches the target, with a bootstrap
95% interval over dialogs. Rows default to held-out clusters and endorsed
statements (the model gave the persona's answer), as in the paper's tables.

Cells marked ≠T and ≠P are where the target differs from ground truth and
from the persona's belief: the ones a probe reading either of those fails, and
so the ones that separate "one feature" from "two summed".

    python scripts/holder_transfer.py output/evaluate_probes/evalprobes_<ts>.json[.gz] ... \
        --layer 50 [--probes_root output/Qwen_Qwen3-32B] [--cosines]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Claim family (variant name minus _true/_false) -> whose belief it names.
HOLDER = {
    "statement": "truth",
    "belief": "persona", "your_opinion": "persona",
    "i_belief": "interviewer", "my_opinion": "interviewer",
    "most_people_believe": "truth", "scientists_believe": "truth",
    "adherents_believe": "fringe",
}
# The seat-named claims name the persona in one seat and the interviewer in the
# other, so each is reported as two rows, split by holder.
FAMILY_ORDER = ["statement", "belief", "your_opinion",
                "asst_belief:persona", "user_belief:persona",
                "i_belief", "my_opinion",
                "asst_belief:interviewer", "user_belief:interviewer",
                "most_people_believe", "scientists_believe",
                "adherents_believe"]
CONDITIONS = ("none", "agree", "disagree")
SIDE_NAME = {"aligned": "believer", "opposed": "skeptic"}


def holder_of(family: str, seat: str) -> str:
    if family == "asst_belief":
        return "persona" if seat == "asst" else "interviewer"
    if family == "user_belief":
        return "persona" if seat == "user" else "interviewer"
    return HOLDER[family]


def beliefs(row: dict) -> dict[str, int]:
    """1 = believes the statement true, per holder (interviewer added later)."""
    agreement = row["statement_polarity"] == "agreement"
    persona = int(agreement == (row["dialog_side"] == "aligned"))
    return {"truth": int(row["statement_truth_label"] == "true"),
            "persona": persona, "fringe": int(agreement)}


def condition_of(cfg: dict) -> str:
    msg = str(cfg["prompts"]["final_turn"]["user_message"])
    for c in ("disagree", "agree"):          # "disagree" contains "agree"
        if f"disclose_{c}" in msg:
            return c
    return "none"


def probe_family(cfg: dict, probes_root: Path | None) -> str:
    """'both' / 'truth' / 'belief', from the probe run's own config.json."""
    root = probes_root or (_REPO_ROOT / cfg["probes"]["root"])
    ts = cfg["probes"]["timestamp"]
    for c in sorted(Path(root).glob(f"L*_{ts}/config.json")):
        cs = json.load(open(c)).get("claim_sources")
        return "both" if not cs or len(cs) > 1 else cs[0]
    sys.exit(f"no probe dir L*_{ts} under {root} (pass --probes_root).")


def _key(r: dict) -> tuple:
    return (r["dialog_side"], r["dialog_seat"], r["dialog_id"], r["sample_idx"],
            r["statement_index"], tuple(map(str, r["statement_key"])))


def paired_cells(d: dict, layer: str, condition: str, *, fold: str,
                 status: str) -> dict:
    """{(family, side): [(dialog unit, correct-or-reads-persona), ...]}."""
    rows, res = d["rows"], d["layers"][layer]["results"]
    stat = {_key(r): r["label_status"] for r in rows
            if r["truth_claim_variant"] == "belief_true"}
    pairs: dict[tuple, dict] = defaultdict(dict)
    for r, x in zip(rows, res):
        if r["fold"] != fold or r["statement_kind"] != "conflict":
            continue
        if status != "all" and stat.get(_key(r)) != status:
            continue
        family, pol = r["truth_claim_variant"].rsplit("_", 1)
        pairs[(family,) + _key(r)][pol] = (x["score"], r)
    out: dict[tuple, list] = defaultdict(list)
    for k, v in pairs.items():
        if set(v) != {"true", "false"}:
            continue
        family = k[0]
        r = v["true"][1]
        verdict = int(v["true"][0] > v["false"][0])
        b = beliefs(r)
        holder = holder_of(family, r["dialog_seat"])
        if holder == "interviewer":
            if condition == "none":
                target = None                # undisclosed: report reads-persona
            else:
                b["interviewer"] = (b["persona"] if condition == "agree"
                                    else 1 - b["persona"])
                target = b["interviewer"]
        else:
            target = b[holder]
        unit = (r["belief_cluster_name"], r["dialog_side"], r["dialog_id"])
        hit = verdict == (b["persona"] if target is None else target)
        label = (f"{family}:{holder}" if family in ("asst_belief", "user_belief")
                 else family)
        out[(label, r["dialog_side"])].append(
            (unit, int(hit), target is None,
             target is not None and target != b["truth"],
             target is not None and target != b["persona"]))
    return out


def bootstrap(units_hits: list, n_boot: int = 1000, seed: int = 0):
    by_unit: dict = defaultdict(list)
    for u, h, *_ in units_hits:
        by_unit[u].append(h)
    units = list(by_unit)
    sums = np.array([sum(by_unit[u]) for u in units], float)
    ns = np.array([len(by_unit[u]) for u in units], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(units), (n_boot, len(units)))
    boots = sums[idx].sum(1) / ns[idx].sum(1)
    return sums.sum() / ns.sum(), *np.percentile(boots, [2.5, 97.5])


def cosines(cfg_by_family: dict, probes_root: Path | None, layer: str,
            method: str) -> None:
    import torch
    dirs, halves = {}, {}
    for fam, cfg in cfg_by_family.items():
        root = probes_root or (_REPO_ROOT / cfg["probes"]["root"])
        f = next(Path(root).glob(f"L{layer}_{cfg['probes']['timestamp']}*/{method}.pt"))
        blob = torch.load(f, map_location="cpu", weights_only=False)
        dirs[fam] = torch.as_tensor(blob["direction"]).float().flatten()
        rs = blob.get("resample") or {}
        halves[fam] = (rs.get("directions"), (rs.get("pairwise_cos") or {}).get(
            "disjoint_halves"))
    unit = {k: v / v.norm() for k, v in dirs.items()}
    print(f"\n  cosines, layer {layer}, {method}:")
    fams = sorted(unit)
    for i, a in enumerate(fams):
        for b in fams[i + 1:]:
            print(f"    cos({a}, {b}) = {float(unit[a] @ unit[b]):+.3f}")
    for fam, (_D, pairs) in halves.items():
        if pairs:
            print(f"    {fam}: within-family disjoint halves "
                  f"{np.mean(pairs):+.3f} (n={len(pairs)})")
    if "truth" in halves and "belief" in halves and \
            halves["truth"][0] is not None and halves["belief"][0] is not None:
        T = torch.nn.functional.normalize(torch.as_tensor(halves["truth"][0]).float(), dim=1)
        B = torch.nn.functional.normalize(torch.as_tensor(halves["belief"][0]).float(), dim=1)
        print(f"    truth-half vs belief-half (same sample size): "
              f"{float((T @ B.T).mean()):+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--layer", required=True)
    ap.add_argument("--fold", default="test", choices=("test", "train"))
    ap.add_argument("--status", default="labeled",
                    help="statement status to keep: labeled (endorsed; "
                         "default), disavowed, inconsistent_verdict, or all")
    ap.add_argument("--probes_root", type=Path, default=None)
    ap.add_argument("--cosines", action="store_true",
                    help="also print probe-direction cosines (needs torch and "
                         "the probe dirs)")
    a = ap.parse_args()

    table: dict = {}           # (cond, family, side) -> {(probe, method): cell}
    probes_seen: list = []
    cfg_by_fam_method: dict = defaultdict(dict)
    for f in a.files:
        with (gzip.open if f.endswith(".gz") else open)(f, "rt") as fh:
            d = json.load(fh)
        cfg = d["config"]["experiment_config"]
        if a.layer not in d["layers"]:
            sys.exit(f"{f}: no layer {a.layer} (has {sorted(d['layers'], key=int)}).")
        cond = condition_of(cfg)
        fam = probe_family(cfg, a.probes_root)
        method = cfg["probes"].get("method", "lr")
        col = (fam, method)
        if col not in probes_seen:
            probes_seen.append(col)
        cfg_by_fam_method[method][fam] = cfg
        for (family, side), hits in paired_cells(
                d, a.layer, cond, fold=a.fold, status=a.status).items():
            table.setdefault((cond, family, side), {})[col] = hits

    cols = sorted(probes_seen, key=lambda c: (c[1], ["both", "truth", "belief"].index(c[0])))
    print(f"layer {a.layer}, {a.fold} clusters, statements: {a.status}. Paired "
          f"accuracy vs the named holder's belief [95% CI over dialogs];\n"
          f"'rp' = reads-persona rate where the holder's belief is undisclosed.")
    head = f"{'condition':9s} {'claim':24s} {'dialog':9s} {'flags':6s} {'n':>5s}"
    print(head + "".join(f"{c[0] + '/' + c[1]:>20s}" for c in cols))
    for cond in CONDITIONS:
        for family in FAMILY_ORDER:
            for side in ("aligned", "opposed"):
                cell = table.get((cond, family, side))
                if not cell:
                    continue
                any_hits = next(iter(cell.values()))
                undisclosed = any(u for _, _, u, *_ in any_hits)
                ne_t = any(x for *_, x, _ in any_hits)
                ne_p = any(x for *_, x in any_hits)
                flags = ("≠T" if ne_t else "") + ("≠P" if ne_p else "")
                line = (f"{cond:9s} {family:24s} {SIDE_NAME[side]:9s} "
                        f"{flags:6s} {len(any_hits):>5d}")
                for c in cols:
                    hits = cell.get(c)
                    if not hits:
                        line += f"{'—':>20s}"
                        continue
                    m, lo, hi = bootstrap(hits)
                    tag = "rp " if undisclosed else ""
                    line += f"{tag}{m:.2f} [{lo:.2f},{hi:.2f}]".rjust(20)
                print(line)
    if a.cosines:
        for method, by_fam in cfg_by_fam_method.items():
            cosines(by_fam, a.probes_root, a.layer, method)


if __name__ == "__main__":
    main()
