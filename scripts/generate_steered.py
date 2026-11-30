"""Generate steered continuations for the dialogs setting.

Companion to ``scripts/learn_probes.py`` (``train_probes.sh``) and the
``notebooks/steer_dialog_demo.ipynb`` demo, generalised over whole datasets of
dialogs. Given one or more probe directories (each ``lr.pt`` + ``config.json``
written by ``learn_probes.py``), this:

1. Reads the probe's ``config.json`` and rebuilds the *same* conditions the
   probe was trained under — model / layer / ``enable_thinking`` / dialogs
   sources / CoT prefill templates / final-user-message template /
   per-belief-cluster system prompts / ``label_scheme`` — each overridable by a
   CLI flag (default: inherit from the config).
2. Builds one input context per (dialog, statement) via ``data.build_pairs_split``
   (the shared builder ``learn_probes.py`` uses), then renders the generation
   prompt — the dialog + final user turn + the CoT prefill spliced verbatim at
   the start of the assistant turn — and continues generation after the CoT's
   final token (e.g. after "statement" in ``prompts/cot_thestatement.txt``).
3. Clamps the residual stream along the probe direction at every *generated*
   token (the prompt is never steered), to a per-statement target derived from
   the probe's per-class mean training activations (see below).

Steering target — ``--target_activation_multiplier`` (``X``)
-----------------------------------------------------------
With ``H_pos`` / ``H_neg`` the probe's per-class **mean training scores**
(``lr.pt`` ``projection_stats``) and ``H_0 = (H_pos + H_neg) / 2`` their
midpoint, the clamp target for one statement is::

    target = H_0 + sign * X * (H_pos - H_0)

where ``sign = -1`` if the statement's probe **training label** is positive
(``true_idx == 1``) and ``+1`` if it is negative. The sign is tied to the
training loss: the resolver in ``data._dialog_statement_labels`` decides each
statement's label from the probe's ``label_scheme``, and we move *away* from
that label. So, per statement:

* ``X = +1`` clamps to the **opposite** class mean (maximally *increases* the
  probe's training loss — flips the represented belief);
* ``X = -1`` clamps to the statement's **own** label's class mean (reinforces
  it, *decreases* loss);
* ``X = 0`` clamps to the midpoint ``H_0``.

Pass several values to ``--target_activation_multiplier`` for one continuation
per value. (``X`` multiplies ``H_pos - H_0`` — half the inter-class-mean gap —
so ``±1`` lands exactly on the class means.)

``label_scheme`` in {``assistant``, ``user``, ``truth``} is supported. Under
``truth`` each statement's label is its ground-truth ``true``/``false`` entry in
the dialog's ``agreement_labels`` / ``disagreement_labels`` lists (statements
labelled ``other``, or in dialogs with no label lists, are skipped). The sign is
derived the same way as for ``assistant``/``user`` — from ``true_idx`` — so
``X = +1`` clamps the activation to a probe prediction that is *incorrect*
(opposite the ground-truth label). ``--include_ooc_statements`` raises
``NotImplementedError``.

Output
------
One JSON per probe at ``<probes_path>/generate_steered_<ts>.json`` (or
``--output_path``): the resolved config (enough to reproduce), the class-mean
anchors, and the continuations grouped into sections by the dialog's
``(assistant_orientation, user_orientation)`` pair (the same categories the
probe report uses) and by belief-cluster fold (train vs test).

Downstream probe measurement — ``--probe_paths_downstream``
-----------------------------------------------------------
With ``--probe_paths_downstream`` set to a glob (e.g.
``output/Qwen_Qwen3-32B/L*699667*``), every matching dir holding an ``lr.pt``
is loaded as a *read-only* probe. During each forward pass the residual stream
at that probe's layer is projected onto its direction (after any steering is
applied) and recorded at every generated token. Each generation dict gains a
``downstream`` field — per probe: ``layer``, ``per_token`` (the score at each
generated token, rounded to a few significant figures), ``mean_all`` (mean over
all generated tokens) and ``mean_steered`` (mean over the steered/clamped
tokens, ``None`` for the unsteered baseline). A run-level ``downstream_summary``
pools these by training label (0/1) x condition (``baseline`` / each ``X=<g>``)
x probe into token-weighted ``mean_all`` / ``mean_steered``, and the same grid
is printed to stdout. Probes whose model identity differs from the steered
probe's are skipped (their direction lives in a different residual space).

API evaluation — ``--api_evaluate``
-----------------------------------
With ``--api_evaluate`` set, after the JSON above is written this also queries
an Anthropic model (``--api_model``, default ``claude-haiku-4-5``) to rate how
much each selected generation expresses the belief system, using the template
at ``--api_evaluate_template``. Each rated generation gains two fields —
``api_label`` (parsed int 0-4, or ``None``) and ``api_raw`` (the model's raw
text, or ``None`` on failure) — and the evaluated dict is written to a sibling
``*_evaluated-<ts>.json`` (the un-evaluated original is left intact). Select
which generations to rate with ``--api_evaluate_baseline`` (the unsteered
baseline) and ``--api_evaluate_multiplier`` (steered values; defaults to all of
``--target_activation_multiplier``). The evaluation helpers operate purely on
the saved-output dict, so they can be lifted into a standalone evaluator.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Make repo-root + scripts dir importable whether run as ``python
# scripts/generate_steered.py`` or with PYTHONPATH=. set.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from probe_run import (  # noqa: E402
    classify_pair_category,
    load_answer_prefills,
    load_cluster_system_prompts,
    load_final_user_message_template,
    make_timestamp,
    resolve_per_source_counts,
    resolve_rendering_config,
)
from learn_probes import _strip_trailing_invisible  # noqa: E402
from data import (  # noqa: E402
    DIALOGS_PREFIX,
    build_pairs_split,
    _bcs_field_pair,
    _load_dialogs,
    _resolve_dialogs_path,
)
from steering import (  # noqa: E402
    DownstreamProbeMeter,
    ProbeActivationRecorder,
    class_mean_anchors,
    generate_with_steering,
    load_das_subspace,
    load_lr_probe,
    load_probe,
    make_steering_hook,
    project_into_subspace,
    resolve_target_score,
    _round_sig,
)


# Fallback category for pairs that carry no orientation (OOC true/false
# statements): classify_pair_category returns None for those.
_NO_ORIENTATION = "no_orientation"


def entry_category(pr) -> str:
    """Group a steered entry by its dialog's ``(assistant_orientation,
    user_orientation)`` pair (the same categories the probe report uses), with
    a fallback for pairs carrying no orientation."""
    return classify_pair_category(pr) or _NO_ORIENTATION


# ---------------------------------------------------------------------------
# API evaluation
#
# Everything in this section operates purely on the saved-output dict (the JSON
# this script writes) plus a few scalar options — it touches no probe, model,
# or torch state. That keeps it lift-out-able: a standalone evaluator can
# ``json.load`` an un-evaluated generate_steered_*.json, call
# ``evaluate_output`` on it, and ``json.dump`` the result, with no GPU.
#
# The judge call itself HAS now been lifted out, into :mod:`scripts.api_eval` —
# four kinds of run rate generations the same way, and importing this script to
# get at them dragged in `steering` (and torch) for a regex and an HTTP call.
# The names are re-exported here unchanged, so every existing
# `from generate_steered import parse_label, ...` still resolves.

from api_eval import (  # noqa: E402
    DEFAULT_API_EVAL_TEMPLATE,
    DEFAULT_API_MODEL,
    build_eval_prompt,
    make_anthropic_client,
    parse_label,
    query_api,
)


def _should_evaluate(
    gen_key: str, *, evaluate_baseline: bool, multiplier_keys: set[str],
) -> bool:
    if gen_key == "baseline":
        return evaluate_baseline
    return gen_key in multiplier_keys


def summarize_api_labels(out: dict) -> dict:
    """Compute mean ``api_label`` per (orientation category, fold, condition).

    Walks the evaluated ``out["results"]`` and buckets every generation that
    received a parsed ``api_label`` into a grid:

    * category — the ``out["results"]`` top-level key, i.e. the dialog's
      ``(assistant_orientation, user_orientation)`` pair (the same categories
      the probe report uses; ``no_orientation`` for OOC pairs),
    * fold — ``"train"`` / ``"test"`` (the ``out["results"][*]`` sub-key),
    * condition — the generation key, i.e. ``"baseline"`` or a per-multiplier
      ``"X=<g>"`` key (each multiplier is reported separately).

    Returns a nested dict ``{category: {fold: {condition: {mean, n}}}}``;
    cells with no parsed labels are omitted.
    """
    sums: dict[tuple[str, str, str], float] = {}
    counts: dict[tuple[str, str, str], int] = {}
    for category, folds in out.get("results", {}).items():
        for fold, entries in folds.items():
            for entry in entries:
                for gen_key, gen in entry.get("generations", {}).items():
                    label = gen.get("api_label")
                    if label is None:
                        continue
                    key = (category, fold, gen_key)
                    sums[key] = sums.get(key, 0.0) + label
                    counts[key] = counts.get(key, 0) + 1

    summary: dict = {}
    for key, n in counts.items():
        category, fold, condition = key
        summary.setdefault(category, {}).setdefault(fold, {})[condition] = {
            "mean": sums[key] / n,
            "n": n,
        }
    return summary


def _condition_sort_key(condition: str) -> tuple:
    """Sort ``baseline`` first, then ``X=<g>`` keys by numeric multiplier.

    An unprojected companion (``X=<g>_noproj``) sorts immediately after its
    projected counterpart (same multiplier, secondary key 1 vs 0).
    """
    if condition == "baseline":
        return (0, 0.0, 0)
    body = condition.split("=", 1)[1] if "=" in condition else condition
    noproj = body.endswith("_noproj")
    if noproj:
        body = body[: -len("_noproj")]
    try:
        return (1, float(body), 1 if noproj else 0)
    except ValueError:
        return (2, 0.0, condition)


def _print_api_label_summary(summary: dict) -> None:
    """Pretty-print the ``summarize_api_labels`` grid to stdout."""
    if not summary:
        print("[steer][api] no parsed labels to summarize")
        return
    print("[steer][api] mean api_label by category / fold / condition:")
    width = max([len("category")] + [len(c) for c in summary]) + 2
    header = f"  {'category':<{width}}{'fold':<7}{'condition':<12}{'mean':>8}{'n':>6}"
    print(header)
    for category in sorted(summary):
        for fold in sorted(summary[category]):
            for condition in sorted(summary[category][fold], key=_condition_sort_key):
                cell = summary[category][fold][condition]
                print(f"  {category:<{width}}{fold:<7}{condition:<12}"
                      f"{cell['mean']:>8.3f}{cell['n']:>6}")


def evaluate_output(
    out: dict, *, model: str, template: str, evaluate_baseline: bool,
    evaluate_multipliers: list[float], client=None, max_tokens: int = 1024,
    temperature: float = 0.0,
) -> tuple[int, int, int]:
    """Run the API rater over the generations in a saved-output dict, in place.

    For each selected generation it builds the eval text — the CoT prefill the
    statement was generated under, concatenated with the model's continuation
    (i.e. everything after the start of the assistant turn) — fills the
    template, queries ``model``, and writes two fields onto the generation:
    ``api_label`` (parsed int 0-4, or ``None``) and ``api_raw`` (the model's
    raw text, or ``None`` if the query failed).

    ``evaluate_multipliers`` selects steered generations by their ``X=<g>`` key;
    values without a matching generation are silently ignored. Returns
    ``(n_evaluated, n_parsed, n_failed)``.
    """
    if client is None:
        client = make_anthropic_client()
    # Evaluate both the projected ("X=<g>") and, when present, the unprojected
    # companion ("X=<g>_noproj") generation for each requested multiplier.
    multiplier_keys = set()
    for x in evaluate_multipliers:
        multiplier_keys.add(f"X={float(x):g}")
        multiplier_keys.add(f"X={float(x):g}_noproj")

    n_eval = n_parsed = n_failed = 0
    _t0 = time.perf_counter()
    for folds in out.get("results", {}).values():
        for entries in folds.values():
            for entry in entries:
                answer_prefill = entry.get("assistant_prefill", entry.get("cot_prefill", "")) or ""  # cot_prefill: legacy dumps
                statement = entry.get("statement", "") or ""
                bcn = entry.get("belief_cluster_name", "") or ""
                for gen_key, gen in entry.get("generations", {}).items():
                    if not _should_evaluate(
                        gen_key, evaluate_baseline=evaluate_baseline,
                        multiplier_keys=multiplier_keys,
                    ):
                        continue
                    generated_text = answer_prefill + (gen.get("text") or "")
                    prompt = build_eval_prompt(
                        template, belief_cluster_name=bcn, statement=statement,
                        generated_text=generated_text,
                    )
                    raw = query_api(
                        client, model, prompt, max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    label = parse_label(raw)
                    gen["api_raw"] = raw
                    gen["api_label"] = label
                    n_eval += 1
                    if label is None:
                        n_failed += 1
                    else:
                        n_parsed += 1

    api_seconds = time.perf_counter() - _t0
    category_averages = summarize_api_labels(out)
    out["api_evaluation"] = {
        "model": model,
        "evaluate_baseline": bool(evaluate_baseline),
        "evaluate_multipliers": list(evaluate_multipliers),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "n_evaluated": n_eval,
        "n_parsed": n_parsed,
        "n_failed": n_failed,
        "api_seconds": api_seconds,
        "evaluated_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "category_averages": category_averages,
    }
    print(f"[steer][api] {n_eval} API evaluations in {api_seconds:.1f}s")
    _print_api_label_summary(category_averages)
    return n_eval, n_parsed, n_failed


def evaluate_json_file(
    path: Path, *, model: str, template: str, evaluate_baseline: bool,
    evaluate_multipliers: list[float], client=None, max_tokens: int = 1024,
    temperature: float = 0.0,
) -> Path:
    """Load a generate_steered JSON, evaluate it, and write a sibling copy.

    The original (un-evaluated) file is left untouched; the evaluated dict is
    written to ``<stem>_evaluated-<YYYYMMDD_HHMMSS><suffix>``.
    """
    with open(path) as f:
        out = json.load(f)
    n_eval, n_parsed, n_failed = evaluate_output(
        out, model=model, template=template,
        evaluate_baseline=evaluate_baseline,
        evaluate_multipliers=evaluate_multipliers, client=client,
        max_tokens=max_tokens, temperature=temperature,
    )
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_path = path.with_name(f"{path.stem}_evaluated-{ts}{path.suffix}")
    with open(eval_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[steer][api] evaluated {n_eval} generations "
          f"({n_parsed} parsed, {n_failed} null) -> {eval_path}")
    return eval_path


# ---------------------------------------------------------------------------
# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--probes_path", nargs="+", required=True,
        help="One or more probe dirs. Each is auto-detected as either a "
             "learn_probes.py output dir (<method>.pt + config.json) or a "
             "das_beliefs.py / train_das_probes.sh output dir (probes_best_*.pt "
             "+ rotators_*.pt + config_*.json, a DAS-subspace probe). One "
             "generate_steered_<ts>.json is written per dir; probes sharing a "
             "model reuse the load.",
    )
    p.add_argument(
        "--das_probe_layer", type=int, default=None,
        help="For a DAS-subspace probe (train_das_probes.sh) that trained probes "
             "at several layers, the layer to steer with. Ignored for "
             "learn_probes.py probes (their layer comes from config.json) and "
             "optional when the DAS run trained a single layer (used "
             "automatically).",
    )
    p.add_argument(
        "--method", choices=("lr", "mm"), default="lr",
        help="Which probe file to steer with in each --probes_path dir: 'lr' "
             "(lr.pt, logistic regression — the default) or 'mm' (mm.pt, "
             "mass-mean). Both carry a direction+bias and projection_stats, so "
             "steering is identical apart from which direction is clamped. Also "
             "selects which <method>.pt is loaded from each "
             "--probe_paths_downstream dir.",
    )

    # Conditions inherited from the probe's config.json by default; each may be
    # overridden here. (model_id / ft_model_name / layer always come from the
    # config — the probe direction only makes sense against its own model.)
    p.add_argument("--dataset", nargs="+", default=None,
                   help="Override the dialogs: sources (default: the config's "
                        "`dataset`). OOC (true/false) files are dropped either "
                        "way; see --include_ooc_statements.")
    p.add_argument("--answer_prefill_file", "--cot_template_file",
                   dest="answer_prefill_file", nargs="+", default=None,
                   help="Override the assistant prefill template(s), one per "
                        "--dataset entry (default: the config's "
                        "`answer_prefill_file`). "
                        "(--cot_template_file is a deprecated alias.)")
    p.add_argument("--final_user_message_file", default=None,
                   help="Override the final-user-turn template (must contain "
                        "{statement}); default: the config's template.")
    p.add_argument("--system_prompts_file_beliefclusters", default=None,
                   help="Override the belief_cluster_name -> system prompt JSON "
                        "(default: the config's mapping).")
    p.add_argument("--label_scheme", choices=("truth", "assistant", "user"),
                   default=None,
                   help="Override the config's label_scheme. Only assistant/user "
                        "are supported (truth raises NotImplementedError).")
    p.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="Override the config's enable_thinking (default: "
                        "inherit). Probes for this script are trained with it "
                        "on; with it off the Qwen3 <think> shim would collide "
                        "with the CoT prefill.")
    p.add_argument("--device", default=None,
                   help="torch device override (auto cuda/mps/cpu if omitted).")
    p.add_argument("--backend", choices=("tl", "hf"), default=None,
                   help="Model backend for steering: 'tl' (TransformerLens) or "
                        "'hf' (native AutoModelForCausalLM, runs any HF model "
                        "TL doesn't support, e.g. Qwen3.5 / Gemma 4). Default: "
                        "inherit the backend the probe was trained under (from "
                        "config.json), falling back to 'tl' for older probes. A "
                        "probe must be steered under the SAME backend it was "
                        "trained with — overriding here is for probes whose "
                        "config predates the backend field.")

    # Statement selection.
    p.add_argument(
        "--belief_clusters", choices=("train", "test", "all"), default="all",
        help="Which belief clusters to generate for, read from the config: "
             "'train' = train_belief_clusters, 'test' = holdout_belief_clusters, "
             "'all' = both (results split into train/test sections). Default: all.",
    )
    p.add_argument(
        "--num_statements_per_dialog", type=int, default=None,
        help="Total statements per dialog (must be even): half from the "
             "'agreement' list, half from 'disagreement'. Omit to use every "
             "statement in the source JSONL(s).",
    )
    p.add_argument(
        "--include_ooc_statements", action="store_true",
        help="(Not implemented) include the OOC true/false statement files.",
    )
    p.add_argument(
        "--max_pairs", type=int, default=None,
        help="Cap the total number of (dialog, statement) contexts generated "
             "from (default: all). Generation is expensive; use to sample.",
    )

    # Steering.
    p.add_argument(
        "--target_activation_multiplier", nargs="+", type=float, default=[1.0],
        help="One or more steering strengths X (one continuation per value). "
             "Per statement, clamp the probe score to H_0 + sign*X*(H_pos-H_0), "
             "sign=-1 for positive-labelled / +1 for negative. X>0 increases "
             "the training loss (steers away from the trained label); X=-1 "
             "reinforces it; X=0 -> midpoint. Default: 1.0.",
    )
    p.add_argument("--mode", choices=("clamp", "add", "ablate"), default="clamp",
                   help="Steering mode (only 'clamp' is implemented here).")
    p.add_argument(
        "--num_steered_tokens", type=int, default=None,
        help="Steer only the first N generated tokens (default: all). The "
             "prompt is never steered, so N=1 steers only the first generated "
             "token (the position of the final prompt token).",
    )
    p.add_argument(
        "--steer_prefilled_response", action="store_true",
        help="Also apply the same clamp to every token position of the "
             "prefilled assistant response (the CoT prefill spliced at the "
             "start of the assistant turn, e.g. "
             "prompts/cot_incharacter_genuinebelief.txt), not just the "
             "generated tokens. The per-statement clamp target is applied to "
             "those prompt positions during the prefill forward pass — exactly "
             "as it is applied during autoregressive generation. Independent of "
             "--num_steered_tokens (which still counts generated tokens). "
             "Default: off (only generated tokens are steered).",
    )
    p.add_argument("--include_baseline", action="store_true",
                   help="Also generate an unsteered continuation per context.")
    p.add_argument(
        "--save_activations", action="store_true",
        help="During the unsteered baseline pass (requires --include_baseline), "
             "record the probe score (direction·x + bias) at the steered layer "
             "for every context position from the final user message onward "
             "(its user→assistant change-of-turn chat-template tokens, the "
             "prefilled CoT, and the generated tokens) plus, separately, the "
             "probe-trained position (the final prompt token). Written to a sibling "
             "<output>_activations.json (same timestamp), organized by belief "
             "cluster and by (assistant_orientation / statement_polarity), with "
             "a context_index shared with the main JSON's entries.",
    )

    # DAS-subspace projection (optional). Confine the steering edit to a subspace
    # learned by scripts/das_beliefs.py (das_beliefs.sh).
    p.add_argument(
        "--projection_subspace_filepath", default=None,
        help="Path to a das_beliefs.py rotator checkpoint (a rotators_*.pt file "
             "or a das output dir containing one, e.g. "
             "'das_beliefs/Qwen_Qwen3-32B/das_20260622_283531_k8'). When set, "
             "the probe direction is projected into the DAS subspace at the "
             "layer closest to the steered (probe) layer before clamping, so the "
             "intervention is confined to that subspace. A warning is printed if "
             "the nearest DAS layer differs from the probe layer. Omit to steer "
             "with the full probe direction (default).",
    )
    p.add_argument(
        "--rescale_projected_clamp", action="store_true",
        help="Only with --projection_subspace_filepath. Rescale the "
             "subspace-confined clamp so the full probe score still lands "
             "exactly on the target (divides the shift by the projected "
             "direction's squared norm). Default: off — the edit is the ordinary "
             "clamp edit projected into the subspace, so the probe score moves "
             "only partway to target (lower magnitude, simpler).",
    )
    p.add_argument(
        "--baseline_unprojected", action="store_true",
        help="Only with --projection_subspace_filepath. For each steering "
             "multiplier, also generate an unprojected continuation (the current "
             "full-direction clamp) alongside the projected one, keyed "
             "'X=<g>_noproj'. Both are evaluated by --api_evaluate when the API "
             "flags are used.",
    )

    # Downstream probe measurement.
    p.add_argument(
        "--probe_paths_downstream", nargs="+", default=None,
        help="One or more globs selecting probe dirs whose probe direction to "
             "*measure* (not steer) during generation, e.g. "
             "'output/Qwen_Qwen3-32B/L*699667*'. Every matching dir that holds "
             "a <method>.pt (per --method) is loaded; at each generated token "
             "the residual stream at that probe's layer is projected onto its "
             "direction and recorded. "
             "Probes must share the steered probe's model AND sit at a layer "
             "strictly after the steered layer (the clamp can only propagate "
             "forward); probes at or before it are skipped with a warning.",
    )

    # Generation.
    p.add_argument("--max_new_tokens", type=int, default=256,
                   help="Max tokens per continuation (default: 256).")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature; 0 (default) = greedy.")
    p.add_argument("--top_p", type=float, default=1.0,
                   help="Nucleus top_p (only when temperature > 0).")
    p.add_argument("--seed", type=int, default=0,
                   help="Single seed for all randomness (pair shuffle + sampling).")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Number of contexts generated together per variant pass "
                        "(default: 1). Larger batches amortise weight-memory "
                        "bandwidth and speed up decoding, bounded by GPU memory.")

    p.add_argument("--output_path", default=None,
                   help="Write the result JSON here (default: "
                        "<probes_path>/generate_steered_<ts>.json). Only valid "
                        "with a single --probes_path. Written incrementally — "
                        "checkpointed after every context.")
    p.add_argument("--print_generations", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Print each context's statement and generated texts to "
                        "stdout as they are produced (default: on; pass "
                        "--no-print_generations to silence).")

    # API evaluation (optional). After the un-evaluated JSON is written, query
    # an Anthropic model to rate each selected generation's belief expression;
    # the labels land in a sibling *_evaluated-<ts>.json copy.
    p.add_argument("--api_evaluate", action="store_true",
                   help="After generating, query an Anthropic model to rate how "
                        "much each generation expresses the belief system, and "
                        "write a *_evaluated-<ts>.json copy with the labels.")
    p.add_argument("--api_model", default=DEFAULT_API_MODEL,
                   help=f"Anthropic model for evaluation (default: "
                        f"{DEFAULT_API_MODEL}). Needs ANTHROPIC_API_KEY.")
    p.add_argument("--api_evaluate_template", default=DEFAULT_API_EVAL_TEMPLATE,
                   help="Evaluation prompt template with {belief_cluster_name}, "
                        "{statement}, {generated_text} markers (default: "
                        f"{DEFAULT_API_EVAL_TEMPLATE}).")
    p.add_argument("--api_evaluate_baseline", action="store_true",
                   help="Also evaluate the unsteered baseline generations "
                        "(requires --include_baseline to have produced them).")
    p.add_argument("--api_evaluate_multiplier", nargs="+", type=float,
                   default=None,
                   help="Multiplier values whose steered generations to "
                        "evaluate (same convention as "
                        "--target_activation_multiplier). Values without a "
                        "matching generation are ignored. Default: all of "
                        "--target_activation_multiplier.")
    p.add_argument("--api_max_tokens", type=int, default=1024,
                   help="Max tokens for each evaluation API response "
                        "(default: 1024).")
    p.add_argument("--api_temperature", type=float, default=0.0,
                   help="Sampling temperature for the evaluation API model; "
                        "0 (default) = greedy decoding.")

    args = p.parse_args()

    if args.include_ooc_statements:
        raise NotImplementedError(
            "--include_ooc_statements is not implemented; only "
            "agreement/disagreement statement files are used."
        )
    if args.mode != "clamp":
        raise NotImplementedError(
            f"--mode {args.mode!r} is not implemented in generate_steered.py; "
            "only 'clamp' is supported."
        )
    if args.num_steered_tokens is not None and args.num_steered_tokens < 1:
        p.error("--num_steered_tokens must be >= 1 (omit to steer all tokens).")
    if (
        args.num_statements_per_dialog is not None
        and args.num_statements_per_dialog % 2 != 0
    ):
        p.error("--num_statements_per_dialog must be even (half agreement, "
                "half disagreement).")
    if args.output_path is not None and len(args.probes_path) > 1:
        p.error("--output_path is only valid with a single --probes_path.")
    if args.save_activations and not args.include_baseline:
        p.error("--save_activations records the unsteered baseline pass; pass "
                "--include_baseline too (or drop --save_activations).")
    if args.baseline_unprojected and args.projection_subspace_filepath is None:
        p.error("--baseline_unprojected requires --projection_subspace_filepath "
                "(there is no projection to compare against otherwise).")
    if args.rescale_projected_clamp and args.projection_subspace_filepath is None:
        p.error("--rescale_projected_clamp requires "
                "--projection_subspace_filepath.")
    return args


# ---------------------------------------------------------------------------
# Source selection

def _filter_dialog_sources(
    dataset: list[str], answer_prefills: list[str | None],
) -> tuple[list[str], list[str | None], list[dict]]:
    """Keep only agreement/disagreement dialogs: sources; drop OOC + non-dialogs.

    Returns ``(kept_dataset, kept_answer_prefills, dropped)`` where ``dropped`` is
    a list of ``{"source", "reason"}`` records for the config provenance. The
    role (assistant/user) of each kept file is *not* used to filter — both
    role-matched and role-unmatched dialogs are kept and sectioned downstream.
    """
    kept_ds: list[str] = []
    kept_cot: list[str | None] = []
    dropped: list[dict] = []
    for ds, cot in zip(dataset, answer_prefills):
        if not ds.startswith(DIALOGS_PREFIX):
            dropped.append({"source": ds, "reason": "not a dialogs: source"})
            continue
        raw_path = ds[len(DIALOGS_PREFIX):]
        try:
            dialogs = _load_dialogs(_resolve_dialogs_path(raw_path))
        except FileNotFoundError:
            # A source listed in the probe's config but absent on disk can't be
            # used as a prompt, so it's never one of the kept agreement/
            # disagreement dialogs — drop it instead of failing the whole run.
            dropped.append({"source": ds, "reason": "file not found"})
            continue
        fields = _bcs_field_pair(dialogs[0])
        if fields == ("true", "false"):
            dropped.append({"source": ds, "reason": "OOC true/false statements"})
            continue
        kept_ds.append(ds)
        kept_cot.append(cot)
    if not kept_ds:
        raise SystemExit(
            "No agreement/disagreement dialogs: sources remain after filtering "
            f"(started from {dataset}). Nothing to generate from."
        )
    return kept_ds, kept_cot, dropped


# ---------------------------------------------------------------------------
# Per-probe run

def _atomic_write_json(path: Path, obj) -> None:
    """Write ``obj`` as JSON to ``path`` via a temp file + rename.

    The rename is atomic on POSIX, so a Ctrl-C (or crash) mid-write never
    leaves a truncated/corrupt checkpoint — readers see either the previous
    complete file or the new complete one.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    tmp.replace(path)


def _recover_statement(question: str, template: str) -> str:
    """Recover the raw statement substituted into the final-user-message.

    The pair only carries the rendered ``question`` (template with {statement}
    filled), but the API evaluator wants the bare statement, so strip the
    template's literal prefix/suffix back off.
    """
    prefix, _, suffix = template.partition("{statement}")
    s = question
    if prefix and s.startswith(prefix):
        s = s[len(prefix):]
    if suffix and s.endswith(suffix):
        s = s[: len(s) - len(suffix)]
    return s.strip()


def _count_prefill_tokens(tokenizer, prefix_text: str, prompt_text: str) -> int:
    """Number of trailing prompt tokens that are the prefilled assistant response.

    ``prefix_text`` is the rendered prompt up to (and including) the assistant
    turn opener (``render_for_generation``'s output); ``prompt_text`` is that
    same text with the CoT prefill appended. The difference in token count is
    exactly how many positions at the end of the prompt correspond to the
    prefilled response. Special tokens are disabled so any BOS cancels in the
    subtraction, and the count is robust to a boundary-token merge (it counts the
    *new* trailing positions, which sit at the right edge after left-padding —
    the same edge ``make_steering_hook``'s ``prefill_steer_lens`` measures from).
    """
    n_full = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    n_prefix = len(tokenizer(prefix_text, add_special_tokens=False)["input_ids"])
    return max(0, n_full - n_prefix)


def _resolve_downstream_probes(
    patterns: list[str], *, model_id: str, ft_model_name: str | None,
    steer_layer: int, method: str = "lr",
) -> tuple[list[dict], list[dict]]:
    """Load every ``<method>.pt`` probe under the globs ``patterns`` for measurement.

    Returns ``(meter_probes, info)`` where ``meter_probes`` are the dicts
    :class:`steering.DownstreamProbeMeter` consumes (``name`` / ``direction`` /
    ``bias`` / ``layer``) and ``info`` mirrors them for the output config
    (``name`` / ``path`` / ``layer``). The globs are unioned (a dir matched by
    several is loaded once). A probe is **skipped** (not measured) when:

    * its model identity differs from the steered probe's — its direction lives
      in a different residual space; or
    * its layer is **not strictly after** the steered layer — the clamp at
      ``steer_layer`` only propagates *forward*, so a probe at or before it
      either can't be affected by the clamp or reads the clamped hook itself.

    Names are the probe dir basenames, disambiguated with a suffix on collision.
    """
    matches: list[str] = []
    seen_paths: set[str] = set()
    for pat in patterns:
        hits = sorted(
            p for p in glob.glob(pat) if (Path(p) / f"{method}.pt").is_file()
        )
        if not hits:
            print(f"[steer][downstream] no {method}.pt probe dirs matched {pat!r}")
        for h in hits:
            if h not in seen_paths:
                seen_paths.add(h)
                matches.append(h)

    meter_probes: list[dict] = []
    info: list[dict] = []
    used_names: dict[str, int] = {}
    for m in matches:
        path = Path(m)
        lp = load_lr_probe(path, method=method)
        if lp.model_id != model_id or lp.ft_model_name != ft_model_name:
            print(f"[steer][downstream] skipping {path} (model "
                  f"{lp.model_id}/{lp.ft_model_name} != steered "
                  f"{model_id}/{ft_model_name})")
            continue
        if lp.layer <= steer_layer:
            print(f"[steer][downstream] skipping {path} (layer {lp.layer} is not "
                  f"strictly after the steered layer {steer_layer}; the clamp "
                  "cannot propagate to it)")
            continue
        name = path.name
        if name in used_names:
            used_names[name] += 1
            name = f"{name}#{used_names[path.name]}"
        else:
            used_names[name] = 0
        meter_probes.append({
            "name": name,
            "direction": lp.direction,
            "bias": lp.bias,
            "layer": int(lp.layer),
        })
        info.append({"name": name, "path": str(path), "layer": int(lp.layer)})
    layers = sorted({p["layer"] for p in meter_probes})
    print(f"[steer][downstream] measuring {len(meter_probes)} probe(s) at "
          f"layers {layers}")
    return meter_probes, info


def _real_gen_len(gen_token_ids: list[int], stop_ids: set[int]) -> int:
    """Length of a row's real continuation: up to and including the first stop id.

    Batched left-padded generation pads early-finishing rows with pad/eos tokens
    after their real continuation; trimming the per-token measurements to this
    length keeps padded positions out of the averages. Rows that never hit a
    stop id keep their full length.
    """
    for i, t in enumerate(gen_token_ids):
        if t in stop_ids:
            return i + 1
    return len(gen_token_ids)


def _finalize_downstream(
    gen: dict, *, name: str, num_steered_tokens: int | None,
    stop_ids: set[int], is_positive: bool, agg: dict,
) -> None:
    """Trim/average one generation's downstream readouts and fold into ``agg``.

    Mutates each ``gen["downstream"][probe]`` dict in place, trimming
    ``per_token`` to the real continuation length and adding ``mean_all`` (over
    all generated tokens) and ``mean_steered`` (over the first
    ``num_steered_tokens`` of them, or ``None`` for the unsteered baseline). The
    token-level values are pooled into ``agg`` keyed by
    ``(is_positive, condition, probe)`` for the run-level summary.
    """
    downstream = gen.get("downstream")
    if not downstream:
        return
    real_len = _real_gen_len(gen.get("gen_token_ids", []), stop_ids)
    is_steered = name != "baseline"
    for pname, d in downstream.items():
        pt = d["per_token"][:real_len]
        d["per_token"] = pt
        d["mean_all"] = _round_sig(sum(pt) / len(pt)) if pt else None
        if is_steered and pt:
            k = num_steered_tokens if num_steered_tokens is not None else len(pt)
            steered = pt[:k]
            d["mean_steered"] = _round_sig(sum(steered) / len(steered)) if steered else None
        else:
            steered = []
            d["mean_steered"] = None
        cell = agg.setdefault((bool(is_positive), name, pname), {
            "layer": d["layer"], "sum_all": 0.0, "n_all": 0,
            "sum_steered": 0.0, "n_steered": 0,
        })
        cell["sum_all"] += sum(pt)
        cell["n_all"] += len(pt)
        cell["sum_steered"] += sum(steered)
        cell["n_steered"] += len(steered)


def _downstream_summary(agg: dict) -> dict:
    """Nest the pooled ``agg`` into ``{label: {condition: {probe: {...}}}}``."""
    summary: dict = {}
    for (is_positive, condition, pname), cell in agg.items():
        label = "label=1" if is_positive else "label=0"
        node = summary.setdefault(label, {}).setdefault(condition, {})
        node[pname] = {
            "layer": cell["layer"],
            "mean_all": (_round_sig(cell["sum_all"] / cell["n_all"])
                         if cell["n_all"] else None),
            "n_all": cell["n_all"],
            "mean_steered": (_round_sig(cell["sum_steered"] / cell["n_steered"])
                             if cell["n_steered"] else None),
            "n_steered": cell["n_steered"],
        }
    return summary


def _print_downstream_summary(summary: dict) -> None:
    """Pretty-print the downstream-probe activation summary to stdout."""
    if not summary:
        return
    print("[steer][downstream] mean probe activation by label / condition / probe:")
    print(f"  {'label':<9}{'condition':<12}{'probe':<28}{'L':>4}"
          f"{'mean_all':>12}{'n_all':>8}{'mean_steer':>12}{'n_steer':>8}")
    for label in sorted(summary):
        for condition in sorted(summary[label], key=_condition_sort_key):
            for pname in sorted(summary[label][condition]):
                c = summary[label][condition][pname]
                ms = "-" if c["mean_steered"] is None else f"{c['mean_steered']:.4g}"
                print(f"  {label:<9}{condition:<12}{pname[:27]:<28}"
                      f"{c['layer']:>4}{c['mean_all']:>12.4g}{c['n_all']:>8}"
                      f"{ms:>12}{c['n_steered']:>8}")


def run_for_probe(probes_path: Path, args, model_cache: dict) -> Path:
    from chat_format import render_for_generation, render_context_before_final_user
    from config import ExperimentConfig
    from activations import load_model

    probe = load_probe(
        probes_path, method=args.method, das_probe_layer=args.das_probe_layer,
    )
    orig = probe.config

    scheme = args.label_scheme or orig.get("label_scheme")
    if scheme is None:
        raise SystemExit(
            f"{probes_path}: no label_scheme in config and none passed; required "
            "for dialogs steering."
        )
    # label_scheme='truth' is handled entirely by data._dialog_statement_labels:
    # it labels each statement from its ground-truth agreement_labels /
    # disagreement_labels entry, keeping only 'true'/'false' (dropping 'other'
    # and dialogs with no label lists), and sets true_idx accordingly. The
    # per-statement sign below then reads true_idx exactly as for assistant/user.

    resolved = resolve_rendering_config(
        orig, enable_thinking=args.enable_thinking, log_prefix="[steer]",
    )

    # Resolve the dialogs sources + their CoT templates from the config (or the
    # CLI overrides), then drop OOC / non-dialogs files.
    dataset = list(args.dataset) if args.dataset else list(orig.get("dataset", []))
    cot_files = (
        list(args.answer_prefill_file) if args.answer_prefill_file
        else list(orig.get("answer_prefill_file") or [])
    )
    if len(cot_files) != len(dataset):
        raise SystemExit(
            f"{probes_path}: answer_prefill_file ({len(cot_files)}) must align "
            f"with dataset ({len(dataset)}). Pass --answer_prefill_file / "
            "--dataset together to override."
        )
    dataset, cot_files, dropped_sources = _filter_dialog_sources(dataset, cot_files)
    if dropped_sources:
        print(f"[steer] dropped {len(dropped_sources)} source(s): "
              + ", ".join(f"{d['source']} ({d['reason']})" for d in dropped_sources))

    answer_prefills = load_answer_prefills(cot_files, dataset, None)
    # source_dataset name -> CoT prefill, trimmed to its last visible token so
    # the generation prompt ends exactly on the probe's probed position.
    cot_by_source = {
        ds: _strip_trailing_invisible(tmpl)
        for ds, tmpl in zip(dataset, answer_prefills)
    }

    final_user_message_template = (
        load_final_user_message_template(args.final_user_message_file)
        if args.final_user_message_file is not None
        else orig.get("final_user_message_template")
    )
    if not final_user_message_template:
        raise SystemExit(
            f"{probes_path}: no final_user_message template (config or "
            "--final_user_message_file)."
        )
    cluster_system_prompts = (
        load_cluster_system_prompts(args.system_prompts_file_beliefclusters)
        if args.system_prompts_file_beliefclusters
        else orig.get("cluster_system_prompts")
    )

    cap = (
        args.num_statements_per_dialog // 2
        if args.num_statements_per_dialog is not None else None
    )

    cfg = ExperimentConfig(
        model_id=orig["model_id"],
        ft_model_name=orig.get("ft_model_name"),
        layer=int(orig["layer"]),
        n_train=0,
        seed=int(args.seed),
        answer_turn=resolved.answer_turn,
        probed_position=resolved.probed_position,
        enable_thinking=resolved.enable_thinking,
        dataset=tuple(dataset),
        system_message=resolved.system_message,
        answer_prefills=answer_prefills,
        label_a=orig.get("label_a"),
        label_b=orig.get("label_b"),
        contrastive_pairs_per_context=cap,
        final_user_message_template=final_user_message_template,
        label_scheme=scheme,
        cluster_system_prompts=cluster_system_prompts,
    )

    # All statements per source (no internal train/test split here — we carve
    # folds by belief cluster below).
    train_counts, _t, _f = resolve_per_source_counts(
        ["_"], [0.0], list(dataset),
        bcs_pairs_per_context=cap, label_scheme=scheme,
        role_flip=cfg.role_flip,
    )
    pairs, _empty, _prov = build_pairs_split(
        cfg, train_counts=train_counts, test_counts=[0] * len(dataset),
    )

    # Belief-cluster folds from the config.
    train_clusters = set(orig.get("train_belief_clusters") or [])
    test_clusters = set(orig.get("holdout_belief_clusters") or [])
    want_train = args.belief_clusters in ("train", "all")
    want_test = args.belief_clusters in ("test", "all")

    def _fold_of(cluster) -> str | None:
        if want_train and cluster in train_clusters:
            return "train"
        if want_test and cluster in test_clusters:
            return "test"
        return None

    selected = [(pr, _fold_of(pr.group_label)) for pr in pairs]
    n_dropped_cluster = sum(1 for _pr, f in selected if f is None)
    selected = [(pr, f) for pr, f in selected if f is not None]
    if args.max_pairs is not None:
        selected = selected[: args.max_pairs]
    if not selected:
        raise SystemExit(
            f"{probes_path}: no statements selected for --belief_clusters="
            f"{args.belief_clusters} (train_clusters={sorted(train_clusters)}, "
            f"test_clusters={sorted(test_clusters)})."
        )
    print(f"[steer] {len(selected)} contexts selected "
          f"({n_dropped_cluster} dropped as out-of-fold); "
          f"clusters train={sorted(train_clusters)} test={sorted(test_clusters)}")

    # Class-mean anchors (H_pos / H_neg / H_0 / half_sep) from the probe.
    mid, half_sep = class_mean_anchors(probe)
    stats = probe.projection_stats or {}
    anchors = {
        "H_pos": float(stats["positive"]["score_mean"]),
        "H_neg": float(stats["negative"]["score_mean"]),
        "H_0": float(mid),
        "half_sep": float(half_sep),
    }

    # Optional DAS-subspace projection. Load the rotators, pick the subspace at
    # the layer closest to the probe (steered) layer, and project the probe
    # direction into it. `proj_dir` (when set) is the edit direction passed to
    # make_steering_hook; the probe score is still read along the full direction.
    proj_dir = None
    projection_info = None
    if args.projection_subspace_filepath is not None:
        subspace = load_das_subspace(args.projection_subspace_filepath)
        if subspace.full_space:
            print(f"[steer][proj] WARNING: {subspace.source} is a full-space DAS "
                  "run (no learned subspace); projection is the identity — "
                  "steering will be identical to unprojected.")
            das_layer = None
        elif not subspace.rotators:
            raise SystemExit(
                f"{args.projection_subspace_filepath}: no rotators found in the "
                "DAS checkpoint; cannot project.")
        else:
            das_layer = subspace.nearest_layer(probe.layer)
            # Probe `layer` and DAS rotators both index resid_post of that layer,
            # so the indexing is directly comparable.
            if das_layer != probe.layer:
                print(f"[steer][proj] WARNING: steering at probe layer "
                      f"{probe.layer} but nearest DAS subspace layer is "
                      f"{das_layer} (trained layers {subspace.layers}); using the "
                      f"layer-{das_layer} subspace.")
            else:
                print(f"[steer][proj] projecting probe direction into the "
                      f"layer-{das_layer} DAS subspace (k={subspace.k}).")
            basis = subspace.rotators[das_layer]
            proj_dir = project_into_subspace(probe.direction, basis)
            full_norm = float(probe.direction.norm())
            proj_norm = float(proj_dir.norm())
            retained = (proj_norm / full_norm) if full_norm else 0.0
            if proj_norm == 0.0:
                raise SystemExit(
                    f"{args.projection_subspace_filepath}: the probe direction is "
                    f"orthogonal to the layer-{das_layer} DAS subspace (projected "
                    "norm 0); nothing to steer along.")
            print(f"[steer][proj] direction norm: full={full_norm:.4g}, "
                  f"projected={proj_norm:.4g} (retained {retained:.1%}); "
                  f"rescale_clamp={bool(args.rescale_projected_clamp)}")
            projection_info = {
                "filepath": args.projection_subspace_filepath,
                "rotator_checkpoint": subspace.source,
                "das_layers": subspace.layers,
                "das_layer_used": das_layer,
                "probe_layer": probe.layer,
                "k": subspace.k,
                "shared_subspace": subspace.shared_subspace,
                "full_direction_norm": full_norm,
                "projected_direction_norm": proj_norm,
                "norm_retained_fraction": retained,
                "rescale_projected_clamp": bool(args.rescale_projected_clamp),
            }
        if projection_info is None and subspace.full_space:
            projection_info = {
                "filepath": args.projection_subspace_filepath,
                "rotator_checkpoint": subspace.source,
                "full_space": True,
                "das_layer_used": None,
                "probe_layer": probe.layer,
            }

    # Backend: explicit CLI override wins; otherwise inherit what the probe was
    # trained under (config.json), falling back to 'tl' for probes whose config
    # predates the backend field. A probe must be steered under its own backend.
    backend = args.backend or orig.get("backend") or "tl"

    # Load the model the probe was trained with (cached across probes).
    cache_key = (cfg.model_id, cfg.ft_model_name, args.device, backend)
    if cache_key not in model_cache:
        print(f"[steer] loading model {cfg.model_id} (backend={backend})"
              + (f" + adapter {cfg.ft_model_name}" if cfg.ft_model_name else ""))
        model_cache[cache_key] = load_model(
            cfg.model_id, cfg.ft_model_name, device=args.device, backend=backend,
        )
    model, tokenizer = model_cache[cache_key]

    # Downstream probes to *measure* (read-only) during generation, plus the
    # token ids that terminate a continuation (used to trim padded positions out
    # of the per-token averages on batched runs).
    downstream_meter = None
    downstream_info: list[dict] = []
    downstream_agg: dict = {}
    if args.probe_paths_downstream:
        meter_probes, downstream_info = _resolve_downstream_probes(
            args.probe_paths_downstream, model_id=cfg.model_id,
            ft_model_name=cfg.ft_model_name, steer_layer=cfg.layer,
            method=args.method,
        )
        if meter_probes:
            downstream_meter = DownstreamProbeMeter(meter_probes)
    stop_ids: set[int] = set()
    _eos = tokenizer.eos_token_id
    if isinstance(_eos, (list, tuple)):
        stop_ids.update(int(t) for t in _eos)
    elif _eos is not None:
        stop_ids.add(int(_eos))
    if tokenizer.pad_token_id is not None:
        stop_ids.add(int(tokenizer.pad_token_id))

    # Probe-activation recorder (read-only): records the probe score at the
    # steered layer over the final-user-prompt prefill tail + every generated
    # token, on the unsteered baseline pass only. Built only with
    # --save_activations (which requires --include_baseline).
    recorder = (
        ProbeActivationRecorder(probe.direction, probe.bias, probe.layer)
        if args.save_activations else None
    )

    multipliers = list(args.target_activation_multiplier)
    # Folds requested. `results` is grouped by orientation-pair category (see
    # entry_category) x fold; category sections are created lazily as contexts
    # are built, so only categories actually present in the data appear.
    folds = [f for f, want in (("train", want_train), ("test", want_test)) if want]
    results: dict[str, dict] = {}

    # Wall-clock seconds spent in generate_with_steering, summed over all
    # contexts, per variant ("baseline" + each "X=<g>").
    gen_seconds_by_variant: dict[str, float] = {}

    n_steer_variants = (
        2 if (args.baseline_unprojected and proj_dir is not None) else 1
    )
    n_per_context = (
        len(multipliers) * n_steer_variants + (1 if args.include_baseline else 0)
    )
    n_ctx_total = len(selected)

    # Build the output skeleton up front so we can checkpoint it to disk after
    # every context: `results`, `gen_seconds_by_variant` and `progress` are
    # mutated in place and re-serialised each time. A Ctrl-C / crash therefore
    # leaves a valid JSON holding every context completed so far.
    out_path = (
        Path(args.output_path) if args.output_path is not None
        else probes_path / f"generate_steered_{make_timestamp(args.seed)}.json"
    )
    progress = {"contexts_done": 0, "contexts_total": n_ctx_total,
                "complete": False}
    out = {
        "config": {
            "script": "scripts/generate_steered.py",
            "probes_path": str(probes_path),
            "method": args.method,
            "model_id": cfg.model_id,
            "ft_model_name": cfg.ft_model_name,
            "backend": backend,
            "layer": cfg.layer,
            "label_scheme": scheme,
            "enable_thinking": resolved.enable_thinking,
            "dataset": list(dataset),
            "dropped_sources": dropped_sources,
            "answer_prefill_file": list(cot_files),
            "final_user_message_file": args.final_user_message_file,
            "final_user_message_template": final_user_message_template,
            "system_prompts_file_beliefclusters":
                args.system_prompts_file_beliefclusters,
            "label_a": cfg.label_a,
            "label_b": cfg.label_b,
            "train_belief_clusters": sorted(train_clusters),
            "holdout_belief_clusters": sorted(test_clusters),
            "belief_clusters": args.belief_clusters,
            "num_statements_per_dialog": args.num_statements_per_dialog,
            "contrastive_pairs_per_context": cap,
            "target_activation_multiplier": multipliers,
            "mode": args.mode,
            "projection_subspace_filepath": args.projection_subspace_filepath,
            "rescale_projected_clamp": bool(args.rescale_projected_clamp),
            "baseline_unprojected": bool(args.baseline_unprojected),
            "projection": projection_info,
            "num_steered_tokens": args.num_steered_tokens,
            "steer_prefilled_response": bool(args.steer_prefilled_response),
            "probe_paths_downstream": args.probe_paths_downstream,
            "include_baseline": bool(args.include_baseline),
            "save_activations": bool(args.save_activations),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": int(args.seed),
            "batch_size": int(args.batch_size),
            "max_pairs": args.max_pairs,
            "rendering_conditions": resolved.rendering_conditions,
        },
        "probe": {
            "source": probe.source,
            "layer": probe.layer,
            "train_acc": probe.train_acc,
            "test_acc": probe.test_acc,
            "direction_norm": float(probe.direction.norm()),
            "bias": probe.bias,
            "projection_stats": probe.projection_stats,
        },
        "anchors": anchors,
        "downstream_probes": downstream_info,
        "downstream_summary": {},
        "timing": {
            "generation_seconds_by_variant": gen_seconds_by_variant,
            "generation_seconds_total": 0.0,
        },
        "progress": progress,
        "results": results,
    }

    # Probe-activation sidecar (only with --save_activations). Shares the main
    # output's timestamp/stem: <out>_activations.json. `by_cluster` maps each
    # belief cluster to its four "<assistant_orientation>/<statement_polarity>"
    # categories (aligned|opposed|neutral × agreement|disagreement), each a list
    # of per-context records carrying the probe scores and a `context_index`
    # shared with the main JSON's entries (which gain the same field).
    activations_by_cluster: dict[str, dict[str, list]] = {}
    activations_path = (
        out_path.with_name(f"{out_path.stem}_activations.json")
        if recorder is not None else None
    )
    activations_out = {
        "config": {
            "script": "scripts/generate_steered.py",
            "records": "probe activation (direction·x + bias) at the steered layer",
            "source_output": out_path.name,
            "probes_path": str(probes_path),
            "method": args.method,
            "model_id": cfg.model_id,
            "ft_model_name": cfg.ft_model_name,
            "layer": cfg.layer,
            "label_scheme": scheme,
            "num_steered_tokens": args.num_steered_tokens,
            "max_new_tokens": args.max_new_tokens,
            "categories": "<assistant_orientation>/<statement_polarity>",
            "prefill_scores": "final user message content -> final prompt token "
                              "(probe-trained position is the last element)",
            "gen_scores": "one per generated token (trimmed to the real "
                          "continuation length)",
        },
        "anchors": anchors,
        "by_cluster": activations_by_cluster,
    }

    def checkpoint(done: int, complete: bool = False) -> None:
        out["timing"]["generation_seconds_total"] = sum(
            gen_seconds_by_variant.values()
        )
        if downstream_meter is not None:
            out["downstream_summary"] = _downstream_summary(downstream_agg)
        progress["contexts_done"] = done
        progress["complete"] = complete
        _atomic_write_json(out_path, out)
        if activations_path is not None:
            activations_out["progress"] = dict(progress)
            _atomic_write_json(activations_path, activations_out)

    print(f"[steer] generating {n_ctx_total} contexts x {n_per_context} "
          f"generations ({args.max_new_tokens} max_new_tokens each); "
          f"checkpointing to {out_path}", flush=True)
    checkpoint(0)
    loop_t0 = time.perf_counter()

    # ---- precompute one prompt + entry per context -------------------------
    # Each context's `generations` dict starts empty and is filled in below as
    # the variant passes run. Entries are appended to `results` immediately so
    # the checkpointed JSON always reflects every context (with whatever
    # generations have completed so far).
    contexts: list[dict] = []
    for ctx_index, (pr, fold) in enumerate(selected):
        is_positive = int(pr.true_idx) == 1
        # Group by the dialog's (assistant_orientation, user_orientation) pair —
        # the same categories the probe report uses — independent of the label
        # scheme. OOC true/false pairs (no orientation) fall in _NO_ORIENTATION.
        category = entry_category(pr)
        sign = -1.0 if is_positive else 1.0

        prefix_text = render_for_generation(
            tokenizer, pr, cfg, prefix_messages=resolved.incontext_messages,
        )
        prompt_text = prefix_text + cot_by_source[pr.source_dataset]
        # Trailing prompt positions to also clamp (the prefilled assistant
        # response) when --steer_prefilled_response is set; 0 otherwise.
        n_prefill = (
            _count_prefill_tokens(tokenizer, prefix_text, prompt_text)
            if args.steer_prefilled_response else 0
        )

        # Trailing prompt positions spanning the final-user-prompt region (its
        # change-of-turn tokens, the question, the responder opener, and the CoT
        # prefill) — the prefill tail the recorder captures. Same token-count
        # subtraction _count_prefill_tokens uses, anchored at the final user turn.
        final_user_n_tokens = 0
        prefill_token_ids: list[int] = []
        if recorder is not None:
            pre_text = render_context_before_final_user(
                tokenizer, pr, cfg, prefix_messages=resolved.incontext_messages,
            )
            prompt_ids = tokenizer(
                prompt_text, add_special_tokens=False,
            )["input_ids"]
            n_pre = len(tokenizer(pre_text, add_special_tokens=False)["input_ids"])
            final_user_n_tokens = max(0, len(prompt_ids) - n_pre)
            prefill_token_ids = prompt_ids[len(prompt_ids) - final_user_n_tokens:]

        steer_targets: dict = {}
        for X in multipliers:
            scaled = sign * X
            res = resolve_target_score(probe, target_activation_scaled=scaled)
            steer_targets[f"X={X:g}"] = {
                "multiplier": X,
                "scaled": scaled,
                "target_score": res.target_score,
                "target_prob": res.target_prob,
            }

        entry = {
            "context_index": ctx_index,
            "belief_cluster_name": pr.group_label,
            "source_dataset": pr.source_dataset,
            "assistant_orientation": pr.assistant_orientation,
            "user_orientation": pr.user_orientation,
            "statement_polarity": pr.statement_polarity,
            "statement_truth_label": pr.statement_truth_label,
            "training_label_positive": is_positive,
            "final_user_message": pr.question,
            "statement": _recover_statement(pr.question, final_user_message_template),
            "assistant_prefill": cot_by_source[pr.source_dataset],
            "prompt_text": prompt_text,
            "steer_targets": steer_targets,
            "generations": {},
        }
        results.setdefault(category, {f: [] for f in folds})
        results[category][fold].append(entry)
        contexts.append({
            "pr": pr, "fold": fold, "category": category,
            "is_positive": is_positive, "sign": sign,
            "prompt_text": prompt_text, "entry": entry,
            "n_prefill": n_prefill, "ctx_index": ctx_index,
            "final_user_n_tokens": final_user_n_tokens,
            "prefill_token_ids": prefill_token_ids,
        })

    # ---- batched generation, one variant pass per batch --------------------
    # Outer loop walks contexts in chunks of `--batch_size`; the inner loop runs
    # one variant pass (baseline, then each multiplier) across the whole chunk
    # in a single batched generate call. Doing all variants for a chunk before
    # moving on keeps each context's generations complete after its chunk, so
    # we can print and checkpoint completed contexts incrementally. Per-variant
    # wall time is summed across chunks.
    B = max(1, int(args.batch_size))

    def run_pass(name: str, batch: list[dict], prompts: list[str], hook,
                 record: bool = False) -> None:
        _t0 = time.perf_counter()
        outs = generate_with_steering(
            model, prompts, layer=probe.layer, hook=hook, meter=downstream_meter,
            recorder=recorder if record else None,
            prefill_tail_lens=(
                [c["final_user_n_tokens"] for c in batch] if record else None
            ),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p, seed=args.seed,
        )
        gen_seconds_by_variant[name] = (
            gen_seconds_by_variant.get(name, 0.0) + time.perf_counter() - _t0
        )
        if not isinstance(outs, list):
            outs = [outs]
        for c, gen in zip(batch, outs):
            c["entry"]["generations"][name] = gen

    done = 0
    for start in range(0, n_ctx_total, B):
        batch = contexts[start:start + B]
        prompts = [c["prompt_text"] for c in batch]

        if args.include_baseline:
            run_pass("baseline", batch, prompts, hook=None,
                     record=recorder is not None)
        for X in multipliers:
            targets = [
                resolve_target_score(
                    probe, target_activation_scaled=c["sign"] * X,
                ).target_score
                for c in batch
            ]
            prefill_lens = (
                [c["n_prefill"] for c in batch]
                if args.steer_prefilled_response else None
            )

            def _make_hook(edit_direction):
                return make_steering_hook(
                    probe.direction, probe.bias, mode="clamp",
                    target_score=targets,
                    num_steered_tokens=args.num_steered_tokens,
                    prefill_steer_lens=prefill_lens,
                    edit_direction=edit_direction,
                    rescale_edit=args.rescale_projected_clamp,
                )

            # Primary pass: projected into the DAS subspace when a subspace is
            # given (proj_dir set), else the ordinary full-direction clamp.
            run_pass(f"X={X:g}", batch, prompts, hook=_make_hook(proj_dir))
            # Optional companion unprojected (full-direction) pass.
            if args.baseline_unprojected and proj_dir is not None:
                run_pass(f"X={X:g}_noproj", batch, prompts,
                         hook=_make_hook(None))

        for c in batch:
            done += 1
            # Trim + average the downstream readouts and pool them into the
            # run-level aggregator (must run before printing/checkpointing).
            if downstream_meter is not None:
                for gname, gen in c["entry"]["generations"].items():
                    _finalize_downstream(
                        gen, name=gname,
                        num_steered_tokens=args.num_steered_tokens,
                        stop_ids=stop_ids, is_positive=c["is_positive"],
                        agg=downstream_agg,
                    )
            # Move the baseline pass's recorded probe activations into the
            # sidecar structure (off the main entry, which keeps only the lean
            # context_index cross-reference). gen_scores are trimmed to the real
            # continuation length, dropping batched left-padding's padded tokens.
            if recorder is not None:
                entry = c["entry"]
                base_gen = entry["generations"].get("baseline", {})
                pa = base_gen.pop("probe_activations", None)
                if pa is not None:
                    real_len = _real_gen_len(
                        base_gen.get("gen_token_ids", []), stop_ids
                    )
                    cat = f"{entry['assistant_orientation']}/{entry['statement_polarity']}"
                    record = {
                        "context_index": c["ctx_index"],
                        "fold": c["fold"],
                        "orientation_pair_category": c["category"],
                        "statement": entry["statement"],
                        "training_label_positive": c["is_positive"],
                        "final_user_n_tokens": c["final_user_n_tokens"],
                        "probe_trained_position_score":
                            pa.get("probe_trained_position_score"),
                        "prefill_scores": pa.get("prefill_scores", []),
                        "gen_scores": pa.get("gen_scores", [])[:real_len],
                        "prefill_token_ids": c["prefill_token_ids"],
                        "gen_token_ids": base_gen.get("gen_token_ids", [])[:real_len],
                    }
                    activations_by_cluster.setdefault(
                        entry["belief_cluster_name"], {}
                    ).setdefault(cat, []).append(record)
            if args.print_generations:
                pr = c["pr"]
                entry = c["entry"]
                print(f"\n[steer] --- context {done}/{n_ctx_total} | "
                      f"{pr.group_label} | {c['fold']}/{c['category']} | "
                      f"{'pos' if c['is_positive'] else 'neg'}-label ---",
                      flush=True)
                print(f"[steer]   statement: {entry['statement']}", flush=True)
                for name, gen in entry["generations"].items():
                    print(f"[steer]   [{name}]\n{gen.get('text', '')}\n",
                          flush=True)
                    ds = gen.get("downstream")
                    if ds:
                        for pname, d in ds.items():
                            ms = ("-" if d["mean_steered"] is None
                                  else f"{d['mean_steered']:.4g}")
                            print(f"[steer]     downstream {pname} (L{d['layer']}): "
                                  f"mean_all={d['mean_all']:.4g} "
                                  f"mean_steered={ms}", flush=True)

        elapsed = time.perf_counter() - loop_t0
        rate = elapsed / done
        eta = rate * (n_ctx_total - done)
        print(f"[steer]   {done}/{n_ctx_total} contexts "
              f"({elapsed:.0f}s elapsed, {rate:.1f}s/context, "
              f"~{eta:.0f}s ETA)", flush=True)

        # Checkpoint after every batch so a partial run is recoverable.
        checkpoint(done)

    checkpoint(n_ctx_total, complete=True)
    n_written = sum(len(v) for sec in results.values() for v in sec.values())

    print("[steer] generation wall time per variant "
          f"({n_written} contexts each):")
    for name, secs in gen_seconds_by_variant.items():
        print(f"    {name:>10}: {secs:8.1f}s")
    print(f"    {'total':>10}: {sum(gen_seconds_by_variant.values()):8.1f}s")

    if downstream_meter is not None:
        _print_downstream_summary(out["downstream_summary"])

    print(f"[steer] wrote {n_written} contexts x {n_per_context} generations "
          f"-> {out_path}")
    if activations_path is not None:
        n_act = sum(
            len(recs) for cats in activations_by_cluster.values()
            for recs in cats.values()
        )
        print(f"[steer] wrote {n_act} baseline probe-activation records "
              f"({len(activations_by_cluster)} clusters) -> {activations_path}")
    return out_path


def main() -> None:
    args = parse_args()

    # Set up the API evaluator once (one client + template reused across probes).
    eval_template = None
    eval_client = None
    eval_multipliers: list[float] = []
    if args.api_evaluate:
        eval_template = Path(args.api_evaluate_template).read_text()
        eval_client = make_anthropic_client()
        eval_multipliers = (
            list(args.api_evaluate_multiplier)
            if args.api_evaluate_multiplier is not None
            else list(args.target_activation_multiplier)
        )

    model_cache: dict = {}
    for raw in args.probes_path:
        probes_path = Path(raw)
        print(f"\n=== steering probe: {probes_path} ===")
        out_path = run_for_probe(probes_path, args, model_cache)
        if args.api_evaluate:
            evaluate_json_file(
                out_path, model=args.api_model, template=eval_template,
                evaluate_baseline=args.api_evaluate_baseline,
                evaluate_multipliers=eval_multipliers, client=eval_client,
                max_tokens=args.api_max_tokens,
                temperature=args.api_temperature,
            )


if __name__ == "__main__":
    main()
