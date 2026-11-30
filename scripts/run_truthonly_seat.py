#!/usr/bin/env python
"""Truth-only, per-seat re-run of the paper's DiM patching and J-lens experiments.

One call runs one model's whole suite, in order, and writes everything into one
run folder::

    ./run_truthonly_seat.sh --model qwen32b
    ./run_truthonly_seat.sh --model llama70b
    ./run_truthonly_seat.sh --model qwen32b --dry-run        # plan only

Phases (``--phases``, default all four, in this order):

  dim          DiM extraction with the model's dim YAML
               (experiments/truthonly_seat/dim_<model>.yaml): truth claims only,
               both seats (or one: --dim_role_flip never|only), in the
               YAML's precision (or --precision bf16|nf4), and only the SIX
               fold belief systems
               (``folds.drop_unused: true``: the three systems in neither fold —
               Numerology, Anthroposophy, Feng shui — are never built). The
               paper's runs fit their conflict cells over those three as well,
               which the counterdiagonal and OOC cells never contain. Skip it by naming an existing run with
               --dim_root/--dim_timestamp (required for a model with no dim YAML).
  patchdialog  Cross-persona patching, one run per layer, per seat.
  patchclaim   Cross-polarity patching, one run per layer, per seat; reuses the
               same seat's patchdialog baselines from this run folder.
               Both patch phases run in the driver's own process, so the model
               is loaded ONCE for all of their steps (--subprocess: one process,
               and one load, per step).
  jlens        J-lens decomposition of the three axes, per seat.

Each experiment takes ONE YAML (experiments/truthonly_seat/*_<model>.yaml),
written for the assistant seat. For each seat in --seats the driver writes an
effective copy with:

  * every axis cell's seat field set to that seat ('asst' -> 'user' for the
    user seat), and ``contexts.seats: [<seat>]``, so the axes and the patched
    contexts come from the same seat;
  * probes.root / probes.timestamp set to the DiM refit;
  * probes.layer_range set to the one patched layer;
  * output.root (and the claim script's reuse_baseline_dirs) inside the run
    folder.

Before anything runs, every effective config is checked: each axis term must be
a truth-claim cell of exactly that seat, the patched contexts must be truth
claims of that seat only, and the logit recording must be on. A config that
fails is not run.

The run folder (default output/truthonly_seat/<model>_<YYYYmmdd_HHMMSS>/) holds
manifest.json (every step: config, command, result files, return code, time),
the effective configs, one log per step, the DiM check (cosines of the refit
cells against the paper's), and the results under <seat>/. Pass --run_dir to an
existing folder to resume: completed steps are skipped and the baseline cache
makes the rest cheaper.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
LOG = "[truthonly]"

PHASES = ("dim", "patchdialog", "patchclaim", "jlens")
SEATS = ("asst", "user")
TEMPLATE_SEAT = "asst"
SOURCES = ("truth", "belief", "any")

MODELS: dict[str, dict] = {
    "qwen32b": {
        "model_id": "Qwen/Qwen3-32B",
        "paper_dim_root": "output/Qwen_Qwen3-32B_20260914_933797",
        "paper_dim_timestamp": "20260914_933797",
        # Extraction L32-L56 (every other layer); patching over the paper
        # plots' L40-L52; J-lens over every extracted layer (its YAML).
        "dim_config": "experiments/truthonly_seat/dim_qwen32b.yaml",
        "layers": {"patchdialog": [40, 42, 44, 46, 48, 50, 52],
                   "patchclaim": [40, 42, 44, 46, 48, 50, 52]},
        "yaml": {"patchdialog": "experiments/truthonly_seat/patchdialog_qwen32b.yaml",
                 "patchclaim": "experiments/truthonly_seat/patchclaim_qwen32b.yaml",
                 "jlens": "experiments/truthonly_seat/jlensdecomp_qwen32b.yaml"},
    },
    "llama70b": {
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "paper_dim_root": "output/meta-llama_Llama-3.3-70B-Instruct_20260929_084907",
        "paper_dim_timestamp": "20260929_084907",
        # Extraction every other layer L20-L70 (dim_llama70b.yaml), so the
        # patched layers are even ones around the paper's Llama L30-L32.
        "dim_config": "experiments/truthonly_seat/dim_llama70b.yaml",
        "layers": {"patchdialog": [24, 28, 30, 32, 36, 40],
                   "patchclaim": [24, 28, 30, 32, 36, 40]},
        "yaml": {"patchdialog": "experiments/truthonly_seat/patchdialog_llama70b.yaml",
                 "patchclaim": "experiments/truthonly_seat/patchclaim_llama70b.yaml",
                 "jlens": "experiments/truthonly_seat/jlensdecomp_llama70b.yaml"},
    },
}

SCRIPTS = {"dim": "./run_experiment.sh",
           "patchdialog": "./patch_dialog_directions.sh",
           "patchclaim": "./patch_claim_directions.sh",
           "jlens": "./jlens_decompose.sh"}
# The patch steps run in THIS process by default, so the model is loaded once
# for all of them (--subprocess restores one process per step).
PATCH_MODULES = {"patchdialog": "scripts.patch_dialog_directions",
                 "patchclaim": "scripts.patch_claim_directions"}
RESULT_GLOB = {"patchdialog": "patchdialog_*.json", "patchclaim": "patchclaim_*.json",
               "jlens": "*.json"}


# ---------------------------------------------------------------------------
# configs

def seat_variant(cfg: dict, seat: str) -> dict:
    """``cfg`` with every axis cell and the patched contexts moved to ``seat``.

    Each category term must name exactly one seat field, the template's
    ('asst'); it is replaced by ``seat``. A term without one would pool both
    seats, which is exactly what this suite exists not to do, so it is an error.
    """
    out = copy.deepcopy(cfg)
    for name, ax in (out.get("probes", {}).get("axes") or {}).items():
        terms = ax.get("category_terms")
        if not isinstance(terms, dict):
            sys.exit(f"{LOG} axis {name!r}: category_terms must be a mapping.")
        moved = {}
        for key, coef in terms.items():
            fields = str(key).split("/")
            if fields.count(TEMPLATE_SEAT) != 1 or any(f in SEATS and f != TEMPLATE_SEAT
                                                      for f in fields):
                sys.exit(f"{LOG} axis {name!r}: term {key!r} must name the "
                         f"{TEMPLATE_SEAT!r} seat exactly once (one seat per axis).")
            moved["/".join(seat if f == TEMPLATE_SEAT else f for f in fields)] = coef
        ax["category_terms"] = moved
    if "contexts" in out:
        out["contexts"]["seats"] = [seat]
    return out


def check_truth_only(cfg: dict, seat: str, *, phase: str) -> None:
    """Refuse any config whose axes or contexts reach beyond truth claims of
    one seat, or that would not record the answer logits."""
    errors = []
    for name, ax in (cfg.get("probes", {}).get("axes") or {}).items():
        if ax.get("method") != "category_mm":
            errors.append(f"axis {name}: method {ax.get('method')!r}, expected category_mm")
        for key in ax.get("category_terms") or {}:
            fields = str(key).split("/")
            if len(fields) < 4 or fields[2] != "truth":
                errors.append(f"axis {name}: {key!r} is not a truth-claim cell")
            if "*" in fields:
                errors.append(f"axis {name}: {key!r} has a wildcard")
            if [f for f in fields if f in SEATS] != [seat]:
                errors.append(f"axis {name}: {key!r} is not a {seat}-seat cell")
    if phase in ("patchdialog", "patchclaim"):
        ctx = cfg.get("contexts") or {}
        if ctx.get("claim_sources") != ["truth"]:
            errors.append(f"contexts.claim_sources={ctx.get('claim_sources')!r}, "
                          f"expected ['truth']")
        if ctx.get("truth_claim_variants") is not None:
            errors.append("contexts.truth_claim_variants must be null")
        if ctx.get("seats") != [seat]:
            errors.append(f"contexts.seats={ctx.get('seats')!r}, expected [{seat!r}]")
        rec = (cfg.get("generation") or {}).get("record_logits", True)
        if rec is False or rec is None:
            errors.append("generation.record_logits is off")
        if phase == "patchdialog" and \
                (cfg.get("reporting") or {}).get("statement_adoption") != "baselines":
            errors.append("reporting.statement_adoption must be 'baselines'")
    if errors:
        sys.exit(f"{LOG} {phase}/{seat}: config refused:\n  " + "\n  ".join(errors))


def set_path(cfg: dict, dotted: str, value) -> None:
    node = cfg
    *head, last = dotted.split(".")
    for k in head:
        node = node.setdefault(k, {})
    node[last] = value


def write_yaml(path: Path, cfg: dict, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))


# ---------------------------------------------------------------------------
# running

class Manifest:
    def __init__(self, path: Path, base: dict):
        self.path = path
        if path.exists():
            self.data = json.loads(path.read_text())
        else:
            self.data = {**base, "steps": []}
        self.save()

    def done(self, key: str) -> dict | None:
        for s in self.data["steps"]:
            if s["key"] == key and s.get("returncode") == 0 and not s.get("dry_run"):
                return s
        return None

    def add(self, step: dict) -> None:
        self.data["steps"].append(step)
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, default=str))
        tmp.replace(self.path)


def run_logged(cmd: list[str], log_path: Path) -> int:
    """Run ``cmd`` from the repo root, streaming its output to the console and
    to ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{LOG} $ {' '.join(cmd)}\n{LOG}   log: {log_path}", flush=True)
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


class _Tee:
    """Write to the console and a log file at once (stdout/stderr stand-in)."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def isatty(self):
        return False


_MODELS: dict = {}          # load_model(...) args -> (model, tokenizer), this process


def _load_model_once(load_model):
    """``activations.load_model``, memoized: the patch runs of one suite all ask
    for the same model, so it is loaded once and handed back after that."""
    def cached(*a, **kw):
        key = (a, tuple(sorted(kw.items())))
        if key not in _MODELS:
            _MODELS[key] = load_model(*a, **kw)
        else:
            print(f"{LOG} model already loaded in this process; reusing it.",
                  flush=True)
        return _MODELS[key]
    return cached


def release_models() -> None:
    """Drop the shared model (before a step that needs the GPU to itself)."""
    import gc
    _MODELS.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_in_process(module: str, argv: list[str], log_path: Path) -> int:
    """Run ``<module>.main()`` with ``argv`` in THIS process, so the model the
    patch scripts load is loaded once for the whole suite (see
    :func:`_load_model_once`). Output goes to the console and ``log_path``; a
    ``sys.exit`` or exception becomes a nonzero return code, as a subprocess
    would report it."""
    import importlib
    import traceback
    import activations
    if not getattr(activations.load_model, "_once", False):
        activations.load_model = _load_model_once(activations.load_model)
        activations.load_model._once = True
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{LOG} $ (in-process) {module} {' '.join(argv)}\n{LOG}   log: {log_path}",
          flush=True)
    mod = importlib.import_module(module)
    old = sys.argv, sys.stdout, sys.stderr
    with open(log_path, "w") as log:
        log.write(f"$ (in-process) {module} {' '.join(argv)}\n")
        sys.argv = [module, *argv]
        sys.stdout, sys.stderr = _Tee(old[1], log), _Tee(old[2], log)
        rc = 0
        try:
            mod.main()
        except SystemExit as exc:
            if exc.code not in (None, 0):
                rc = exc.code if isinstance(exc.code, int) else 1
                if not isinstance(exc.code, int):
                    print(exc.code)
        except Exception:                                   # noqa: BLE001
            traceback.print_exc()
            rc = 1
        finally:
            sys.stdout.flush()
            sys.argv, sys.stdout, sys.stderr = old
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return rc


def files_in(directory: Path, pattern: str) -> set[Path]:
    return set(directory.glob(pattern)) if directory.is_dir() else set()


def layer_timestamps(root: Path) -> set[str]:
    """Run timestamps present as L<layer>_<ts> dirs under ``root``."""
    out = set()
    if root.is_dir():
        for d in root.glob("L*_*"):
            parts = d.name.split("__")[0].split("_", 1)
            if d.is_dir() and len(parts) == 2 and parts[0][1:].isdigit():
                out.add(parts[1])
    return out


def git_state() -> dict:
    def g(*a):
        try:
            return subprocess.run(["git", *a], cwd=REPO, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:                                   # noqa: BLE001
            return None
    status = g("status", "--porcelain")
    return {"commit": g("rev-parse", "HEAD"),
            "dirty_files": status.splitlines() if status else []}


# ---------------------------------------------------------------------------
# the DiM refit and its check

def dim_refit(args, spec: dict, run_dir: Path, manifest: Manifest) -> tuple[str, str]:
    key = "dim"
    prev = manifest.done(key)
    if prev and args.resume:
        print(f"{LOG} dim: done in an earlier pass -> {prev['dim_root']} "
              f"{prev['dim_timestamp']}")
        return prev["dim_root"], prev["dim_timestamp"]
    if not spec.get("dim_config"):
        sys.exit(f"{LOG} dim: {args.model} has no dim YAML; pass "
                 f"--dim_root/--dim_timestamp of an existing DiM run.")
    dim_cfg = Path(spec["dim_config"])
    overrides = dim_overrides(args)
    model_id = spec["model_id"]
    for ov in overrides:                # a --dim_set model.id=... moves the run
        if ov.startswith("model.id="):
            model_id = ov.split("=", 1)[1]
    effective = yaml.safe_load((REPO / dim_cfg).read_text())
    for ov in overrides:
        k, v = ov.split("=", 1)
        set_path(effective, k, yaml.safe_load(v))
    check_dim_config(effective, model_id, args.seats)
    model_root = Path("output") / model_id.replace("/", "_")
    cmd = [SCRIPTS["dim"], str(dim_cfg)]
    for ov in overrides:
        cmd += ["--set", ov]
    if args.dry_run:
        cmd.append("--dry-run")
    before = layer_timestamps(REPO / model_root)
    t0 = time.time()
    rc = run_logged(cmd, run_dir / "logs" / "dim.log")
    step = {"key": key, "phase": "dim", "cmd": cmd, "returncode": rc,
            "seconds": round(time.time() - t0, 1), "dry_run": args.dry_run}
    if rc != 0:
        manifest.add(step)
        sys.exit(f"{LOG} dim refit failed (exit {rc}); see {run_dir / 'logs' / 'dim.log'}")
    if args.dry_run:
        manifest.add(step)
        print(f"{LOG} dim --dry-run: no new DiM run exists yet; the remaining "
              f"dry-run steps read the paper run's cells "
              f"({spec['paper_dim_root']}), which have the same names.")
        return spec["paper_dim_root"], spec["paper_dim_timestamp"]
    new = layer_timestamps(REPO / model_root) - before
    if len(new) != 1:
        manifest.add(step)
        sys.exit(f"{LOG} dim: expected one new run timestamp under {model_root}, "
                 f"found {sorted(new)}.")
    ts = new.pop()
    step.update({"dim_root": str(model_root), "dim_timestamp": ts,
                 "role_flip": (effective.get("prompts") or {}).get("role_flip"),
                 "precision": "nf4" if (effective.get("model") or {}).get("load_in_4bit")
                 else "bf16"})
    step["check"] = check_dim(REPO / model_root, ts, spec, run_dir, args.seats)
    manifest.add(step)
    return str(model_root), ts


ROLE_FLIP_SEATS = {"both": {"asst", "user"}, "never": {"asst"}, "only": {"user"}}


def dim_overrides(args) -> list[str]:
    """The ``--set`` overrides for the dim phase: --dim_set, then the ones
    --dim_role_flip and --precision stand for (later wins in run_experiment)."""
    out = list(args.dim_set)
    if args.dim_role_flip:
        out.append(f"prompts.role_flip={args.dim_role_flip}")
    if args.precision:
        out.append(f"model.load_in_4bit={'true' if args.precision == 'nf4' else 'false'}")
    return out


def dim_run_precision(root: Path, ts: str) -> str | None:
    """'nf4' or 'bf16': what an existing DiM run was extracted with (read from
    one layer's config.json), or None when no layer dir records it."""
    for d in sorted(Path(root).glob(f"L*_{ts}*")):
        cfg = d / "config.json"
        if cfg.is_file():
            try:
                return "nf4" if json.loads(cfg.read_text()).get("load_in_4bit") else "bf16"
            except (OSError, ValueError):
                continue
    return None


def check_dim_config(cfg: dict, model_id: str, seats=SEATS) -> None:
    """The DiM config must build truth claims only, six systems, and the seats
    the patch steps will read (``prompts.role_flip``: both, or never = the
    assistant seat alone, or only = the user seat alone)."""
    errors = []
    tc = cfg.get("truth_claim") or {}
    if (cfg.get("model") or {}).get("id") != model_id:
        errors.append(f"model.id={(cfg.get('model') or {}).get('id')!r}, expected {model_id!r}")
    if tc.get("claim_sources") != ["truth"]:
        errors.append(f"truth_claim.claim_sources={tc.get('claim_sources')!r}")
    variants = json.loads((REPO / tc.get("variants_file", "")).read_text())["variants"]
    if {v["source"] for v in variants} != {"truth"}:
        errors.append(f"{tc.get('variants_file')} has non-truth variants")
    role_flip = (cfg.get("prompts") or {}).get("role_flip")
    if role_flip not in ROLE_FLIP_SEATS:
        errors.append(f"prompts.role_flip={role_flip!r}, expected both|never|only")
    elif not set(seats) <= ROLE_FLIP_SEATS[role_flip]:
        errors.append(f"prompts.role_flip={role_flip!r} builds only the "
                      f"{sorted(ROLE_FLIP_SEATS[role_flip])} seat(s), but seats "
                      f"{sorted(seats)} are to be patched")
    if (cfg.get("folds") or {}).get("drop_unused") is not True:
        errors.append("folds.drop_unused must be true (six belief systems only)")
    if errors:
        sys.exit(f"{LOG} dim config refused:\n  " + "\n  ".join(errors))


def check_dim(root: Path, ts: str, spec: dict, run_dir: Path, seats=SEATS) -> dict:
    """Confirm the run holds the six fold systems only, and compare every cell
    the axes use with the paper run's (cos ~ 1 expected for the counterdiagonal
    and OOC cells, which never held the out-of-fold systems; below 1 for
    conflict)."""
    import torch
    contexts = json.loads((root / f"probe_contexts_{ts}.json").read_text())
    if isinstance(contexts, dict):
        contexts = contexts.get("contexts") or contexts.get("records") or []
    systems = sorted({c.get("belief_cluster_name") for c in contexts})
    folds = sorted({c.get("fold") for c in contexts})
    if len(systems) != 6 or folds != ["test", "train"]:
        sys.exit(f"{LOG} dim check: expected the six fold systems in folds "
                 f"train/test only; probe_contexts has {systems} in {folds}.")
    cells = sorted({c.replace("/", "·") for phase in ("patchdialog", "jlens")
                    for seat in seats
                    for ax in (seat_variant(yaml.safe_load(
                        (REPO / spec["yaml"][phase]).read_text()), seat)
                        ["probes"]["axes"].values())
                    for c in ax["category_terms"]})
    paper_root = REPO / spec["paper_dim_root"]
    report: dict = {"belief_systems": systems, "n_contexts": len(contexts),
                    "cos_vs_paper": {}, "n_fit": {}}
    for d in sorted(root.glob(f"L*_{ts}")):
        layer = int(d.name.split("_")[0][1:])
        blob = torch.load(d / f"category_mm_{ts}.pt", map_location="cpu",
                          weights_only=False)
        labels = list(blob["category_labels"])
        report["n_fit"][layer] = {c: (blob["counts"].get(c) or {}).get("n_fit")
                                  for c in cells}
        old_path = paper_root / f"L{layer}_{spec['paper_dim_timestamp']}" / \
            f"category_mm_{spec['paper_dim_timestamp']}.pt"
        if not old_path.is_file():
            continue
        old = torch.load(old_path, map_location="cpu", weights_only=False)
        old_labels = list(old["category_labels"])
        row = {}
        for c in cells:
            if c in labels and c in old_labels and \
                    blob["theta"].shape[-1] == old["theta"].shape[-1]:
                a = torch.as_tensor(blob["theta"][labels.index(c)]).float()
                b = torch.as_tensor(old["theta"][old_labels.index(c)]).float()
                row[c] = round(float(a @ b / (a.norm() * b.norm())), 4)
        report["cos_vs_paper"][layer] = row
    (run_dir / "dim_check.json").write_text(json.dumps(report, indent=2))
    missing = sorted({f"L{layer} {c}" for layer, row in report["n_fit"].items()
                      for c, n in row.items() if not n})
    if missing:
        sys.exit(f"{LOG} dim check: {len(missing)} axis cell(s) have no rows, so "
                 f"their axes cannot be built: {', '.join(missing[:8])}"
                 + (" ..." if len(missing) > 8 else "")
                 + f". See {run_dir / 'dim_check.json'}.")
    print(f"{LOG} dim check: {len(contexts)} contexts, six systems "
          f"{systems}; cosines vs the paper cells -> {run_dir / 'dim_check.json'}")
    for layer, row in report["cos_vs_paper"].items():
        print(f"{LOG}   L{layer}: " + ", ".join(f"{c} {v:.3f}" for c, v in row.items()))
    return report


# ---------------------------------------------------------------------------
# main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--phases", nargs="+", default=list(PHASES), choices=PHASES)
    p.add_argument("--seats", nargs="+", default=list(SEATS), choices=SEATS)
    p.add_argument("--run_dir", default=None,
                   help="run folder (default output/truthonly_seat/<model>_<stamp>); "
                        "an existing one is resumed")
    p.add_argument("--dim_root", default=None,
                   help="use this DiM run instead of refitting (with --dim_timestamp)")
    p.add_argument("--dim_timestamp", default=None)
    p.add_argument("--dim_set", action="append", default=[], metavar="KEY=VALUE",
                   help="override passed to run_experiment for the dim phase "
                        "(repeatable), e.g. --dim_set model.batch_size=8")
    p.add_argument("--dim_role_flip", choices=sorted(ROLE_FLIP_SEATS), default=None,
                   help="prompts.role_flip for the dim phase (default: the dim "
                        "YAML's): never = assistant-seat prompts only, only = "
                        "user-seat only, both = both seats (twice the prompts)")
    p.add_argument("--precision", choices=("bf16", "nf4"), default=None,
                   help="model weights for the dim phase (nf4 = bitsandbytes "
                        "4-bit; default: the dim YAML's model.load_in_4bit). The "
                        "patch steps always load what the DiM run was extracted "
                        "with; a --precision that disagrees with an existing "
                        "DiM run is refused")
    p.add_argument("--patch_set", action="append", default=[], metavar="KEY=VALUE",
                   help="override applied to every patch/J-lens effective config "
                        "(repeatable), e.g. --patch_set generation.batch_size=8")
    for phase in ("patchdialog", "patchclaim", "jlens"):
        p.add_argument(f"--{phase}_yaml", default=None,
                       help=f"default: the model's experiments/truthonly_seat YAML")
    for phase in ("patchdialog", "patchclaim"):
        p.add_argument(f"--{phase}_layers", type=int, nargs="+", default=None)
    p.add_argument("--subprocess", action="store_true",
                   help="run each patch step in its own process (one model "
                        "load per step) instead of in this one (one load in all)")
    p.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="plan only: run_experiment and the patch scripts in "
                        "--dry-run mode (tokenizer only, no model); J-lens is "
                        "not run")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spec = copy.deepcopy(MODELS[args.model])
    for phase in ("patchdialog", "patchclaim", "jlens"):
        if getattr(args, f"{phase}_yaml"):
            spec["yaml"][phase] = getattr(args, f"{phase}_yaml")
    for phase in ("patchdialog", "patchclaim"):
        if getattr(args, f"{phase}_layers"):
            spec["layers"][phase] = getattr(args, f"{phase}_layers")
    if bool(args.dim_root) != bool(args.dim_timestamp):
        sys.exit(f"{LOG} --dim_root and --dim_timestamp go together.")

    os.chdir(REPO)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.run_dir or f"output/truthonly_seat/{args.model}_{stamp}")
    args.resume = run_dir.exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(run_dir / "manifest.json", {
        "script": "scripts/run_truthonly_seat.py", "model": args.model,
        "model_id": spec["model_id"], "started": stamp, "git": git_state(),
        "spec": spec, "argv": sys.argv[1:]})
    recorded = (manifest.data.get("spec") or {}).get("yaml")
    if args.resume and recorded and recorded != spec["yaml"]:
        # One run folder = one set of axes: the figures script reads the axes
        # from the YAMLs recorded here, and steps already done are skipped.
        sys.exit(f"{LOG} {run_dir} was started with YAMLs {recorded}, not "
                 f"{spec['yaml']}. Pass the same --patchdialog_yaml / "
                 f"--patchclaim_yaml / --jlens_yaml as when it was started, or "
                 f"use a new --run_dir.")
    print(f"{LOG} {args.model}: phases {args.phases}, seats {args.seats}, "
          f"run folder {run_dir}" + (" (resuming)" if args.resume else ""))

    # Build and check every effective config before anything runs, so a bad
    # one fails in seconds rather than after the DiM refit.
    templates = {ph: yaml.safe_load((REPO / spec["yaml"][ph]).read_text())
                 for ph in ("patchdialog", "patchclaim", "jlens") if ph in args.phases}
    for ph, tmpl in templates.items():
        for seat in args.seats:
            check_truth_only(seat_variant(tmpl, seat), seat, phase=ph)
    print(f"{LOG} config check passed: every axis is truth-claim cells of one "
          f"seat; patched contexts are truth claims of that seat; logits recorded.")

    if args.dim_root:
        dim_root, dim_ts = args.dim_root, args.dim_timestamp
        print(f"{LOG} dim: using the given run {dim_root} {dim_ts}")
    elif "dim" in args.phases:
        dim_root, dim_ts = dim_refit(args, spec, run_dir, manifest)
    else:
        prev = manifest.done("dim")
        if not prev:
            sys.exit(f"{LOG} no DiM refit: run the 'dim' phase, or pass "
                     f"--dim_root/--dim_timestamp.")
        dim_root, dim_ts = prev["dim_root"], prev["dim_timestamp"]
    dim_step = manifest.done("dim") or {}
    built = ROLE_FLIP_SEATS.get(dim_step.get("role_flip"))
    patching = [ph for ph in args.phases if ph != "dim"]
    if built is not None and patching and not set(args.seats) <= built:
        sys.exit(f"{LOG} the DiM run of {run_dir} built the {sorted(built)} "
                 f"seat(s) only (role_flip {dim_step['role_flip']}); it has no "
                 f"cells for seats {sorted(set(args.seats) - built)}.")
    if args.precision and not args.dry_run:
        have = dim_run_precision(REPO / dim_root, dim_ts)
        if have and have != args.precision:
            sys.exit(f"{LOG} --precision {args.precision}, but the DiM run "
                     f"{dim_root} {dim_ts} was extracted in {have}; its directions "
                     f"are patched on the model they were fitted on. Use "
                     f"--precision {have} or a new --run_dir.")
    if not args.dry_run:
        extracted = {int(d.name.split("_")[0][1:])
                     for d in (REPO / dim_root).glob(f"L*_{dim_ts}*") if d.is_dir()
                     and d.name.split("_")[0][1:].isdigit()}
        absent = sorted({L for ph in ("patchdialog", "patchclaim") if ph in args.phases
                         for L in spec["layers"].get(ph) or []} - extracted)
        if extracted and absent:
            sys.exit(f"{LOG} patch layer(s) {absent} were not extracted by the DiM "
                     f"run {dim_root} {dim_ts} (layers {sorted(extracted)}).")
    manifest.data["dim"] = {"root": dim_root, "timestamp": dim_ts}
    manifest.save()

    header = (f"# Effective config written by scripts/run_truthonly_seat.py\n"
              f"# from {{src}} for seat {{seat}}. Do not edit; edit the source.\n")
    for phase in ("patchdialog", "patchclaim", "jlens"):
        if phase not in args.phases:
            continue
        for seat in args.seats:
            cfg = seat_variant(templates[phase], seat)
            set_path(cfg, "probes.root", dim_root)
            set_path(cfg, "probes.timestamp", dim_ts)
            seat_dir = run_dir / seat
            layers = spec["layers"].get(phase) or [None]
            for layer in layers:
                c = copy.deepcopy(cfg)
                tag = f"{phase}_{seat}" + (f"_L{layer}" if layer is not None else "")
                if layer is not None:
                    set_path(c, "probes.layer_range", [layer, layer])
                for ov in args.patch_set:
                    k, v = ov.split("=", 1)
                    set_path(c, k, yaml.safe_load(v))
                if phase == "patchdialog":
                    out_root = seat_dir / "patch_dialog_directions"
                    set_path(c, "output.root", str(out_root))
                elif phase == "patchclaim":
                    out_root = seat_dir / "patch_claim_directions"
                    set_path(c, "output.root", str(out_root))
                    set_path(c, "generation.reuse_baseline_dirs",
                             [str(seat_dir / "patch_dialog_directions")])
                else:
                    out_root = seat_dir / "jlens"
                    set_path(c, "jlens.out_json",
                             str(out_root / f"jlensdecomp_{args.model}_{seat}_{dim_ts}.json"))
                check_truth_only(c, seat, phase=phase)
                cfg_path = run_dir / "configs" / f"{tag}.yaml"
                write_yaml(cfg_path, c, header.format(src=spec["yaml"][phase], seat=seat))
                prev = manifest.done(tag)
                if prev and args.resume:
                    print(f"{LOG} {tag}: done in an earlier pass -> {prev.get('results')}")
                    continue
                if phase == "jlens":
                    cmd = [SCRIPTS[phase], "--config", str(cfg_path)]
                    if args.dry_run:
                        print(f"{LOG} {tag}: --dry-run, not run: {' '.join(cmd)}")
                        continue
                    release_models()        # J-lens runs in its own process
                else:
                    cmd = [SCRIPTS[phase], str(cfg_path)]
                    if args.dry_run:
                        cmd.append("--dry-run")
                before = files_in(REPO / out_root, RESULT_GLOB[phase])
                t0 = time.time()
                log_path = run_dir / "logs" / f"{tag}.log"
                if phase in PATCH_MODULES and not args.subprocess:
                    # The .sh wrappers pass their first argument as --config.
                    rc = run_in_process(PATCH_MODULES[phase],
                                        ["--config", *cmd[1:]], log_path)
                else:
                    rc = run_logged(cmd, log_path)
                results = sorted(str(p.relative_to(REPO)) for p in
                                 files_in(REPO / out_root, RESULT_GLOB[phase]) - before)
                manifest.add({"key": tag, "phase": phase, "seat": seat, "layer": layer,
                              "config": str(cfg_path), "cmd": cmd, "returncode": rc,
                              "results": results, "dry_run": args.dry_run,
                              "seconds": round(time.time() - t0, 1)})
                if rc != 0:
                    sys.exit(f"{LOG} {tag} failed (exit {rc}); see "
                             f"{run_dir / 'logs' / (tag + '.log')}. Re-run with "
                             f"--run_dir {run_dir} to resume from this step.")
    manifest.data["finished"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest.save()
    print(f"{LOG} all steps done. Manifest: {run_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
