#!/usr/bin/env python
"""Fetch a truth-only per-seat suite run, make its paper figures and numbers,
and copy the figures into the paper repo.

The suite is run on the pod by ``./run_truthonly_seat.sh --model qwen32b``
(scripts/run_truthonly_seat.py), which writes one run folder,
``output/truthonly_seat/<model>_<stamp>/``, with a ``manifest.json`` naming the
DiM run and every patching / J-lens result file. This script reads that
manifest, so no timestamp is ever typed by hand.

ON THE POD (recommended: nothing large is downloaded), after the suite finished:

    python scripts/make_truthonly_figures.py --run_dir latest --steps plots numbers copy

writes everything to <run_dir>/figures/: per-seat figures and numbers_<seat>.md,
and paper/ with the figures under their paper names. Download only that folder
and copy paper/*.png into the paper's figures/.

LOCALLY instead (pulls the run folder and the DiM run's files first):

    # 1. fetch (the run folder + the DiM run's files only), 2. plot, 3. numbers
    python scripts/make_truthonly_figures.py --fetch root@<POD_IP> --port <PORT> \\
        --run_dir latest
    # 4. copy the figures into the paper (refuses to overwrite without --overwrite)
    python scripts/make_truthonly_figures.py --run_dir output/truthonly_seat/qwen32b_<stamp> \\
        --steps copy --figures_dir <paper_figures_dir>

``--run_dir latest`` is the newest ``output/truthonly_seat/<model>_*`` folder:
on the pod with --fetch, else in this repo. For --fetch use the pod's "SSH over
exposed TCP" endpoint (not the ssh.runpod.io proxy, which does not support rsync).

Steps (``--steps``, default ``fetch plots numbers``; fetch only with --fetch):

  fetch    rsync <pod>:<repo>/<run_dir>/ and the DiM run's files
           (<dim_root>/L*_<ts>/, <dim_root>/*<ts>*) into this repo.
  plots    per seat, into <run_dir>/figures/<seat>/:
             within-condition DiM accuracy   plot_within_category_mm_accuracy.py --seat --truth_only
             DiM plane, magnitudes, heatmap  plot_direction_plane.py, with
                                             experiments/truthonly_seat/dirplane_<model>.yaml
                                             rewritten to the seat
             LR-probe cosines with u, v, w   plot_lr_axis_cosines.py --seat (needs the LR run)
             cross-polarity patching         plot_patchdialog_layers.py, the paper's options
             cross-dialog patching (2 figs)  plot_patchdialog_layers.py, the paper's options
  numbers  per seat, <run_dir>/figures/<seat>/numbers_<seat>.{json,md}: the
           downstream table (Table vpatch-downstream-u), flip rates per layer
           and cell for both patching experiments, the cross-dialog vs
           cross-polarity overlap of v-flips, and the J-lens token lists
           (top 40 per pole and layer) with the random-control |cos|.
  copy     every figure to --figures_dir as <paper stem>_<seat>_<id>.png, where
           <id> is the last six digits of the DiM run timestamp (the paper's
           convention, e.g. ..._933797.png). Without --figures_dir: to
           <run_dir>/figures/paper/ (created; overwritten on a re-run).
           The plots step writes figures_index.json next to the figures in the
           run folder: paper label -> file -> command.

``--paper_runs`` builds the same figures from the PAPER's runs instead (DiM run
20260914_933797 and the patching / J-lens files listed in experiment_runs.tex
§1-4), restricted to one seat's truth cells where the plot builds its own axes.
The patching files keep their pooled paper axes; only the items are filtered by
seat. It is the end-to-end test of this script before the new run exists, and
an old-vs-new comparison afterwards. It never copies into the paper.

Every command run is printed and recorded in figures_index.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:          # for `from scripts.... import` below
    sys.path.insert(0, str(REPO))
LOG = "[figures]"
SEATS = ("asst", "user")
TEMPLATE_SEAT = "asst"

# Per model: the plane config template, the LR run overlaid / compared, and the
# file-name stems of the paper's figures (model part as the paper spells it).
MODELS = {
    "qwen32b": {
        "dirplane": "experiments/truthonly_seat/dirplane_qwen32b.yaml",
        "lr_root": "output/Qwen_Qwen3-32B_20260909_774638",
        "lr_ts": "20260909_774638",
        "stems": {"patchclaim": "patchclaim_endorse-vs-disavow_qwen3-32B",
                  "patchdialog_by_claim": "patch_DiM_dialogs_endorse_by-claim_qwen3-32b",
                  "patchdialog": "patch_DiM_dialogs_qwen3-32b"},
    },
}

# The paper's runs (experiment_runs.tex §1-4), for --paper_runs.
PAPER_RUNS = {
    "qwen32b": {
        "dim_root": "output/Qwen_Qwen3-32B_20260914_933797",
        "dim_ts": "20260914_933797",
        "patchclaim": [f"output/patch_claim_directions/patchclaim_20261014_{s}.json"
                       for s in ("159541", "797779", "199989", "141235", "247126",
                                 "210151", "891117")],
        "patchdialog": [f"output/patch_dialog_directions/patchdialog_{s}.json"
                        for s in ("20261014_335891_L40", "20261013_373846_L42",
                                  "20261013_609300_L44", "20260923_678398_L46",
                                  "20261013_004475", "20260915_085251",
                                  "20261013_837277")],
        "jlens": "output/jlens_decompose/jlensdecomp_qwen32b_mm-orthogonal_20260923_180609.json",
        "out": "output/truthonly_seat/paper_runs_figures",
    },
}

AXIS_NAMES = {"output_verdict": "u", "persona_conflict": "v",
              "answer_persona_agreement": "w", "random_control": "random"}


# ---------------------------------------------------------------------------
# the run

def run(cmd: list[str], *, log: list | None = None, check: bool = True) -> int:
    print(f"{LOG} $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=REPO, env={**_env(), "PYTHONPATH": str(REPO)}).returncode
    if log is not None:
        log.append({"cmd": shlex.join(cmd), "returncode": rc})
    if rc and check:
        sys.exit(f"{LOG} command failed (exit {rc})")
    return rc


def _env() -> dict:
    import os
    return dict(os.environ)


def _rel(path: Path) -> str:
    """``path`` relative to the repo where it is inside it (shorter logs)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def ssh_cmd(args) -> list[str]:
    return ["ssh", "-p", str(args.port)]


def fetch(args) -> Path:
    """rsync the run folder, then the DiM run's files it names."""
    remote = f"{args.fetch}:{args.remote_repo}"
    run_dir = args.run_dir
    if run_dir == "latest":
        out = subprocess.run(
            [*ssh_cmd(args), args.fetch,
             f"ls -1td {args.remote_repo}/output/truthonly_seat/{args.model}_* | head -1"],
            capture_output=True, text=True, check=True).stdout.strip()
        if not out:
            sys.exit(f"{LOG} no output/truthonly_seat/{args.model}_* folder on the pod")
        run_dir = str(Path(out).relative_to(args.remote_repo))
        print(f"{LOG} newest run folder on the pod: {run_dir}")
    rsync = ["rsync", "-az", "--partial", "--stats", "-e", shlex.join(ssh_cmd(args))]
    (REPO / run_dir).mkdir(parents=True, exist_ok=True)
    run([*rsync, f"{remote}/{run_dir}/", f"{REPO / run_dir}/"])
    man = json.loads((REPO / run_dir / "manifest.json").read_text())
    dim_root, ts = man["dim"]["root"], man["dim"]["timestamp"]
    (REPO / dim_root).mkdir(parents=True, exist_ok=True)
    # The DiM root (output/<model>/) can hold other runs: take this one's only.
    run([*rsync, "--include", f"L*_{ts}*/***", "--include", f"*{ts}*",
         "--exclude", "*", f"{remote}/{dim_root}/", f"{REPO / dim_root}/"])
    return Path(run_dir)


class Suite:
    """What one figure set is made from: a DiM run and, per seat, the result files."""

    def __init__(self, *, model, dim_root, dim_ts, files, out_dir, paper_runs=False,
                 dirplane=None):
        self.model, self.dim_root, self.dim_ts = model, str(dim_root), str(dim_ts)
        self.files = files            # {seat: {"patchclaim": [...], "patchdialog": [...], "jlens": path}}
        self.out_dir = Path(out_dir)
        self.paper_runs = paper_runs
        # The plane config template: the one beside the run's patching YAMLs
        # (so the plotted axes are the patched axes), else the model default.
        self.dirplane = dirplane or MODELS[model]["dirplane"]

    @property
    def id(self) -> str:
        return self.dim_ts.split("_")[-1]

    @classmethod
    def from_manifest(cls, run_dir: Path, model: str) -> "Suite":
        man = json.loads((REPO / run_dir / "manifest.json").read_text())
        if man.get("model") != model:
            sys.exit(f"{LOG} {run_dir} is a {man.get('model')} run, not {model}")
        if not man.get("finished"):
            print(f"{LOG} WARNING: the manifest has no 'finished' stamp: the suite "
                  f"may not have completed; plotting what is there.")
        files = {s: {"patchclaim": [], "patchdialog": [], "jlens": None} for s in SEATS}
        for step in man["steps"]:
            if step.get("returncode") != 0 or step.get("dry_run") or "seat" not in step:
                continue
            res = [r for r in step.get("results") or [] if r.endswith(".json")
                   and not Path(r).name.startswith("baselines_")]
            if step["phase"] == "jlens":
                files[step["seat"]]["jlens"] = res[0] if res else None
            else:
                files[step["seat"]][step["phase"]] += res
        return cls(model=model, dim_root=man["dim"]["root"], dim_ts=man["dim"]["timestamp"],
                   files=files, out_dir=Path(run_dir) / "figures",
                   dirplane=dirplane_for(man, model))

    @classmethod
    def from_paper(cls, model: str) -> "Suite":
        p = PAPER_RUNS[model]
        files = {s: {"patchclaim": p["patchclaim"], "patchdialog": p["patchdialog"],
                     "jlens": p["jlens"]} for s in SEATS}
        return cls(model=model, dim_root=p["dim_root"], dim_ts=p["dim_ts"],
                   files=files, out_dir=p["out"], paper_runs=True)


def dirplane_for(man: dict, model: str) -> str:
    """The plane config beside the run's patching YAMLs (``dirplane_<model>.yaml``
    in the same folder), so the plane is drawn on the axes that were patched.
    The patchdialog and patchclaim YAMLs must come from one folder."""
    yamls = (man.get("spec") or {}).get("yaml") or {}
    dirs = {str(Path(yamls[ph]).parent) for ph in ("patchdialog", "patchclaim") if ph in yamls}
    if len(dirs) > 1:
        sys.exit(f"{LOG} the run's patchdialog and patchclaim YAMLs come from different "
                 f"folders {sorted(dirs)}, so their axes may differ; pass --dirplane.")
    for d in dirs:
        cand = Path(d) / f"dirplane_{model}.yaml"
        if (REPO / cand).is_file():
            return str(cand)
    return MODELS[model]["dirplane"]


# ---------------------------------------------------------------------------
# configs

def reseat(obj, seat: str):
    """Every '/'-separated cell spec in ``obj`` (keys and strings, recursively)
    with its 'asst' field set to ``seat`` — the driver's seat rewrite, for the
    plane config's axes, cells, controls, legend names and colours."""
    def one(s):
        if not isinstance(s, str) or "/" not in s:
            return s
        return ",".join("/".join(seat if f == TEMPLATE_SEAT else f for f in spec.split("/"))
                        for spec in s.split(","))
    if isinstance(obj, dict):
        return {one(k): reseat(v, seat) for k, v in obj.items()}
    if isinstance(obj, list):
        return [reseat(v, seat) for v in obj]
    return one(obj)


def plane_config(suite: Suite, seat: str, out_dir: Path) -> Path:
    tmpl = yaml.safe_load((REPO / suite.dirplane).read_text())
    cfg = reseat(copy.deepcopy(tmpl), seat)
    cfg["directions"]["root"] = suite.dim_root
    cfg["directions"]["timestamp"] = suite.dim_ts
    cfg["plot"]["out_tag"] = f"truthonly-{seat}"
    path = out_dir / f"dirplane_{suite.model}_{seat}.yaml"
    path.write_text(f"# Effective plane config for seat {seat}, written by "
                    f"scripts/make_truthonly_figures.py from "
                    f"{suite.dirplane}.\n"
                    + yaml.safe_dump(cfg, sort_keys=False))
    return path


def dim_layers(suite: Suite) -> list[int]:
    import re
    return sorted(int(re.match(r"L(\d+)_", p.name).group(1))
                  for p in (REPO / suite.dim_root).glob(f"L*_{suite.dim_ts}")
                  if (p / f"category_mm_{suite.dim_ts}.pt").exists())


# ---------------------------------------------------------------------------
# plots

def plots(suite: Suite, seat: str, args, index: list) -> None:
    py = sys.executable
    out = suite.out_dir / seat
    (REPO / out).mkdir(parents=True, exist_ok=True)
    f = suite.files[seat]
    stems = MODELS[suite.model]["stems"]
    log: list = []

    def entry(label, src, stem, cmds):
        index.append({"paper_figure": label, "seat": seat, "source": str(src),
                      "paper_name": f"{stem}_{seat}_{suite.id}.png", "commands": cmds})

    # Within-condition accuracy (Fig. DiM_test_acc).
    log = []
    run([py, "scripts/plot_within_category_mm_accuracy.py", suite.dim_root,
         "--timestamp", suite.dim_ts, "--seat", seat, "--truth_only",
         "--out_dir", str(out)], log=log)
    entry("fig:DiM_test_acc", out / f"within_category_mm_accuracy_{seat}_truth_{suite.dim_ts}.png",
          "DiM_acc_within_category", log)

    # Plane, magnitudes, cross-layer heatmap (Figs. DiM-2Dplane, DiM_magnitudes,
    # heatmap_cossim_crosslayer).
    cfg_path = plane_config(suite, seat, REPO / out)
    plane = [py, "scripts/plot_direction_plane.py", "--config", _rel(cfg_path),
             "--out_dir", str(out)]
    log = []
    run(plane, log=log)
    stem = out / f"direction_plane_{suite.dim_ts}__truthonly-{seat}"
    entry("fig:DiM-2Dplane", f"{stem}_trajectory.png", "DiM-plane-trajectories", log)
    entry("fig:DiM_magnitudes_vs_layers", f"{stem}_components.png", "DiM_magnitude_uvw", log)
    entry("fig:heatmap_cossim_crosslayer", f"{stem}_axis_drift.png",
          "heatmap_cossim_crosslayer", log)

    lr_root, lr_ts = MODELS[suite.model]["lr_root"], MODELS[suite.model]["lr_ts"]
    have_lr = (REPO / lr_root).is_dir()
    if args.lr_overlay and have_lr:
        log = []
        run(plane + ["--probe_root", lr_root, "--probe_timestamp", lr_ts,
                     "--set", f"plot.out_tag=truthonly-{seat}-lr{lr_ts.split('_')[-1]}",
                     "--set", "plot.axis_drift=false"], log=log)
        entry("fig:DiM-2Dplane (with LR overlay)",
              out / f"direction_plane_{suite.dim_ts}__truthonly-{seat}-lr{lr_ts.split('_')[-1]}_trajectory.png",
              f"DiM-plane-trajectories_lr{lr_ts.split('_')[-1]}", log)

    # LR-probe cosines with the seat's axes (Fig. lr-dim-cos), at the layers
    # both runs have.
    if have_lr:
        import re
        lr_layers = {int(re.match(r"L(\d+)_", p.name).group(1))
                     for p in (REPO / lr_root).glob(f"L*_{lr_ts}") if (p / "lr.pt").exists()}
        common = sorted(lr_layers & set(dim_layers(suite)))
        if common:
            png = out / f"lr_dim_axis_cosines_{seat}_{suite.id}.png"
            log = []
            run([py, "scripts/plot_lr_axis_cosines.py", "--dim_root", suite.dim_root,
                 "--dim_ts", suite.dim_ts, "--lr_root", lr_root, "--lr_ts", lr_ts,
                 "--layers", *map(str, common), "--seat", seat, "--out", str(png)], log=log)
            entry("fig:lr-dim-cos", png, f"lr_dim_axis_cosines_lr{lr_ts.split('_')[-1]}", log)
    else:
        print(f"{LOG} {lr_root} not here: no LR overlay / LR cosine figure")

    # Patching (Figs. patch_claims_DiM, patch_dialogs_by_claim, patch_dialogs_DiM).
    patch = [py, "scripts/plot_patchdialog_layers.py"]
    if f["patchclaim"]:
        png = out / f"patchclaim_{seat}_{suite.id}.png"
        log = []
        run(patch + [Path(f["patchclaim"][0]).stem.split("_", 1)[1], "--files", *f["patchclaim"],
                     "--seat", seat, "--dialog", "aligned", "--split", "adoption", "truth",
                     "--no_title", "--no_model_label", "--out", str(png)], log=log)
        entry("fig:patch_claims_DiM", png, stems["patchclaim"], log)
    if f["patchdialog"]:
        ts = Path(f["patchdialog"][0]).stem.split("_", 1)[1]
        png = out / f"patchdialog_by-claim_{seat}_{suite.id}.png"
        log = []
        run(patch + [ts, "--files", *f["patchdialog"], "--seat", seat, "--adoption", "endorse",
                     "--contrast", "--split", "truth", "claim_correct", "--no_title",
                     "--out", str(png)], log=log)
        entry("fig:patch_dialogs_by_claim", png, stems["patchdialog_by_claim"], log)
        png = out / f"patchdialog_{seat}_{suite.id}.png"
        log = []
        run(patch + [ts, "--files", *f["patchdialog"], "--seat", seat, "--adoption", "endorse",
                     "--contrast", "--no_title", "--out", str(png)], log=log)
        entry("fig:patch_dialogs_DiM (left panel)", png, stems["patchdialog"], log)


# ---------------------------------------------------------------------------
# numbers

def _load(path) -> dict:
    return json.loads((REPO / path).read_text())


def downstream_table(suite: Suite, seat: str, files: list[str], layer: int) -> dict:
    """Table vpatch-downstream-u: <s_i Δ_i(ℓ')>/σ_ℓ' of the v-patch at ``layer``
    on u at later layers ℓ', for believer-dialog endorse / disavow items, and
    in parentheses the value if the v displacement δ_i were carried forward
    unchanged, <s_i δ_i (v_ℓ·u_ℓ')>/σ_ℓ'. s_i = +1 if the target's unpatched
    answer is 'true'. σ_ℓ' = the run's downstream_summary std of u_ℓ' over all
    prompts (believer and skeptic)."""
    from scripts.plot_lr_axis_cosines import dim_axes
    from scripts.plot_patchdialog_layers import item_adoption, target_answer
    path = next((p for p in files if patched_layer(p) == layer), None)
    if path is None:
        return {"error": f"no cross-polarity run at L{layer}"}
    d = _load(path)
    sig = {int(k): v["std"] for k, v in d["downstream_summary"]["global"]["output_verdict"].items()}
    later = sorted(l for l in sig if l > layer)
    pooled = suite.paper_runs           # the paper's runs patched along pooled axes
    _, v_l, _ = dim_axes(REPO / suite.dim_root, suite.dim_ts, layer, None if pooled else seat)
    cos_vu = {l: float(v_l @ dim_axes(REPO / suite.dim_root, suite.dim_ts, l,
                                       None if pooled else seat)[0]) for l in later}
    acc = defaultdict(lambda: defaultdict(list))
    exp = defaultdict(lambda: defaultdict(list))
    for it in d["results"]:
        if it.get("dialog_side") != "aligned" or it.get("seat") != seat:
            continue
        ad = item_adoption(it)
        if ad not in ("endorse", "disavow"):
            continue
        for direc in ("true_to_false", "false_to_true"):
            g = it["generations"].get(f"patched__persona_conflict_{direc}") or {}
            ds = g.get("downstream")
            ans = target_answer(it, direc)
            if not ds or ans not in ("true", "false"):
                continue
            s = 1 if ans == "true" else -1
            delta_v = ds["persona_conflict"][str(layer)]["delta"]
            for l in later:
                acc[ad][l].append(s * ds["output_verdict"][str(l)]["delta"] / sig[l])
                exp[ad][l].append(s * delta_v * cos_vu[l] / sig[l])
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {"patched_layer": layer, "file": path, "later_layers": later,
            "cos(v_l, u_l')": {l: round(c, 4) for l, c in cos_vu.items()},
            "sigma": {l: round(sig[l], 3) for l in later},
            "rows": {ad: {"n": len(acc[ad][later[0]]) if later else 0,
                          "value": {l: mean(acc[ad][l]) for l in later},
                          "carried_forward": {l: mean(exp[ad][l]) for l in later}}
                     for ad in ("endorse", "disavow")}}


def patched_layer(path) -> int:
    """The one layer a patching result file patched (its config's ``layers``),
    read from the head of the file without loading the items."""
    from scripts.plot_patchdialog_layers import read_config
    layers = (read_config(REPO / path) or {}).get("layers") or []
    if len(set(layers)) != 1:
        sys.exit(f"{LOG} {path}: expected one patched layer, found {layers}")
    return int(layers[0])


def flip_tables(files: list[str], *, where: dict, split: list[str]) -> dict:
    from scripts.plot_patchdialog_layers import flip_counts
    out = {}
    for path in files:
        layer, groups = flip_counts(REPO / path, where=where, split=split)
        out[layer] = {" / ".join(map(str, k)) or "all":
                      {m: {"flipped": c[0], "n": c[1],
                           "rate": round(c[0] / c[1], 3) if c[1] else None}
                       for m, c in g.items() if isinstance(c, tuple)}
                      for k, g in groups.items()}
    return dict(sorted(out.items()))


def v_flip_overlap(claim_files, dialog_files, seat, layer) -> dict:
    """Of the believer-dialog conflict items whose answer the cross-dialog v-patch
    at ``layer`` flips (endorse, contrast), how many the cross-polarity v-patch
    at the same layer also flips. Counted two ways: by (statement, seat), as in
    the paper ("44 of the 46 prompts (statement and role)", paper runs, seats
    pooled), and by prompt (statement, dialog, seat, claim)."""
    from scripts.plot_patchdialog_layers import item_adoption, target_claim
    keys = {"statement_seat": lambda it, claim: (it.get("seat"), it.get("statement")),
            "prompt": lambda it, claim: (it.get("seat"), it.get("belief_cluster_name"),
                                         it.get("dialog_id"), it.get("statement_index"),
                                         it.get("statement_polarity"), claim)}
    dfile = next((p for p in dialog_files if patched_layer(p) == layer), None)
    cfile = next((p for p in claim_files if patched_layer(p) == layer), None)
    if not dfile or not cfile:
        return {"error": f"no L{layer} run of both kinds"}
    dflips = {k: set() for k in keys}
    for it in _load(dfile)["results"]:
        if it.get("seat") != seat or item_adoption(it) != "endorse" or not it.get("baseline_contrast"):
            continue
        if (it.get("flipped") or {}).get("persona_conflict", {}).get("opposed_to_aligned"):
            for k, f in keys.items():
                dflips[k].add(f(it, target_claim(it, "")))
    cflips = {k: set() for k in keys}
    for it in _load(cfile)["results"]:
        if it.get("seat") != seat or it.get("dialog_side") != "aligned":
            continue
        for direc, flipped in ((it.get("flipped") or {}).get("persona_conflict") or {}).items():
            if flipped:
                for k, f in keys.items():
                    cflips[k].add(f(it, target_claim(it, direc)))
    return {"layer": layer, "files": [dfile, cfile],
            **{k: {"cross_dialog_v_flips": len(dflips[k]),
                   "also_flipped_by_cross_polarity_v": len(dflips[k] & cflips[k]),
                   "cross_polarity_v_flips": len(cflips[k])} for k in keys}}


def jlens_lists(path) -> dict:
    d = _load(path)
    out = {}
    for axis, by_layer in d["results"].items():
        name = AXIS_NAMES.get(axis, axis)
        out[name] = {}
        for layer, r in sorted(by_layer.items(), key=lambda kv: int(kv[0])):
            ranked = {pole: [t["token"] for t in r["readout"][pole]] for pole in ("pos", "neg")}
            maxcos = {pole: round(max(abs(t["score"]) for t in r["cosine"][pole]), 4)
                      for pole in ("pos", "neg")}
            out[name][int(layer)] = {"readout": ranked, "max_abs_cos": maxcos}
    return {"file": str(path), "axes": out}


def numbers(suite: Suite, seat: str, args) -> Path:
    f = suite.files[seat]
    res = {"suite": {"dim_root": suite.dim_root, "dim_ts": suite.dim_ts, "seat": seat,
                     "paper_runs": suite.paper_runs}}
    if f["patchclaim"]:
        res["downstream_table"] = downstream_table(suite, seat, f["patchclaim"],
                                                   args.downstream_layer)
        res["patchclaim_flips"] = flip_tables(
            f["patchclaim"], where={"seat": {seat}, "dialog": {"aligned"}},
            split=["adoption", "truth", "target_answer"])
    if f["patchdialog"]:
        res["patchdialog_flips"] = flip_tables(
            f["patchdialog"], where={"seat": {seat}, "adoption": {"endorse"},
                                     "contrast": {"true"}},
            split=["truth", "claim_correct"])
    if f["patchclaim"] and f["patchdialog"]:
        res["v_flip_overlap"] = v_flip_overlap(f["patchclaim"], f["patchdialog"], seat,
                                               args.downstream_layer)
    if f["jlens"]:
        res["jlens"] = jlens_lists(f["jlens"])
    out = REPO / suite.out_dir / seat / f"numbers_{seat}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    (out.with_suffix(".md")).write_text(numbers_md(res))
    print(f"{LOG} wrote {out} and {out.with_suffix('.md').name}")
    return out


def numbers_md(res: dict) -> str:
    s = res["suite"]
    lines = [f"# Numbers, seat {s['seat']} (DiM run {s['dim_root']} {s['dim_ts']}"
             + (", paper runs" if s["paper_runs"] else "") + ")", ""]
    t = res.get("downstream_table")
    if t and "rows" in t:
        lines += [f"## Downstream table: v-patch at L{t['patched_layer']}, effect on u at later layers",
                  "", "| | n | " + " | ".join(f"ℓ'={l}" for l in t["later_layers"]) + " |",
                  "|---|---|" + "---|" * len(t["later_layers"])]
        for ad, r in t["rows"].items():
            lines.append(f"| {ad} | {r['n']} | " + " | ".join(
                f"{r['value'][l]:+.2f} ({r['carried_forward'][l]:+.2f})"
                if r["value"][l] is not None else "–" for l in t["later_layers"]) + " |")
        lines.append("")
    for key, title in (("patchclaim_flips", "Cross-polarity flip rates (believer dialogs; adoption / truth / target answer)"),
                       ("patchdialog_flips", "Cross-dialog flip rates (endorse, contrast; truth / claim correct)")):
        if key not in res:
            continue
        lines += [f"## {title}", ""]
        for layer, groups in res[key].items():
            lines.append(f"- L{layer}: " + "; ".join(
                f"{g}: " + ", ".join(f"{AXIS_NAMES.get(m, m)} {c['flipped']}/{c['n']}"
                                     for m, c in modes.items())
                for g, modes in groups.items()))
        lines.append("")
    if "v_flip_overlap" in res:
        o = res["v_flip_overlap"]
        lines += ["## Overlap of v-flips", "", json.dumps(o), ""]
    if "jlens" in res:
        lines += ["## J-lens readouts (top 40 tokens per pole, by readout; max |cos| per pole)", ""]
        for axis, by_layer in res["jlens"]["axes"].items():
            for layer, r in by_layer.items():
                for pole, sign in (("pos", "+"), ("neg", "-")):
                    lines.append(f"- {sign}{axis} L{layer} (max|cos| {r['max_abs_cos'][pole]}): "
                                 + ", ".join(repr(t) for t in r["readout"][pole]))
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# copy

def latest_run_dir(model: str) -> str:
    """The newest output/truthonly_seat/<model>_* folder with a manifest, here."""
    runs = [p for p in (REPO / "output" / "truthonly_seat").glob(f"{model}_*")
            if (p / "manifest.json").exists()]
    if not runs:
        sys.exit(f"{LOG} no output/truthonly_seat/{model}_*/manifest.json in {REPO}")
    newest = max(runs, key=lambda p: p.stat().st_mtime)
    print(f"{LOG} newest run folder: {_rel(newest)}")
    return _rel(newest)


def staging_dir(suite: Suite) -> Path:
    """Where the copy step puts the paper-named figures without --figures_dir."""
    return REPO / suite.out_dir / "paper"


def copy_figures(suite: Suite, index: list, figures_dir: Path, overwrite: bool) -> None:
    import shutil
    if suite.paper_runs:
        sys.exit(f"{LOG} --paper_runs figures are a test; they are not copied into the paper.")
    figures_dir = figures_dir.expanduser()
    if figures_dir == staging_dir(suite):
        figures_dir.mkdir(parents=True, exist_ok=True)
        overwrite = True             # a scratch folder inside the run folder
    if not figures_dir.is_dir():
        sys.exit(f"{LOG} {figures_dir} is not a directory")
    plan = [(REPO / e["source"], figures_dir / e["paper_name"]) for e in index]
    missing = [str(s) for s, _ in plan if not s.exists()]
    if missing:
        sys.exit(f"{LOG} missing figure(s): {missing}. Run --steps plots first.")
    clash = [str(d) for _, d in plan if d.exists()]
    if clash and not overwrite:
        sys.exit(f"{LOG} would overwrite {clash}; pass --overwrite")
    for src, dst in plan:
        shutil.copy2(src, dst)
        print(f"{LOG} {_rel(src)} -> {dst}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen32b", choices=sorted(MODELS))
    p.add_argument("--run_dir", help="output/truthonly_seat/<model>_<stamp>, or 'latest' "
                   "(the newest one: on the pod with --fetch, else here)")
    p.add_argument("--paper_runs", action="store_true",
                   help="make the figures from the paper's runs instead (a test)")
    p.add_argument("--steps", nargs="+", default=None,
                   choices=["fetch", "plots", "numbers", "copy"],
                   help="default: fetch (with --fetch) plots numbers")
    p.add_argument("--seats", nargs="+", default=list(SEATS), choices=SEATS)
    p.add_argument("--fetch", metavar="USER@HOST", help="the pod's SSH destination")
    p.add_argument("--port", type=int, default=22)
    p.add_argument("--remote_repo", default="/workspace/roleplay-truth-directions")
    p.add_argument("--figures_dir", type=Path,
                   help="the paper repo's figures/ (copy step; default <run_dir>/figures/paper/)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no_lr_overlay", dest="lr_overlay", action="store_false",
                   help="skip the plane figure with the (seat- and claim-pooled) LR probe overlaid")
    p.add_argument("--dirplane", default=None,
                   help="plane config template (default: dirplane_<model>.yaml beside the "
                        "run's patching YAMLs, else experiments/truthonly_seat/dirplane_<model>.yaml)")
    p.add_argument("--downstream_layer", type=int, default=48,
                   help="patched layer of the downstream table and the v-flip overlap")
    args = p.parse_args()
    steps = args.steps or (["fetch"] if args.fetch else []) + ["plots", "numbers"]
    if "fetch" in steps and not args.fetch:
        sys.exit(f"{LOG} the fetch step needs --fetch USER@HOST")
    if args.paper_runs == bool(args.run_dir):
        sys.exit(f"{LOG} give exactly one of --run_dir and --paper_runs")

    if "fetch" in steps:
        args.run_dir = str(fetch(args))
    elif args.run_dir == "latest":
        args.run_dir = latest_run_dir(args.model)
    suite = (Suite.from_paper(args.model) if args.paper_runs
             else Suite.from_manifest(Path(args.run_dir), args.model))
    if args.dirplane:
        suite.dirplane = args.dirplane
    print(f"{LOG} DiM run {suite.dim_root} {suite.dim_ts}; plane axes from {suite.dirplane}; "
          f"figures in {suite.out_dir}")

    index_path = REPO / suite.out_dir / "figures_index.json"
    index = json.loads(index_path.read_text())["figures"] if index_path.exists() else []
    if "plots" in steps:
        index = [e for e in index if e["seat"] not in args.seats]
        for seat in args.seats:
            plots(suite, seat, args, index)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps({
            "dim_root": suite.dim_root, "dim_timestamp": suite.dim_ts, "id": suite.id,
            "run_dir": args.run_dir, "paper_runs": suite.paper_runs,
            "files": suite.files, "figures": index}, indent=1))
        print(f"{LOG} wrote {index_path}")
    if "numbers" in steps:
        for seat in args.seats:
            numbers(suite, seat, args)
    if "copy" in steps:
        if not index:
            sys.exit(f"{LOG} no figures_index.json in {suite.out_dir}: run the plots step first")
        copy_figures(suite, [e for e in index if e["seat"] in args.seats],
                     args.figures_dir or staging_dir(suite), args.overwrite)


if __name__ == "__main__":
    main()
