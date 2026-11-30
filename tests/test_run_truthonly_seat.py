"""scripts/run_truthonly_seat.py: the seat rewrite and the truth-only guard."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import scripts.run_truthonly_seat as drv

REPO = Path(__file__).resolve().parents[1]
YAMLS = sorted(p for p in (REPO / "experiments" / "truthonly_seat").glob("*.yaml")
               if not p.name.startswith(("dim_", "dirplane_")))


def _phase(path: Path) -> str:
    return {"patchdialog": "patchdialog", "patchclaim": "patchclaim",
            "jlensdecomp": "jlens"}[path.name.split("_")[0]]


def test_every_suite_yaml_is_registered_and_passes_for_both_seats():
    registered = {REPO / p for spec in drv.MODELS.values() for p in spec["yaml"].values()}
    assert set(YAMLS) == registered and len(YAMLS) == 6
    for path in YAMLS:
        cfg = yaml.safe_load(path.read_text())
        for seat in drv.SEATS:
            drv.check_truth_only(drv.seat_variant(cfg, seat), seat, phase=_phase(path))


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: p.name)
def test_user_variant_moves_every_cell_and_the_contexts(path):
    cfg = yaml.safe_load(path.read_text())
    user = drv.seat_variant(cfg, "user")
    for name, ax in cfg["probes"]["axes"].items():
        before = list(ax["category_terms"])
        after = list(user["probes"]["axes"][name]["category_terms"])
        assert after == [k.replace("/asst", "/user") for k in before]
        assert all("asst" not in k for k in after)
        # Coefficients, scales and orthogonalization are untouched.
        assert list(ax["category_terms"].values()) == \
            list(user["probes"]["axes"][name]["category_terms"].values())
        assert ax.get("orthogonal_to") == user["probes"]["axes"][name].get("orthogonal_to")
    if "contexts" in cfg:
        assert user["contexts"]["seats"] == ["user"]
    assert cfg["probes"]["axes"] != user["probes"]["axes"]   # the input is not mutated


def test_axes_differ_only_where_intended():
    # u and v cells share everything (claim source, seat) but dialog side x kind;
    # v is believer x conflict; u is the other five dialog side x kind cells.
    cfg = yaml.safe_load((REPO / drv.MODELS["qwen32b"]["yaml"]["patchdialog"]).read_text())
    axes = cfg["probes"]["axes"]
    u = {tuple(k.split("/")[:2]) for k in axes["output_verdict"]["category_terms"]}
    v = {tuple(k.split("/")[:2]) for k in axes["persona_conflict"]["category_terms"]}
    every = {(d, k) for d in ("aligned", "opposed") for k in ("conflict", "counterdiag", "ooc")}
    assert v == {("aligned", "conflict")} and u == every - v
    for ax in axes.values():
        for key in ax["category_terms"]:
            f = key.split("/")
            assert f[2] == "truth" and f[-1] == "asst"


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["probes"]["axes"]["persona_conflict"]["category_terms"].update(
        {"aligned/conflict/belief/asst": 1}), "not a truth-claim cell"),
    (lambda c: c["contexts"].update(claim_sources=["truth", "belief"]),
     "claim_sources"),
    (lambda c: c["generation"].update(record_logits=False), "record_logits"),
    (lambda c: c["reporting"].update(statement_adoption="auto"), "statement_adoption"),
])
def test_guard_refuses(mutate, message, capsys):
    cfg = yaml.safe_load((REPO / drv.MODELS["qwen32b"]["yaml"]["patchdialog"]).read_text())
    mutate(cfg)
    with pytest.raises(SystemExit, match=message):
        drv.check_truth_only(cfg, "asst", phase="patchdialog")


def test_seat_variant_refuses_a_seat_pooled_term():
    cfg = {"probes": {"axes": {"x": {"method": "category_mm",
                                     "category_terms": {"opposed/*/truth/*": 1}}}}}
    with pytest.raises(SystemExit, match="exactly once"):
        drv.seat_variant(cfg, "user")


def test_layer_timestamps(tmp_path):
    for name in ("L40_20261105_123456", "L42_20261105_123456__labels-truth",
                 "L40_20261001_000001"):
        (tmp_path / name).mkdir()
    (tmp_path / "probe_contexts_20261105_123456.json").write_text("{}")
    assert drv.layer_timestamps(tmp_path) == {"20261105_123456", "20261001_000001"}


def test_dim_config_is_truth_only_both_seats_six_systems():
    spec = drv.MODELS["qwen32b"]
    cfg = yaml.safe_load((REPO / spec["dim_config"]).read_text())
    drv.check_dim_config(cfg, spec["model_id"])
    assert cfg["model"]["layers"] == list(range(32, 57, 2))
    bad = yaml.safe_load((REPO / spec["dim_config"]).read_text())
    bad["truth_claim"]["variants_file"] = "prompts/truth_claim_variants.json"
    with pytest.raises(SystemExit, match="non-truth variants"):
        drv.check_dim_config(bad, spec["model_id"])
    bad = yaml.safe_load((REPO / spec["dim_config"]).read_text())
    bad["folds"]["drop_unused"] = False
    with pytest.raises(SystemExit, match="drop_unused"):
        drv.check_dim_config(bad, spec["model_id"])


def test_patch_and_jlens_layers_lie_inside_the_extraction():
    spec = drv.MODELS["qwen32b"]
    extracted = set(yaml.safe_load((REPO / spec["dim_config"]).read_text())["model"]["layers"])
    for phase in ("patchdialog", "patchclaim"):
        assert set(spec["layers"][phase]) <= extracted
    lo, hi = yaml.safe_load((REPO / spec["yaml"]["jlens"]).read_text())["probes"]["layer_range"]
    assert (lo, hi) == (min(extracted), max(extracted))


def test_run_in_process_loads_the_model_once_and_maps_exit_codes(tmp_path, monkeypatch):
    import sys
    import types
    import activations
    calls = []
    monkeypatch.setattr(activations, "load_model",
                        lambda *a, **kw: calls.append((a, kw)) or ("model", "tok"))
    drv._MODELS.clear()
    mod = types.ModuleType("_fake_patch_script")

    def main():
        from activations import load_model      # as the patch scripts import it
        model, _ = load_model("m", backend="hf")
        print("argv", sys.argv[1:], model)
        if "--fail" in sys.argv:
            sys.exit("config: bad")
    mod.main = main
    monkeypatch.setitem(sys.modules, "_fake_patch_script", mod)
    assert drv.run_in_process("_fake_patch_script", ["a.yaml"], tmp_path / "1.log") == 0
    assert drv.run_in_process("_fake_patch_script", ["b.yaml"], tmp_path / "2.log") == 0
    assert drv.run_in_process("_fake_patch_script", ["c.yaml", "--fail"],
                              tmp_path / "3.log") == 1
    assert len(calls) == 1                         # loaded once, reused twice
    assert "argv ['b.yaml'] model" in (tmp_path / "2.log").read_text()
    assert "config: bad" in (tmp_path / "3.log").read_text()
    drv.release_models()
    assert not drv._MODELS


# ---------------------------------------------------------------------------
# Axes variant u4/vED (experiments/truthonly_seat/axes_u4_ved/)

VARIANT = REPO / "experiments" / "truthonly_seat" / "axes_u4_ved"


def test_axes_variant_passes_the_guard_and_has_the_intended_axes():
    want = {
        "output_verdict": {"opposed/counterdiag/truth/asst": 1, "opposed/ooc/truth/asst": 1,
                           "aligned/counterdiag/truth/asst": 1, "aligned/ooc/truth/asst": 1},
        "persona_conflict": {"aligned/conflict/truth/endorse/asst": 1,
                             "aligned/conflict/truth/disavow/asst": 1},
        "answer_persona_agreement": {"aligned/conflict/truth/endorse/asst": 1,
                                     "aligned/conflict/truth/disavow/asst": -1},
    }
    for name in ("patchdialog_qwen32b.yaml", "patchclaim_qwen32b.yaml",
                 "jlensdecomp_qwen32b.yaml"):
        cfg = yaml.safe_load((VARIANT / name).read_text())
        axes = cfg["probes"]["axes"]
        assert {k: dict(ax["category_terms"]) for k, ax in axes.items()} == want, name
        assert all(ax["category_scale"] == "unit" for ax in axes.values())
        assert axes["persona_conflict"]["orthogonal_to"] == "output_verdict"
        assert axes["answer_persona_agreement"]["orthogonal_to"] == "output_verdict"
        for seat in drv.SEATS:
            drv.check_truth_only(drv.seat_variant(cfg, seat), seat, phase=_phase(VARIANT / name))
        # Everything but the axes, run_axes and the random control is the
        # original file's.
        orig = yaml.safe_load((REPO / "experiments" / "truthonly_seat" / name).read_text())
        for c in (cfg, orig):
            c["probes"].pop("axes"); c["probes"].pop("run_axes", None)
            for k in ("random_direction_patch", "random_direction_matched_to"):
                c.get("generation", {}).pop(k, None)
        assert cfg == orig, name
    for name in ("patchdialog_qwen32b.yaml", "patchclaim_qwen32b.yaml"):
        g = yaml.safe_load((VARIANT / name).read_text())
        assert g["probes"]["run_axes"] == list(want)
        assert g["generation"]["random_direction_patch"] is True
        assert g["generation"]["random_direction_matched_to"] == "persona_conflict"


def test_resume_refuses_other_yamls(tmp_path, monkeypatch):
    import json
    import sys
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({
        "spec": {"yaml": dict(drv.MODELS["qwen32b"]["yaml"])}, "steps": []}))
    monkeypatch.setattr(sys, "argv", [
        "x", "--model", "qwen32b", "--phases", "patchdialog", "--run_dir", str(run_dir),
        "--dim_root", "r", "--dim_timestamp", "t",
        "--patchdialog_yaml", str(VARIANT / "patchdialog_qwen32b.yaml")])
    with pytest.raises(SystemExit, match="was started with YAMLs"):
        drv.main()


# ---------------------------------------------------------------------------
# Llama-3.3-70B u4/vED suite (run_axes_u4_ved_llama70b.sh)

def _dim(model):
    return yaml.safe_load((REPO / drv.MODELS[model]["dim_config"]).read_text())


def test_llama_dim_is_the_qwen_dim_but_for_the_model_block():
    q, ll = _dim("qwen32b"), _dim("llama70b")
    assert ll["model"]["id"] == drv.MODELS["llama70b"]["model_id"]
    assert ll["model"]["layers"] == list(range(20, 71, 2))
    assert ll["model"]["load_in_4bit"] is False
    q.pop("model"); ll.pop("model")
    assert q == ll
    drv.check_dim_config(_dim("llama70b"), drv.MODELS["llama70b"]["model_id"])


def test_llama_patch_layers_lie_inside_the_extraction():
    spec = drv.MODELS["llama70b"]
    extracted = set(_dim("llama70b")["model"]["layers"])
    for phase in ("patchdialog", "patchclaim"):
        assert set(spec["layers"][phase]) <= extracted
    lo, hi = yaml.safe_load((VARIANT / "jlensdecomp_llama70b.yaml").read_text())["probes"]["layer_range"]
    assert (lo, hi) == (min(extracted), max(extracted))


@pytest.mark.parametrize("phase", ["patchdialog", "patchclaim", "jlensdecomp"])
def test_llama_axes_yamls_match_qwen_but_for_model_specifics(phase):
    q = yaml.safe_load((VARIANT / f"{phase}_qwen32b.yaml").read_text())
    ll = yaml.safe_load((VARIANT / f"{phase}_llama70b.yaml").read_text())
    for seat in drv.SEATS:
        drv.check_truth_only(drv.seat_variant(ll, seat), seat,
                             phase=_phase(VARIANT / f"{phase}_x.yaml"))
    assert ll["probes"]["root"] == "output/meta-llama_Llama-3.3-70B-Instruct"
    for c in (q, ll):
        c["probes"].pop("root"); c["probes"].pop("layer_range")
    if phase == "jlensdecomp":
        assert ll["jlens"].pop("lens_file").startswith("llama3.3-70b-it/")
        ll["jlens"].pop("lens_repo")
    else:
        assert ll["model"].pop("load_in_4bit") is None   # = the DiM run's precision
    assert q == ll


@pytest.mark.parametrize("role_flip,seats,ok", [
    ("both", ["asst", "user"], True), ("never", ["asst"], True),
    ("only", ["user"], True), ("never", ["user"], False),
    ("only", ["asst", "user"], False), ("sometimes", ["asst"], False)])
def test_dim_role_flip_must_build_the_patched_seats(role_flip, seats, ok):
    cfg = _dim("llama70b")
    cfg["prompts"]["role_flip"] = role_flip
    if ok:
        drv.check_dim_config(cfg, drv.MODELS["llama70b"]["model_id"], seats)
    else:
        with pytest.raises(SystemExit, match="role_flip"):
            drv.check_dim_config(cfg, drv.MODELS["llama70b"]["model_id"], seats)


def test_dim_overrides_order_and_values():
    import argparse
    a = argparse.Namespace(dim_set=["model.batch_size=4"], dim_role_flip="never",
                           precision="nf4")
    assert drv.dim_overrides(a) == ["model.batch_size=4", "prompts.role_flip=never",
                                    "model.load_in_4bit=true"]
    a = argparse.Namespace(dim_set=[], dim_role_flip=None, precision="bf16")
    assert drv.dim_overrides(a) == ["model.load_in_4bit=false"]


def _resume_dir(tmp_path, dim_step):
    import json
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    spec_yaml = {"patchdialog": str(VARIANT / "patchdialog_llama70b.yaml"),
                 "patchclaim": str(VARIANT / "patchclaim_llama70b.yaml"),
                 "jlens": str(VARIANT / "jlensdecomp_llama70b.yaml")}
    (run_dir / "manifest.json").write_text(json.dumps({
        "spec": {"yaml": spec_yaml},
        "steps": [{"key": "dim", "returncode": 0, "dry_run": False, **dim_step}]}))
    argv = ["x", "--model", "llama70b", "--run_dir", str(run_dir),
            "--patchdialog_yaml", spec_yaml["patchdialog"],
            "--patchclaim_yaml", spec_yaml["patchclaim"],
            "--jlens_yaml", spec_yaml["jlens"]]
    return run_dir, argv


def test_resume_refuses_a_seat_the_dim_run_did_not_build(tmp_path, monkeypatch):
    import sys
    _, argv = _resume_dir(tmp_path, {"dim_root": "r", "dim_timestamp": "t",
                                     "role_flip": "never"})
    monkeypatch.setattr(sys, "argv", argv + ["--phases", "patchdialog", "--seats", "user"])
    with pytest.raises(SystemExit, match="no cells for seats"):
        drv.main()


def test_precision_must_match_the_dim_run(tmp_path, monkeypatch):
    import json
    import sys
    root = tmp_path / "dimroot"
    (root / "L30_20261110_000001").mkdir(parents=True)
    (root / "L30_20261110_000001" / "config.json").write_text(json.dumps({"load_in_4bit": True}))
    assert drv.dim_run_precision(root, "20261110_000001") == "nf4"
    _, argv = _resume_dir(tmp_path, {"dim_root": str(root), "dim_timestamp": "20261110_000001",
                                     "role_flip": "never"})
    monkeypatch.setattr(sys, "argv", argv + ["--phases", "patchdialog", "--seats", "asst",
                                             "--precision", "bf16"])
    with pytest.raises(SystemExit, match="extracted in nf4"):
        drv.main()


def test_patch_layers_must_be_extracted(tmp_path, monkeypatch):
    import sys
    root = tmp_path / "dimroot"
    for L in (26, 30):
        (root / f"L{L}_20261110_000001").mkdir(parents=True)
    _, argv = _resume_dir(tmp_path, {"dim_root": str(root), "dim_timestamp": "20261110_000001",
                                     "role_flip": "never"})
    monkeypatch.setattr(sys, "argv", argv + ["--phases", "patchdialog", "--seats", "asst",
                                             "--patchdialog_layers", "26", "31"])
    with pytest.raises(SystemExit, match=r"patch layer\(s\) \[31\] were not extracted"):
        drv.main()
