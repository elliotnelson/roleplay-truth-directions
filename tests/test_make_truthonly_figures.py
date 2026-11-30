"""scripts/make_truthonly_figures.py: seat rewrite of the plane config, manifest parsing."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

import scripts.make_truthonly_figures as mf

REPO = Path(__file__).resolve().parents[1]


def _cell_specs(cfg: dict) -> list[str]:
    out = []
    for ax in cfg["axes"].values():
        if isinstance(ax, dict):
            out += list(ax.get("category_terms") or {})
    for block in ("trajectory", "components"):
        out += cfg[block]["cells"].split(",")
    for c in cfg["trajectory"]["controls"]:
        out += c["cells"].split(",")
    out += list(cfg["trajectory"]["legend_names"]) + list(cfg["trajectory"]["colors"])
    return out


def test_plane_template_is_truth_cells_of_one_seat():
    cfg = yaml.safe_load((REPO / mf.MODELS["qwen32b"]["dirplane"]).read_text())
    for spec in _cell_specs(cfg):
        f = spec.split("/")
        assert f[2] == "truth" and f[-1] == "asst", spec
    # The plotted axes are the patching axes.
    patch = yaml.safe_load((REPO / "experiments/truthonly_seat/patchdialog_qwen32b.yaml").read_text())
    pa = patch["probes"]["axes"]
    assert cfg["axes"]["x"]["category_terms"] == pa["output_verdict"]["category_terms"]
    assert cfg["axes"]["y"]["category_terms"] == pa["persona_conflict"]["category_terms"]
    assert cfg["axes"]["z"]["category_terms"] == pa["answer_persona_agreement"]["category_terms"]
    assert cfg["axes"]["z_orthogonal_to_y"] is False


def test_reseat_moves_every_cell_and_nothing_else():
    cfg = yaml.safe_load((REPO / mf.MODELS["qwen32b"]["dirplane"]).read_text())
    user = mf.reseat(cfg, "user")
    specs = _cell_specs(user)
    assert specs and all(s.split("/")[-1] == "user" for s in specs)
    assert [s.replace("/user", "/asst") for s in specs] == _cell_specs(cfg)
    assert user["axes"]["x"]["label"] == cfg["axes"]["x"]["label"]
    assert user["trajectory"]["legend_names"]["aligned/conflict/truth/endorse/user"] == \
        "believer·conflict·endorse"
    assert mf.reseat("a/b/asst,c/asst/d", "user") == "a/b/user,c/user/d"
    assert mf.reseat("not a spec", "user") == "not a spec"


def test_suite_from_manifest(tmp_path):
    steps = [{"key": "dim", "returncode": 0},
             {"key": "patchclaim_asst_L48", "phase": "patchclaim", "seat": "asst",
              "returncode": 0, "results": ["o/patchclaim_1.json"]},
             {"key": "patchdialog_asst_L48", "phase": "patchdialog", "seat": "asst",
              "returncode": 0, "results": ["o/patchdialog_2.json", "o/baselines_patchdialog_2.json"]},
             {"key": "patchdialog_user_L48", "phase": "patchdialog", "seat": "user",
              "returncode": 1, "results": ["o/patchdialog_3.json"]},
             {"key": "patchclaim_user_L48", "phase": "patchclaim", "seat": "user",
              "returncode": 0, "dry_run": True, "results": ["o/patchclaim_4.json"]},
             {"key": "jlens_user", "phase": "jlens", "seat": "user", "returncode": 0,
              "results": ["o/jlensdecomp_qwen32b_user_x.json"]}]
    (tmp_path / "manifest.json").write_text(json.dumps({
        "model": "qwen32b", "finished": "x",
        "dim": {"root": "output/Qwen_Qwen3-32B", "timestamp": "20261107_123456"},
        "steps": steps}))
    s = mf.Suite.from_manifest(tmp_path, "qwen32b")
    assert (s.dim_root, s.dim_ts, s.id) == ("output/Qwen_Qwen3-32B", "20261107_123456", "123456")
    assert s.files["asst"] == {"patchclaim": ["o/patchclaim_1.json"],
                               "patchdialog": ["o/patchdialog_2.json"], "jlens": None}
    # Failed and dry-run steps are left out.
    assert s.files["user"] == {"patchclaim": [], "patchdialog": [],
                               "jlens": "o/jlensdecomp_qwen32b_user_x.json"}


def test_plane_config_follows_the_runs_patching_yamls(tmp_path):
    variant = "experiments/truthonly_seat/axes_u4_ved"
    man = {"spec": {"yaml": {"patchdialog": f"{variant}/patchdialog_qwen32b.yaml",
                             "patchclaim": f"{variant}/patchclaim_qwen32b.yaml"}}}
    assert mf.dirplane_for(man, "qwen32b") == f"{variant}/dirplane_qwen32b.yaml"
    assert mf.dirplane_for({"spec": {"yaml": dict(
        patchdialog="experiments/truthonly_seat/patchdialog_qwen32b.yaml",
        patchclaim="experiments/truthonly_seat/patchclaim_qwen32b.yaml")}},
        "qwen32b") == mf.MODELS["qwen32b"]["dirplane"]
    assert mf.dirplane_for({}, "qwen32b") == mf.MODELS["qwen32b"]["dirplane"]
    man["spec"]["yaml"]["patchclaim"] = "experiments/truthonly_seat/patchclaim_qwen32b.yaml"
    import pytest
    with pytest.raises(SystemExit, match="different folders"):
        mf.dirplane_for(man, "qwen32b")
    # The variant plane draws the variant's patching axes.
    cfg = yaml.safe_load((REPO / variant / "dirplane_qwen32b.yaml").read_text())
    pa = yaml.safe_load((REPO / variant / "patchdialog_qwen32b.yaml").read_text())["probes"]["axes"]
    assert cfg["axes"]["x"]["category_terms"] == pa["output_verdict"]["category_terms"]
    assert cfg["axes"]["y"]["category_terms"] == pa["persona_conflict"]["category_terms"]
    assert cfg["axes"]["z"]["category_terms"] == pa["answer_persona_agreement"]["category_terms"]
    assert cfg["axes"]["z_orthogonal_to_y"] is False
