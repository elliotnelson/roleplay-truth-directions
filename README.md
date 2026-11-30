# Geometry and Causal Effects of Truth Directions During Roleplay

Code and data to reproduce every experiment, figure and table in the paper.

This repository holds only what the paper's runs used. Some modules still carry
options for experiments that are not in the paper; the configs listed below are
the only ones you need.

## Quick start

```bash
pip install -r requirements.txt            # plus a CUDA build of torch (see requirements.txt)
bash reproduce/00_data.sh                  # CPU, 1 min: check the datasets, rebuild the deterministic ones
bash reproduce/10_qwen.sh                  # GPU: Qwen3-32B DiM directions, patching, J-lens
bash reproduce/20_llama.sh                 # GPU: Llama-3.3-70B-Instruct, the same suite
bash reproduce/30_lr_probes.sh             # GPU: logistic-regression probes and belief-attribution evals
bash reproduce/40_figures_tables.sh        # CPU, minutes: every figure and table, into results/
```

Each GPU step records the IDs of the runs it creates in `reproduce/runs.env`,
and step 4 reads them. Steps 1–3 are independent of each other, except that the
LR overlay in Fig. DiM-2Dplane (made in step 4) needs both steps 1 and 3.
Long steps can be resumed: see the header of each script (`STEPS="b c" ...`).

On a RunPod pod, `bash scripts/setup_runpod.sh` sets up the environment (venv
and Hugging Face cache on `/workspace`). Llama-3.3-70B-Instruct is a gated model:
accept its license on Hugging Face and `huggingface-cli login` first.

### Hardware and time

| Step | What | GPU | Time (approx.) |
|---|---|---|---|
| `00_data.sh` | dataset checks | none | 1 min |
| `10_qwen.sh` | Qwen3-32B, bf16 | 1 × 80 GB | 4–7 h |
| `20_llama.sh` | Llama-3.3-70B-Instruct, bf16 | 1 × 141 GB (H200/B200) | ~5 h (extraction + claim patching took 2.2 h) |
| `30_lr_probes.sh` | LR probes (Llama in 4-bit NF4) | 1 × 80 GB | not recorded |
| `40_figures_tables.sh` | figures and tables | none | 5 min |

The J-lens readouts run on CPU (they need the final norm and unembedding only).

## Where each result comes from

All outputs of step 4 land in `results/figures/` and `results/tables/`.

| Paper | Made by (step 4) | From runs of |
|---|---|---|
| Fig. DiM_test_acc (both panels) | `plot_within_category_mm_accuracy.py` | steps 1a, 2a |
| Fig. DiM-2Dplane, Fig. DiM_magnitudes | `plot_direction_plane.py` | 1a (+ 3a for the LR overlay) |
| Fig. patch_claims_DiM | `plot_patchdialog_layers.py` | 1b |
| Table vpatch-downstream-u (+ log-odds column) | `scripts/paper/downstream_table_u4ved.py`, `vpatch_sign_checks/downstream_logodds.py` | 1b (layer 48) |
| Fig. patch_dialogs_by_claim | `plot_patchdialog_layers.py` | 1c |
| J-lens tables | `scripts/paper/print_jlens.py` (token lists; the tables were written from them by hand, translating Chinese tokens) | 1d, 2c |
| Fig. test-acc | `plot_lr_test_accuracy_paper.py` | 3a |
| Belief-attribution tables (main, out-of-character, seats, disclosure) and their in-text numbers | `make_belief_attribution_tables.py --layer 50` | 3c, 3d |
| App. Table adoption | `statement_adoption_breakdown.py` | 1a, 2a |
| App. Fig. heatmap_cossim_crosslayer | `plot_direction_plane.py` + `scripts/paper/stack_heatmaps.py` | 1a, 2a |
| App. Figs. DiM-2Dplane-llama, DiM-magnitudes-llama | `plot_direction_plane.py` | 2a |
| App. Fig. patch_claims_llama; Tables vpatch-flips-by-answer, vpatch-sign, vpatch-downstream-u-llama | `plot_patchdialog_layers.py`, `vpatch_sign_checks/{by_answer,paired_sign,downstream_u_llama}.py` | 1b, 2a |
| App. Fig. patch_dialogs_DiM (Llama) | `plot_patchdialog_layers.py` | 2b |
| App. Fig. test-acc-llama | `plot_lr_test_accuracy_paper.py` | 3b |
| App. lr-dim-cos | `plot_lr_axis_cosines.py --axes u4ved` | 1a, 3a |

`reproduce/40_figures_tables.sh` has the exact command for each.

**Check of this pipeline.** Running step 4 on the paper's own run outputs
(`RUNS_ENV=reproduce/runs.paper.env`) reproduces the four belief-attribution
tables and the macros file byte for byte. It also reproduces the numbers of
Tables adoption and vpatch-downstream-u, and 10 of the 14 figures pixel for pixel. The other four
differ only in font rendering: they were first drawn on a different machine.
Rerunning the GPU steps gives new activations. bf16 reductions depend on
hardware, batch size and library versions, so expect small numerical
differences there. The paper's runs used torch 2.4.1+cu124, transformers 4.57.6
and numpy 1.26.3.

## Names in the code vs. the paper

| Code | Paper |
|---|---|
| `output_verdict` | $\hat u$, planned-output axis |
| `persona_conflict` | $\hat v$, conflict axis |
| `answer_persona_agreement` | $\hat w$, endorse–disavow axis |
| u4/vED (`experiments/truthonly_seat/axes_u4_ved/`) | the axes of the paper's Eqs. for $\hat u, \hat v, \hat w$ |
| `aligned` / `opposed` dialog | believer / skeptic dialog |
| `conflict` / `counterdiag` / `ooc` statements | conflict / agreement / neutral statements |
| seat `asst` / `user` | the assistant plays the persona / role-reversed contexts (the paper uses `asst`) |
| `patchclaim` / `patchdialog` | cross-polarity / cross-dialog patching |
| `endorse` / `disavow` / `inconsistent` | adoption of a conflict statement by the model in character |
| `claim_trailing_period` / `final_input_token` | claim-period / final-token probe position |

## Repository layout

```
reproduce/          the five steps above, lib.sh, runs.paper.env (the paper's run IDs)
experiments/        YAML configs
  truthonly_seat/   DiM extraction (dim_*.yaml) and the u4/vED patching / J-lens / plane configs
  paper/            LR probes at the final token (Qwen, Llama)
  truthclaim_qwen32b_claimperiod.yaml, evalprobes_qwen32b_claimperiod_holders.yaml
                    claim-period probes and their belief-attribution evaluation
datasets/           every dataset the runs read (checksums in datasets/SHA256SUMS)
prompts/            prompt templates (generation and run time)
scripts/            drivers, analysis and plotting scripts; scripts/paper/ = small helpers for the figures
*.py (root)         shared library: activation extraction, prompt building, probes, patching
run_*.sh, evaluate_*.sh, patch_*.sh, jlens_decompose.sh
                    launchers called by the reproduce scripts
tests/              unit tests (pytest tests/; CPU)
```

Run everything from the repository root with `PYTHONPATH=.` (the launchers set it).

## Data

The conflict dialogs and statements
(`datasets/contexts_genuinebelief/20260616_150552_*`) were generated once with
`claude-opus-4-8` at temperature 1, and labelled for ground truth with `claude-haiku-4-5`
(`generate_contexts.sh`; each file has a `.config.json` sidecar recording the
model, arguments and a rendered example prompt). Every paper run uses these exact
files. `REGENERATE=1 bash reproduce/00_data.sh` reruns the pipeline (it needs
`ANTHROPIC_API_KEY`), but it produces new samples, not these bytes, and those
models may no longer be served.

The neutral facts come from Bao et al. (2025) (`datasets/curated/truth_bao*.json`;
`scripts/build_truth_bao.py`, filtered by `scripts/filter_bao.py` and
`scripts/build_filtered.py`). The agreement statements
(`datasets/curated/counterdiagonal_handwritten.json`) are hand-written. The
neutral and agreement dialog files are rebuilt deterministically at the start of
every run, and `00_data.sh` checks that they come out byte-identical.

## Caveats

- The Qwen DiM extraction (`dim_qwen32b.yaml`) builds both seats; every Qwen
  result in the paper uses the assistant seat (`asst`). The Llama extraction
  builds the assistant seat only.
- `experiments/paper/lr_llama70b_finaltoken.yaml` is reconstructed: the Llama LR
  run saved its settings per layer but not as a YAML. It is the Qwen config with
  the model block swapped, and it matches every recorded setting.
- The three claim-period probe runs (truth+belief, truth-only, belief-only) are
  `truthclaim_qwen32b_claimperiod.yaml` with `truth_claim.claim_sources` set as
  the config's header describes. Their saved configs were not kept, so this
  correspondence is inferred, not checked.
- `--set` overrides work on every config: `./run_experiment.sh <config> --dry-run`
  prints the full command without running it.
