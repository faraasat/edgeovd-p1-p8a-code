# Code for two edge open-vocabulary detection papers

Private until the papers are accepted.

- **P1, "EdgeOVD-Bench: Calibration Draws, Prompt Vocabulary and Delegate Coverage in Edge Open-Vocabulary Detection, with a Reporting Checklist"**: INT8 calibration-draw study for open-vocabulary detectors (simulated INT8, TFLite regeneration, phone runs).
- **P8-null A, "Training-Free Levers for Open-Vocabulary Detection: Fifteen Decided Tests of Twenty-One, and a Replication on a Second Detector"**: pre-registered tests of training-free levers on YOLO-World and OWLv2 (LVIS).

Manuscripts are not in this repository. Author: Farasat Ali, independent researcher.

## Layout

| Path | Content |
|---|---|
| `papers/P1-bench-tmlr/` | `gen_text*.py` rebuild every number-bearing sentence and table row of P1 from stored summaries; `trace_check.py` checks them against the manuscript; `mutation_test.py` plants errors and requires the check to fail |
| `papers/P8-null-A-edge-levers/` | `assemble.py` (manuscript tokens read from `results/p8a/summary.json`), `tokens.json` (161 printed values), `verify_tokens.py` (standalone re-check), `trace_check.py` and `mutation_test.py` (full trace), `number-trace.md` (last output of the full trace) |
| `experiments/p1_r2` | prompt and vocabulary capture, cap-lifted control (detection cap 1000 vs 10000) |
| `experiments/p1_gen` | OWLv2 generality study on LVIS and Open Images |
| `experiments/p1_r3` | simulated INT8 study (`quantsim.py`, `run_study.py`, `analyze*.py`, `mech.py`) |
| `experiments/p1_phone` | TFLite regeneration (`regen/`), Samsung and Firebase phone runs, AP from raw phone outputs |
| `experiments/p8a` | P8-null A capture of top-12000 candidate pools and evaluation |
| `scripts/` | `p8_vocab_trace.py` (vocabulary-scaling rows used by the P1 trace), `p8a_add_norm_ci.py` |
| `src/llmcv/` | modules imported by the experiments (cascade, conformal, decode and background-gate levers, budget, verify) |
| `results/` | small stored summaries the traces read; `results/edgeovd/MANIFEST.tsv` lists the large outputs with sha256 |
| `configs/`, `notebooks/kaggle/ovd_int8_v6_range/` | calibration draw definitions and the range template used by the regeneration |

## What is checked, and how

All commands run from the repository root with only the standard library.

**P1**
- `python3 papers/P1-bench-tmlr/gen_text.py` (also `_r2`, `_r3`, `_phone`, `_x`) prints the sentences and rows built from the summaries: `gen_text.py` from `results/p1_gen` (OWLv2 generality), `_r2` from `results/p1_r3` (simulated INT8), `_r3` from `results/p1_r4` (stronger baselines), `_phone` from `results/p1_phone` (second phone), `_x` from `results/p1_x` (determinism, 20-draw study, mechanism).
- `trace_check.py` also rebuilds the cap-lifted control from `results/p1_r2/summary_cap{1000,10000}.json` and runs `scripts/p8_vocab_trace.py` on `results/levers/vocab_scaling_*.json` and `results/ovd_int8_v6/v7_*.json`. It reads the manuscript: put `main.tex`, `refs_p1.bib`, `refs_shared.bib` next to it, or set `TRACE_TEX=/path/to/main.tex` (bibliographies are still read from the same folder). Output ends in `CLEAN` when every number matches.
- `python3 -I papers/P1-bench-tmlr/mutation_test.py` needs the manuscript the same way; it ran 1225 mutants with 0 survivors.

**P8-null A**
- `python3 papers/P8-null-A-edge-levers/verify_tokens.py` needs no manuscript: it re-derives all 161 printed values in `tokens.json` from `results/p8a/summary.json` (0 mismatches at release).
- `assemble.py --check` and the full `trace_check.py` / `mutation_test.py` need the manuscript sources (`main_skeleton.tex`, `parts/`). The protocol documents it reads are in `docs/` (the pre-registrations and the protocols for the rows). The full trace also reads git history and result files of other analysis lines (`results/llmcv`, `results/mcp_audit`, `results/tooltail`), which are not included, so it cannot run from this repository alone. `number-trace.md` is the output of the last full run in the source repository.

## Data and weights to fetch (not included)

- LVIS v1 val annotations (`lvis_v1_val.json`; `https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip`, also `lvis_v1_train.json.zip` for the vocabulary studies) and COCO val2017/train2017 images (`images.cocodataset.org`, fetched by `prep.py`, `fetch_calib.py`, `colab_setup.sh`).
- Open Images V7 validation images and boxes for `experiments/p1_gen/prep_oi.py` (`open-images-dataset.s3.amazonaws.com`).
- Weights: ultralytics `yolov8s-worldv2.pt` / `yolov8m-worldv2.pt` (downloaded by ultralytics), `google/owlv2-base-patch16-ensemble` and `google/owlv2-base-patch16` (Hugging Face), CLIP `ViT-B/32` (via the ultralytics CLIP package).
- Google `benchmark_model` for phone runs: `experiments/p1_phone/get_benchmark_model.sh` (checks size and md5 `e032b174d1443c3acb6648bf7bdb5822`, then records a sha256).
- Large captured outputs (OWLv2 pools, simulated-PTQ draws, regenerated `.tflite` files) are not in the repository. `results/edgeovd/MANIFEST.tsv` gives their size and sha256; they are available from the author on request.

Scripts name `~/research-store/edgeovd/...` as the working directory for large outputs (override with `RESEARCH_STORE` or `STORE` where the script reads it). Cloud scripts (`modal_*.py`, Dockerfiles, `testlab/runbook.sh`) need your own accounts and bucket names (`GCLOUD_CONFIG`, `PROJ`, `BUCKET` for the runbook).

## Limitations

- Most of P1's INT8 evidence is simulated quantisation (`quantsim.py`) or x86 TFLite runs. Physical Android phone runs cover a small subset of images and models (see `results/p1_phone`); the simulation is not shown to equal phone runs for every configuration.
- The regenerated phone models are rebuilt from the stored recipe (see the manifest for AP agreement), not the original files.
- Stored summaries are pinned; a re-run on different library versions may differ. Versions recorded in the sources are in `requirements.txt`; several are not recorded.
- The P8-null A full trace and parts of the P1 trace depend on files outside this repository (see above).
- `experiments/p1_phone/run_samsung_app.sh` and the Firebase test lab files were prepared as runbooks; read them before running.

## Licence

AGPL-3.0-or-later (`LICENSE`), because several scripts import `ultralytics`. Third-party licences: `THIRD_PARTY.md`. Citation: `CITATION.cff`. Archive: https://doi.org/10.5281/zenodo.25452120
