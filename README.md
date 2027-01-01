# Code for two edge open-vocabulary detection papers

- **P1, "EdgeOVD-Bench: How Calibration Images, Prompt Lists and Delegates Change Open-Vocabulary Detection on Phones"**: INT8 calibration-draw study for open-vocabulary detectors (simulated INT8, TFLite regeneration, phone runs, inference-engine releases). A shorter article for a real-time imaging journal, "Open-Vocabulary Object Detection on a Phone Under a Time Budget: Prompt Count, Calibration Images and Processor Choice", uses the same data; its files are in `papers/P1-jrtip/`.
- **P8, "Small Test Sets Can Inflate Gains in Open-Vocabulary Detection: Training-Free Changes Retested on 13,000 LVIS Images"**: tests of prompt, decoding and verification changes on YOLO-World, repeated on 13,000 images and on OWLv2, with the main changes also on four more detectors (LVIS). Folder and script names say `P8-null-A` or `p8a`, the working name.

Manuscripts are not in this repository. Author: Farasat Ali, independent researcher.

## Layout

| Path | Content |
|---|---|
| `papers/P1-bench-tmlr/` | `gen_text*.py` rebuild every number-bearing sentence and table row of P1 from stored summaries; `trace_check.py` checks them against the manuscript; `mutation_test.py` plants errors and requires the check to fail |
| `papers/P8-null-A-edge-levers/` | `assemble.py` (manuscript tokens read from `results/p8a/summary.json`), `tokens.json` (161 printed values), `verify_tokens.py` (standalone re-check), `trace_check.py` and `mutation_test.py` (full trace), `number-trace.md` (last output of the full trace) |
| `papers/P1-jrtip/` | `timing.py` (update rate, age and prompt limit from the stored phone runs), `figures.py`, `trace_check.py` for the short article |
| `experiments/p1_r2` | prompt and vocabulary capture, cap-lifted control (detection cap 1000 vs 10000) |
| `experiments/p1_gen` | OWLv2 generality study on LVIS and Open Images |
| `experiments/p1_r3` | simulated INT8 study (`quantsim.py`, `run_study.py`, `analyze*.py`, `mech.py`) |
| `experiments/p1_phone` | TFLite regeneration (`regen/`), Samsung and Firebase phone runs, AP from raw phone outputs; `engine_app/` is the app that compares LiteRT releases on a phone |
| `notebooks/kaggle/p1_engine_check`, `p1_engine_second` | the same INT8 files under many LiteRT releases on x86 (`run.py`, with a `PART` setting; code of a separate study was cut from it, and its `versions` and `trigger` parts were rerun on 2026-12-27 with results equal to the stored ones), and the check on OWL-ViT |
| `notebooks/kaggle/owlvit_int8_pilot` | static INT8 conversion of OWL-ViT and RF-DETR (both failed) |
| `experiments/p8a` | P8 capture of top-12000 candidate pools and evaluation; `set_size_gain.py` (budget gain by number of images), `small_set_test.py` (seven changes on 1,000-image subsets), `effect_shape.py` (direction of class effects), `selection_large.py` (rare-class offsets on 13,000 images), `figures_main.py` |
| `experiments/p8a/verifier.py`, `experiments/p8a/cloud/` | CLIP and SigLIP check of the most confident boxes on both detectors; the one-GPU job that ran it |
| `experiments/p8a/class_balanced.py` | the same number of box checks spread evenly over the class names; plan in `docs/phases/p8a-class-balanced-checks-prereg.md` |
| `experiments/p8a/gain_correction.py` | a correction of a small-set gain to the full-set size, which failed its rules; plan in `docs/phases/p8a-gain-correction-prereg.md` |
| `experiments/p8a/published_pairs.py` | published AP on LVIS minival and on the full validation set for 30 detectors, with sources in `results/p8a/published_pairs.csv` |
| `experiments/p8a/minival_gap.py`, `experiments/p8a/sign_and_size.py` | how much of the higher AP on LVIS minival comes from its size (per-class AP of the 40 subsets in `results/p8a/minival_gap_classes`); direction against size of fifteen changes on small sets; plan and result in `docs/phases/p8a-minival-gap-plan.md` |
| `experiments/p8a/capture_more.py`, `experiments/p8a/score_more.py` | the main changes on four more detectors (OmDet-Turbo, OV-DINO, Detic, RegionCLIP); plan in `docs/phases/p8a-more-detectors-prereg.md`, results in `results/p8a/more_detectors.json` |
| `experiments/p8a/auto_tuning.py` | one setting per class chosen on a small set and scored on the other images, and a bandit against taking turns; plan in `docs/phases/p8a-automatic-tuning-prereg.md`, results in `results/p8a/auto_tuning*.json` |
| `experiments/p8a/repeat_two.py` | the background gate and the learned choice of checks on the larger set; results in `results/p8a/two_gate.json` and `two_calls.json` |
| `notebooks/kaggle/p8a_llm` | prompts written by a language model against plain, swapped and random text; raw answers, cleaned texts and driver |
| `notebooks/kaggle/p8a_timing` | time per image of the detectors, the larger budget and the box checks on one GPU; needs `experiments/p8a/capture.py` in the same folder, run by `experiments/p8a/cloud/job.py`; result in `results/p8a/timing_l4.json` |
| `experiments/p1_phone/label_free.py` | agreement of two builds on unlabelled images |
| `experiments/p1_label_free` | the 60 INT8 files at a fixed score (`box_counts.py`), with a threshold matched to the float model (`match_cut.py`), and the choice of a calibration draw without labels (`choose.py`, two of its three rules missed); plan in `docs/phases/p1-label-free-draw-choice.md`, results in `results/p1_label_free` |
| `notebooks/kaggle/p1_scene_words` | short prompt lists per scene from two language models, against frequency and random lists |
| `docs/phases/` | study plans written before the runs, with amendments and results |
| `supplement/` | the written supplements of the three papers and their figures |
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

**P1, short article**
- `python3 papers/P1-jrtip/timing.py` rebuilds `results/p1_phone/timing_budget.json`. `trace_check.py` compares the tables with the stored results; it needs the manuscript text (`TRACE_MD`).

**P8**
- `python3 papers/P8-dmlr/trace.py PAPER.md supplement/P8_supplement.md` compares the tables with the result files; it needs the manuscript text.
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
- The P8 full trace and parts of the P1 trace depend on files outside this repository (see above).
- `experiments/p1_phone/run_samsung_app.sh` and the Firebase test lab files were prepared as runbooks; read them before running.

## Licence

AGPL-3.0-or-later (`LICENSE`), because several scripts import `ultralytics`. Third-party licences: `THIRD_PARTY.md`. Citation: `CITATION.cff`. Archive: https://doi.org/10.5281/zenodo.25442287 (all versions)
