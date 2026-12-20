# P8 prompt levers (study "levers", prompt part): zero-deployment-cost text prompts for YOLO-World S v2 on LVIS (PRE-REGISTRATION)

Written 2026-10-29 BEFORE any prompt variant was run on any image. Edits after the first run go in a dated "Amendments" section at the end, never in place. Sibling study: `docs/phases/p8-decode-levers.md` (decoding); the two share the split definition below but not any cache (this study needs max_det 1000 and a new forward pass per prompt).

## Question
Text embeddings are computed offline and baked into the graph (v5: embedding is a graph input; the graph and latency are unchanged). Does replacing the LVIS category-name embedding by a better offline-computed embedding (templates, synonyms, definitions, embedding-level combinations) raise LVIS Fixed AP, especially for rare classes?

## Model and protocol (fixed)
YOLO-World S v2 (`yolov8s-worldv2.pt`, FP32 PyTorch via ultralytics on the Mac CPU; AGPL code is imported only in `scripts/levers/prompt_capture.py`, never from `src/`). 1203 LVIS classes, imgsz 640, multi-label NMS, conf 0.001, IoU 0.7, max_det 1000, per-class top-10000 cap applied per split at evaluation (Fixed AP). Text features: OpenAI CLIP ViT-B/32 text tower (the one YOLO-World uses), L2-normalised; the 1xNx512 matrix replaces `txt_feats` (the neck sees it too, exactly as when the prompt is baked in). Evaluator: `llmcv.cascade.LvisFast` for point estimates, per-class AP and the paired bootstrap; the official `lvis` API on the same detections as a cross-check of every point estimate.

## Splits (frozen)
Image order = `img_order.json` (seed-0 permutation of the 4809 sorted LVIS minival image ids, from `scripts/llmcv/cascade_detect.py`; same as the decode study). **Tuning = positions 0-999; test = positions 1000-1999.** Disjoint. Variant choice uses tuning only; the test split is the confirmatory read-out. Variant-level results are reported on both. Caveat stated now: a 1000-image split contains only about 15 rare classes with GT (about 50-100 rare boxes), so APr is very noisy and rare-class conclusions are descriptive.

## Variants (all embedding-level, zero deployment cost)
Cleaning: `name` = LVIS `name` with `_` replaced by space (parentheses kept, as in every earlier run); synonyms and definitions are taken from the `synonyms` and `def` fields of `lvis_v1_val.json` (`_` replaced by space). CLIP tokenisation truncates at 77 tokens. "mean" = mean of unit-norm embeddings, then re-normalised.
1. `name`: baseline (embedding must agree with ultralytics' own `set_classes(names)`, cosine >= 0.999, else abort).
2. `photo`: "a photo of a {name}".
3. `syn`: mean over the (deduplicated) synonyms.
4. `def`: the definition text alone.
5. `namedef`: "{name}: {def}".
6. `tpl`: mean over 7 fixed templates applied to `name`: "a photo of a {}", "a photo of the {}", "a close-up photo of a {}", "a cropped photo of the {}", "a bright photo of a {}", "a low resolution photo of a {}", "a photo of a small {}".
7. `syntpl` (further idea): for each synonym the mean over the same 7 templates, then the mean over synonyms (union of 3 and 6; score-level synonym max-pooling is excluded because it costs deployment time).
No other variant will be run before the decision rule below is applied (no weights, templates or prompts tuned after seeing results).

## Hypotheses (with prior beliefs, written before the run)
- H1 (confirmatory): the variant with the highest tuning AP among variants 2-7 improves test AP over `name`, paired-bootstrap 95% CI of dAP excluding 0. Prior: probably null or small (|dAP| <= 0.5): YOLO-World was trained on short noun phrases, and 6 candidate variants are screened.
- H2: definition-bearing prompts (4, 5) lose AP against `name` on both splits (caption-length text is out of distribution for the trained head).
- H3 (rare, descriptive): the chosen variant raises APr; synonym/template averaging helps rare classes more than frequent ones. Prior: weak, and the data cannot confirm it at this sample size.

## Decision rules
- Selection: argmax tuning AP over variants 2-7. If its tuning dAP <= 0, the selected variant is still read once on test but the verdict is "no variant beats the name prompt".
- Claim "better prompts help at zero cost": only if on test the selected variant has dAP > 0 with the lower 95% CI bound > 0 AND point dAP >= +0.3 AP AND dAPf >= -0.5. Otherwise the result is reported as null (CI width stated); a CI inside [-0.5, +0.5] is reported as "no effect larger than 0.5 AP detectable".
- Rare claim: only if dAPr CI lower bound > 0 on test AND (rare classes improved) > (rare classes worsened) with a one-sided sign test p < 0.05 (ties excluded). Otherwise rare results are described, not claimed.
- Non-selected variants on test are descriptive; 6 comparisons are made, so an isolated nominal CI excluding 0 for a non-selected variant is not a finding.
- Robustness read-out for every variant and split: dAP/dAPr/dAPc/dAPf, number of rare classes improved/worsened (per-class AP difference), and the same after removing classes with <= 2 GT boxes in that split.
- If a claim is made: check that the gain survives the INT8 float-head graph (`yw5_n1203_int8cc.tflite`, v5 kernels on Kaggle CPU, baseline vs chosen variant on the test split), else report that it was not checked.

## Statistics
Paired bootstrap over images, B = 1000, seed 0, identical image-resampling weights for every variant within a split (`llmcv.cascade.bootstrap_weights`); percentile 95% intervals of the difference to `name`. Per-class AP differences come from the point estimate (weights = 1).

## Outputs
`results/levers/prompt_<variant>_<split>.json` (point estimates, official-API cross-check) and `results/levers/prompt_summary.json` (differences, CIs, rare counts, trimmed analysis). Raw detections stay in the scratchpad (not committed). Every number reported comes from those files.

## Amendments
(none yet)

## Results (2026-10-30; `results/levers/prompt_*.json`, `prompt_summary.json`; protocol as pre-registered, no deviations)
Harness check: baseline embedding equals ultralytics' `set_classes` (cosine min 0.9999994); LvisFast point estimates equal the official `lvis` API on the same detections for every variant and split. 798 of 1203 classes have only the name as synonym, so `syn` changes 405 classes. No definition exceeds 77 tokens.

| variant | tune AP / APr | tune dAP [95% CI] | test AP / APr | test dAP [95% CI] | test dAPr [CI] | test rare +/- (n=16) |
|---|---|---|---|---|---|---|
| name | 30.48 / 20.68 | - | 32.41 / 23.13 | - | - | - |
| photo | 26.78 / 15.49 | -3.70 [-4.84, -3.23] | 28.47 / 24.10 | -3.93 [-5.02, -3.64] | +0.97 [-6.4, 5.8] | 3 / 2 |
| syn | 30.25 / 23.18 | -0.24 [-0.77, +0.25] | 32.47 / 24.69 | +0.07 [-0.50, +0.22] | +1.56 [-1.4, 3.5] | 2 / 2 |
| def | 17.67 / 4.95 | -12.82 [-14.4, -12.1] | 19.96 / 20.49 | -12.44 [-14.4, -12.1] | -2.64 [-16.8, 7.8] | 4 / 4 |
| namedef | 22.58 / 9.11 | -7.90 [-9.1, -7.1] | 25.70 / 27.34 | -6.71 [-8.1, -6.3] | +4.20 [-8.1, 11.4] | 5 / 2 |
| tpl | 25.68 / 15.20 | -4.81 [-5.95, -4.34] | 27.78 / 24.54 | -4.63 [-5.81, -4.47] | +1.41 [-5.4, 5.9] | 3 / 2 |
| syntpl | 25.82 / 18.59 | -4.66 [-5.94, -4.34] | 27.83 / 23.48 | -4.58 [-5.76, -4.40] | +0.34 [-4.7, 4.4] | 2 / 2 |

Split content: tune 19 rare / 125 common / 347 frequent classes with GT (49 rare boxes); test 16 / 126 / 361 (29 rare boxes). Classes with <= 2 GT boxes: rare 15 (tune), 14 (test), so only 4 (tune) and 2 (test) rare classes remain after trimming, and the trimmed rare comparison is uninformative.
Verdict by the pre-registered rules: selected variant (max tuning AP among 2-7) = `syn`; its tuning dAP is <= 0 (-0.24), so the answer is "no variant beats the name prompt". On test `syn` is +0.07 [-0.50, +0.22]: no effect larger than 0.5 AP detectable; dAPf -0.19; rare-class gain +1.6 APr is inside its CI (rare 2 improved / 2 worsened / 12 tied). H2 confirmed (def and namedef lose 6.7-12.8 AP on both splits, frequent classes most). Templates and "a photo of a" lose about 4 AP (H3 and the hope for a zero-cost gain not supported). The INT8 float-head check was not run because no gain appeared.
Limits: one model, 1000-image splits (rare APr is based on 29-49 boxes), a fixed set of 7 templates, CLIP ViT-B/32 only; FP32 torch, not the TFLite graph.
