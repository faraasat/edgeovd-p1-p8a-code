# P8-null A generality study: pre-registration (amendment series to docs/phases/p8-decode-levers.md)

Written 2026-12-18 BEFORE any confirmatory image was scored. Status of this registration: it is fixed only by the git commit that adds this file (hash recorded in the paper and in docs/research/meta/readiness/done-P8nullA-improve.md). No external registry (OSF, AsPredicted) holds a copy, so there is no independent timestamp. One person wrote it, ran it and reads the result. Edits after the first confirmatory run go in a dated "Amendments" section at the end, never in place.

What was done before this file: the capture and evaluation code (experiments/p8a/) was written and smoke-tested on a handful of images from the original tuning-split positions 0-999 (code check only; no AP was read as a result). No image of the sets below has been scored.

## Question
Do the two levers that beat their baseline in the 21-row study (detection budget 300 to 1000; tuned per-class NMS IoU) and three cheap companions (class-agnostic NMS, score threshold, prompt variants) hold (i) on a second detector from a different family and (ii) on a much larger evaluation set with many more rare categories than the original 29-box test split?

## Detectors (both permissive licences for the weights/code we use)
- YW: YOLO-World S v2 (as in the paper; ultralytics used for measurement only, imgsz 640, 1203 LVIS names, FP32 on GPU in this run).
- OWL: OWLv2 base patch16, checkpoint `google/owlv2-base-patch16` (self-trained on web pseudo-labels, Apache-2.0, NOT the LVIS-finetuned or ensemble checkpoints), fp16, 960 px input, own pad-to-square plus antialiased bilinear resize (not the HF image processor), text queries from LVIS names (max 16 tokens), score = sigmoid(logit). Candidates: top K=12000 (patch, class) pairs with score > 0.001 per image, same cap as the original study.

## Data (LVIS v1 val annotations; images from COCO)
Image lists are built by `experiments/p8a/capture.py meta` and stored in meta.json.
- t0: the original test split (positions 1000-1999 of the seed-0 permutation of the 4,809 minival images). Used only for a reproduction gate and per-class intervals on the old split.
- tune2: 2,000 images of the 15,000 val images outside minival (seed-1 permutation, positions 0-1999). The ONLY use is choosing the NMS IoU for OWL (and, as a secondary check, YW).
- confirm: the remaining 13,000 outside-minival val images. Nothing is fitted on it. All confirmatory contrasts are read here. It has about 150 rare categories and about 800 rare boxes (original test split: 16 classes, 29 boxes).
- tune (positions 0-999) is not scored in this study.
Both detectors saw no LVIS annotations in training. Overlap of web or Visual Genome images with COCO images is possible and not excluded; it is a stated limitation.

## Configurations captured
Per-class NMS at IoU 0.5, 0.6, 0.7, 0.8 and class-agnostic NMS at 0.7, top 1,000 kept (score order). OWL also: prompt "a photo of a {name}" and synonym-mean embedding, per-class NMS 0.7. Baseline everywhere: bare class name, per-class NMS 0.7, threshold 0.001, plain top-B by score. AP is LVIS Fixed AP (as in the paper) with the budget B in {100, 300, 1000} applied per image before AP, evaluated with the same numpy evaluator (`llmcv.cascade.LvisFast`, cross-checked against the official API in the original study).

## Uncertainty
Paired bootstrap over images (200 resamples, identical weights for lever and baseline, 95% percentile). Additionally, a two-level bootstrap that also resamples categories with replacement within each frequency group (rare, common, frequent), used for every AP_r statement. A claim about rare categories needs the two-level interval to exclude 0. Bonferroni check: for the 8 primary contrasts below, a normal-approximation interval with z = 2.73 around the bootstrap standard error is also reported; a decision that changes under it is called fragile.

## Hypotheses and decision rules (confirm set, per model unless stated)
- G0 (reproduction gate, YW on t0): AP at B=300 must be 28.96 +/- 0.5 and at B=1000 32.41 +/- 0.5 (paper values; this run uses a GPU and torchvision NMS). If it fails, the YW t0 rows are labelled not-reproduced and the cause is stated; confirm-set results are still reported.
- H1 (budget): d = AP(1000) - AP(300). Replicates if d >= +1.0 and the image-bootstrap interval excludes 0. Otherwise: fails to replicate (stated plainly, with the number).
- H2 (NMS IoU): at B=100, d = AP(tuned IoU) - AP(0.7). For YW the tuned IoU is 0.6 (fixed from the original tuning); for OWL it is the IoU in {0.5, 0.6, 0.8} with the highest tune2 AP at that budget (B chosen separately for 100, 300, 1000). Replicates the small gain if the interval's lower bound is > 0. Reported also at B=300 and 1000 (expected null; a gain there would be a deviation from the paper's pattern). Reported for YW both with fixed 0.6 and tuned on tune2.
- H3 (class-agnostic NMS): harmful if d <= -1.0 and the interval's upper bound < 0 at B=1000.
- H4 (threshold): AP at threshold 0.01 against 0.001 is "equivalent" at B=100 and B=300 if the whole 95% interval lies within +/-0.25 AP. Otherwise not equivalent (the direction is reported). (Threshold is applied after NMS to the pool.)
- H5 (prompts, OWL only, B=300): two-sided classification of "a photo of a {name}" and synonym mean against the name prompt: helps if interval lower bound > 0 and d >= +0.3, harms if upper bound < 0 and d <= -0.3, else null. Prediction made in advance: synonym mean null; no prediction for the photo template (OWL was trained with such templates in related work, so a gain is plausible).
- Pre-registered replication labels per lever and model: replicates / fails to replicate / reversed (significant opposite sign) / not testable. Success for the paper's generality claim needs H1 and H3 to replicate on both models; H2 and H4 are reported either way.

## Exploratory (no decision rule; labelled speculative in the paper)
Mechanism analysis on the per-class-NMS 0.7 pools (both models, t0 and confirm): recall of ground-truth boxes (IoU >= 0.5, LVIS eligibility rules) as a function of the per-image rank k; the share, score range and correctness of detections ranked 301-1000; the fate of kept detections (true positive, duplicate false positive overlapping an already matched ground-truth box at IoU >= 0.5, other scored false positive, unscored) at each budget and for each NMS IoU; per-class AP gain from budget against class crowding (mean ground-truth boxes per positive image). Rare-class results with the two-level interval. The reproduction detail of OWL preprocessing is not tuned.

## Not tested here (and why)
Definition prompts (OWL text length 16 tokens truncates them), image gating, crop verification, learned heads and distillation (need extra models or training; not training-free single-pass levers for OWL), INT8 damage (OWL has no INT8 build in this study), phone latency. The paper says so.

## Reporting commitment
All contrasts above are reported whether or not they replicate. A failure to generalise is written plainly in the abstract and discussion. Deviations go below with a date.

## Amendments
1. 2026-12-18 (before any AP of the confirm or tune2 sets was computed; engineering only, no hypothesis, set or rule changed): (a) two GPU capture runs were cancelled after the first shards because of speed (torchvision batched_nms falls back to a per-class Python loop above 20,000 coordinates; ultralytics' own NMS ran at conf 0.001) and a gcsfuse write error; the code now offsets class ids in float64 and calls torchvision nms once per IoU, runs ultralytics' own NMS at conf 0.9 with max_det 1 (its raw tensor is what is hooked), and writes shards locally before copying. Partial shards were deleted and the capture restarted from scratch. A 4-image CPU comparison of the two NMS routes gave identical scores and 99.2-100% identical class order. (b) Container: torch 2.4.1+cu121, ultralytics 8.4.246 (local smoke tests used torch 2.14), transformers 4.46.3. (c) The reproduction gate G0 was computed on the t0 YW pools before the rest of the evaluation finished: AP 24.35 / 29.00 / 32.44 at budgets 100 / 300 / 1000 against 24.35 / 28.96 / 32.41 in the paper, so G0 passes; the t0 AP_r values are 1.25 points higher than the paper at every budget (one rare class, tie handling in the evaluator, not investigated further).
2. 2026-12-18: the evaluator reports AP on a 0-1 scale; the paper scale is x100.
