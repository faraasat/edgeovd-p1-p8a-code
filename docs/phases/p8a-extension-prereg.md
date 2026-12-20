# P8-null A extension: pre-registration (written 2026-12-19, before any new run or new rare-class reading)

Self-timestamped by git (no external registry). One author wrote this, will run it and read it. It extends `p8a-generality-prereg.md`
(commit 4e4fdec); everything there still holds. Budget for this extension: USD 3.00 in total (Google Cloud, the project account only).

## What is already known when this is written (so the reader can tell confirmatory from descriptive)
- Seen: all-category AP contrasts of the four decoding levers on the LVIS confirm set (13,000 images, both detectors); the rare-class
  budget gain (YOLO-World +1.35 AP_r, OWLv2 +1.26 AP_r, Bonferroni intervals); the baselines in Table 2 of the paper.
- Not seen when this is written: AP_r contrasts with category-and-image resampling for IoU, class-agnostic NMS and the score threshold;
  per-class sign counts for any lever on rare classes; anything on Open Images.
- Rows are labelled "seen" or "unseen" in the report. Seen rows are descriptive only, whatever their verdict.

## Part A. Rare-class re-test on the largest rare split LVIS val can give
LVIS val has 19,809 images: the 4,809 minival images (the old study used 1,000 of them as test split with 16 rare classes and 29 rare
boxes), 2,000 `tune2` images (used only to choose an IoU) and the 13,000 `confirm` images (132 rare classes, 841 rare boxes, 29 times the old
count). No LVIS val image is unused, so no larger rare split exists in val without reusing tuning images; `confirm` is the rare split. Rare
means the standard LVIS label `r` (1 to 10 training images per category), unchanged. We do not pool in `tune2` (it was used to pick IoUs)
and we do not use LVIS train (annotations not exhaustive; YOLO-World's training data may contain the images).

Data: cached bootstrap output of `experiments/p8a/evaluate.py` (200 resamples, seed 0, paired across configurations), no new detector run.
Interval: normal, centred on the point estimate, 95%, SE from the replicates of the category-and-image resampling (rare categories resampled
within the rare group, images resampled), the interval used in Table 3 of the paper. Image-only SE is reported next to it.
A contrast is "excluded 0" when its interval does not contain 0.

| id | contrast (AP_r, confirm) | prediction | decision rule |
|---|---|---|---|
| RA1 (seen point) | budget 1,000 minus 300, per-class NMS 0.7 | YOLO-World excludes 0; OWLv2 includes 0 | verdict per detector: "gain" if excludes 0 and d > 0, "null" if includes 0, "loss" if excludes 0 and d < 0 |
| RA2 (unseen) | per-class NMS IoU 0.6 minus 0.7 at budget 1,000 and at 100 | includes 0 for both detectors at both budgets | "null" if includes 0; else "gain"/"loss" by sign |
| RA3 (unseen) | class-agnostic NMS 0.7 minus per-class 0.7 at budget 1,000 | loss of at least 5 AP_r on both, excludes 0 | "harmful" if d <= -5 and interval below 0; else "not shown harmful" |
| RA4 (unseen) | score threshold 0.01 minus 0.001 at budget 300 | within +-0.5 AP_r on both | "equivalent" if interval lies within [-0.5, +0.5] (wider than the 0.25 used for all-category AP because 132 classes are noisier); else "not shown equivalent" |
| RA5 (unseen) | per-class AP_r change under the budget change, among the rare classes whose AP changes | more rare classes improve than worsen on both detectors | exact two-sided binomial sign test at 0.05: "broad" if improved share > 0.5 and p < 0.05, "mixed" if p >= 0.05, "reversed" otherwise; also report the share of the summed positive gain held by the top 10% of classes |
| RA6 (descriptive) | AP_r contrast divided by AP (all-category) contrast, each lever | none | reported, no verdict |

Whatever comes out is reported. A "fails" on RA1 for YOLO-World would change the abstract's sentence on rare classes.

## Part B. Second dataset: Open Images V7 validation
Why this one: images CC BY 2.0 and boxes CC BY 4.0 (permissive), different image source, a 601-class vocabulary, and the ground-truth file and
image list already exist from another study in this repo (`experiments/p1_gen/prep_oi.py`, same seed-0 permutation of rotation-free
images, first 2,000, 15,017 boxes). COCO val2017 is not used because LVIS minival is the same image set.

Set: those 2,000 images, one set ("oi"). Nothing is tuned on it; every level is fixed in advance, so there is no tuning split.
Prompts: the 601 class names (lower case), one prompt per class, no synonyms, no template. Detectors and decoding exactly as in
`capture.py`: YOLO-World S v2 (imgsz 640), OWLv2 B/16 (fp16, 960 px pad-and-resize); top 12,000 pre-NMS candidates over all 601 classes with
score > 0.001; per-class NMS at 0.5/0.6/0.7/0.8, class-agnostic NMS at 0.7, top 1,000 kept.
Metric: the LVIS Fixed AP code of `evaluate.py` (budgets 100, 300, 1,000), run on the Open Images file in LVIS format. Every class counts
as frequent, so only overall AP is reported. A class counts in a given image if it has a box there or an image-level negative label
(confidence 0); detections of other classes in that image are ignored, as in LVIS. The 601 classes include parents of other classes (animal,
dog); we do not expand the hierarchy, so parent-class detections on images where only the child is boxed are ignored, not penalised.
Image-only bootstrap, 200 resamples, seed 0; the interval is the normal interval centred on the point (as Table 3).

| id | contrast (AP, Open Images) | prediction | decision rule |
|---|---|---|---|
| OB0 (gate) | AP at budget 1,000, per-class NMS 0.7 | both detectors above 5 AP | below 5 AP means a pipeline or label-name bug: stop, find it, report it, and do not read OB1 to OB4 until fixed |
| OB1 | budget 1,000 minus 300 | excludes 0 for both, smaller than on LVIS (fewer boxes per image: 7.5 against 12) so d < 1.0 | "replicates" if excludes 0 and d > 0; "null" if includes 0; "reversed" if excludes 0 and d < 0 |
| OB2 | IoU 0.6 minus 0.7 at budget 1,000 and at 100 (fixed value) | includes 0 for both detectors at both budgets | "null" if includes 0; else "gain"/"loss" by sign. A "gain" on one detector only is not a replication of the LVIS tuned-IoU result |
| OB3 | class-agnostic minus per-class NMS 0.7 at budget 1,000 | harmful on both | "harmful" if d <= -1 and interval below 0 |
| OB4 | score threshold 0.01 minus 0.001 at budget 300 | equivalent on both | "equivalent" if interval within [-0.25, +0.25] |

Success criterion for "the budget result travels to a second dataset": OB1 replicates and OB3 harmful on both detectors (the criterion of the
LVIS generality study). Exploratory (no verdict): IoU 0.5 and 0.8, budget 100, thresholds 0.005 and 0.02, per-class AP spread.

## Compute and stopping rules
- Detector capture: Cloud Run job with one NVIDIA L4 (us-central1, the project account
  with explicit flags only, image `p11/p8a:v4` from Artifact Registry, scripts from the bucket). Estimated price USD 1.1 to 1.3 per
  instance hour (L4 plus 4 vCPU plus 16 GiB, billed per second). Planned runtime under 1 hour in total.
- Scoring and the Part A re-analysis: CPU Cloud Run jobs (free tier 240k vCPU-s shared).
- Hard cap USD 3.00 for everything. Spend is tracked from job runtimes at the rate above (no billing API access); at an estimated USD 2.50
  all jobs are stopped and the state is reported. Every job created here is deleted after use.
- If the 2,000-image capture is too slow to finish inside the cap, the images done so far (a prefix of the fixed order) are scored and the
  shortfall is reported; the order is fixed, so no image is dropped after seeing a score.

## Not planned
No new lever, no tuning on Open Images, no on-device latency, no further detector. A single further dataset is the limit of this budget.
