# P8-null A: do small evaluation sets exaggerate improvements in general?

Status: registered 2026-12-22, before the script was written or run. Results go below the line at the end.

## Question
The gain from raising the detection budget (300 to 1,000) is larger on small LVIS subsets. Is that true of other changes, does it go beyond the known rise of AP on small sets, does it lead to wrong choices, and can a simple rule limit it?

## What we already know (this is not a blind test)
- For every contrast below we have seen the value on all 13,000 confirm images and on one other split of 1,000 images (t0). On t0 most are larger than on the full set. The "a photo of" contrast has the opposite sign there (+0.16 against -0.86).
- From those two values, class-agnostic NMS on YOLO-World looks *not* exaggerated relative to AP (55% of AP on t0, 59% on the full set).
- We have seen the full subset curve for the 300 to 1,000 budget contrast. It is a check here and is not counted.
- Not seen: any subset curve for the other contrasts, any choice error, anything about a minimum number of images per class.

## Data
The stored detections of YOLO-World S v2 and OWLv2 B/16 on the 13,000 confirm images. Random subsets of 500, 1,000, 2,000, 4,000 and 8,000 images, 40 per size, seed 0: the same subsets as `set_size_gain.py`. No model is run.
The reference is the value on all 13,000 images. Intervals describe the spread over subsets of these images, not over new images.

## Contrasts (d = change in AP)
Baseline: bare class names, per-class NMS at IoU 0.7, score threshold 0.001. Primary contrasts have a full-set |d| of at least 0.5 AP.

| Id | Detector | Change | Full-set d |
|---|---|---|---|
| P1 | YOLO-World | budget 100 to 300 | +2.39 |
| P2 | OWLv2 | budget 100 to 300 | +2.84 |
| P3 | YOLO-World | class-agnostic NMS, budget 1,000 | -11.66 |
| P4 | OWLv2 | class-agnostic NMS, budget 1,000 | -11.45 |
| P5 | YOLO-World | score threshold 0.05, budget 1,000 | -1.85 |
| P6 | OWLv2 | "a photo of" prompt, budget 300 | -0.86 |
| P7 | OWLv2 | synonym-mean prompt, budget 300 | +0.62 |

Reported, not counted: budget 300 to 1,000 (both); IoU 0.5, 0.6 and 0.8 at budget 1,000 (both).

## Rules (all at 1,000 images)
- **S1, larger change.** Ratio = mean d over the subsets / full-set d. A contrast is exaggerated if the ratio is at least 1.20 and the lower 95% limit of the mean (SD / sqrt(40)) is above 1. S1 holds if at least 5 of 7 are exaggerated.
- **S2, larger than AP explains.** The same with d divided by the baseline AP of the same images. Exaggerated if the ratio is at least 1.10 and the lower limit is above 1. S2 holds if at least 5 of 7 are.
- **S3, wrong choices.** Settings compared at budget 1,000: IoU 0.5, 0.6, 0.7, 0.8 and class-agnostic, plus the two prompts for OWLv2. In each subset take the setting with the highest AP. S3 holds if, on both detectors, the choice differs from the full-set best in at least 20% of subsets *and* the mean full-set AP lost by the choice is at least 0.10. The second part is there because near-ties make the first part easy to meet.
- **S4, a minimum number of images per class.** Average over the classes with at least k images containing the class in the subset, k in {1, 2, 3, 5, 10, 20, 30}. Bias(k) = mean d over the subsets for those classes / full-set d of the same classes. A bias is not computed when that full-set d is below 0.3 AP in size. Choose, on YOLO-World only, the smallest k whose median |Bias - 1| over P1, P3 and P5 is at most 0.10. S4 holds if at that k at most one of the computable OWLv2 contrasts (P2, P4, P6, P7; at least 3 must be computable) has |Bias - 1| above 0.15. If no k qualifies, S4 fails. We also report how many classes the rule drops, by rare, common and frequent.

## Decision
- **Go** (plan runs with more detectors and a second dataset): S1 and S2 hold, and S3 or S4 holds.
- **No go** (P8 stays a TMLR paper and this becomes at most a short appendix): anything else.
S1 without S2 means that small sets mostly rescale AP, which is close to what the LVIS paper already reports.

## Check before reading
The budget 300 to 1,000 values must match `results/p8a/set_size_gain.json` within 0.002 AP at every size, and full-set values must match the table above within 0.01 AP. If not, nothing is read until the cause is found.

## Limits known in advance
One dataset. Two detectors. P3 and P4, and P1 and P2, are the same change on two detectors, so the seven are not independent. OWLv2 tests the S4 rule on a new detector but on the same images.

---
## Results (2026-12-22, `results/p8a/small_set_test.json`)
Checks passed. One code change after registration and before any result was read: detections LVIS does not score are dropped after ranking, to save memory (same values, tested).

| Rule | Outcome |
|---|---|
| S1 | holds, 5 of 7 (P1 to P5; ratios 1.38 to 1.87) |
| S2 | fails, 3 of 7 (P1, P2, P5) |
| S3 | fails (wrong choice in 25% of subsets on YOLO-World at a cost of 0.016 AP; 2.5% and 0.018 AP on OWLv2) |
| S4 | holds at k = 10, but keeps 155 of 534 classes, all frequent |

**Decision: no go.** P8 stays a TMLR paper and this is a short appendix.
Not predicted: both prompt contrasts are *smaller* on 1,000 images than on the full set (ratios 0.65 and 0.54), so small sets do not exaggerate every change.
S4 holds as registered but is not usable as advice for LVIS, because it removes every rare and common class.
