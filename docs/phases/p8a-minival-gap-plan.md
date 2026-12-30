# P8: is the gap between LVIS minival and larger sets a matter of set size? Plan (2026-12-30, before the run)

**Question.** Detectors score much higher on LVIS minival (4,809 images) than on the full validation set. Are the minival images easier, or is the set just smaller?

**Known before the run.** YOLO-World S v2 at budget 300 has 22.11 AP on minival and 18.05 on the 13,000 confirm images. Random confirm subsets give 22.26 at 4,000 images and 19.75 at 8,000, so a value near 21.6 is expected at 4,809. The answer is therefore half known; the run gives the exact size, the spread and the split below.

**Run.** 40 random subsets of 4,809 confirm images (seed 1, no replacement), YOLO-World and OWLv2, budgets 300 and 1,000, same evaluator. No model is run.

**Rules (YOLO-World, budget 300).**
1. *Size explains most of the gap* if (mean subset AP - 18.05) is at least two thirds of (22.11 - 18.05).
2. *Minival is not unusual for its size* if 22.11 lies inside the range of the 40 subsets.

**Descriptive.** Each subset AP minus the full-set AP is split into two parts: classes (full-set AP averaged over the classes the subset contains, minus full-set AP over all) and size (same classes, subset minus full set).

**Limit.** Minival images come from COCO val2017, confirm images from COCO train2017. One detector has minival results.

## Result (2026-12-30): both rules met
| Detector, budget | 13,000 images | 4,809 images, mean (SD) | Range | Same classes, fewer images | Other classes |
|---|---|---|---|---|---|
| YOLO-World, 300 | 18.05 | 21.58 (0.43) | 20.72 to 22.70 | +2.68 | +0.84 |
| OWLv2, 300 | 26.80 | 30.18 (0.55) | 29.30 to 31.46 | +3.63 | -0.25 |

Size explains 87% of the gap to minival (rule 1: at least 67%), and 22.11 lies inside the range (rule 2). Budget 1,000 gives the same picture. File: `results/p8a/minival_gap.json`. Direction against size of fifteen changes: `results/p8a/sign_and_size.json`.
