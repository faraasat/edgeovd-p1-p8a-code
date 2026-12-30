# P1: choosing a calibration draw without labels. Plan and pass rule (written 2026-12-30, before the test is computed)

Question: P1 says to calibrate ten times and score every file. That needs labels. Can the developer pick a good INT8 file by comparing its boxes with those of the float model on unlabelled images?

## Known before this plan
- AP of all 60 files on images 1 to 1,000 and 1,001 to 2,000 (LVIS val2017 order).
- Disagreement on images 1,001 to 2,000 for the classes LVIS labels in each image (`results/p1_label_free/fresh_summary.json`). It follows AP loss there at Spearman 0.81, and the two bad draws (min/max, 128 images, draws 7 and 9) have the highest values. This was read today and is the reason for the test.
- That number uses the label file to choose the classes, so it is not label-free. Not known: disagreement over all 1,203 classes, on any image set.

## Test
| Item | Setting |
|---|---|
| Files | the same 60 INT8 files of YOLO-World S: 10 draws x {8, 128} images x {min/max, MER, 99.99th percentile} |
| Choice | boxes on images 1 to 1,000, all classes, no label file opened |
| Judged on | official AP loss on images 1,001 to 2,000 |
| Disagreement | as in Online Resource 1, S17: one minus F1 of same-class matching at IoU 0.5, boxes scoring at least 0.25, pooled over images |
| Rival | difference in the number of boxes, abs(INT8 / float - 1), same cut-off |

## Pass rule (all three)
1. Spearman of disagreement with AP loss over the 60 files is at least 0.7.
2. With 100 random images, the two bad draws rank as the two worst of their ten in at least 95% of 1,000 repeats.
3. Picking the file with the least disagreement among ten draws, averaged over the six groups, loses at most half the AP (over the best draw) that a random draw loses.

Reported without a rule: Spearman inside each group, the pick among all 60, 20 and 50 images, cut-offs 0.1 and 0.4, the rival. No setting changes afterwards.

## Limits known in advance
One detector, one runtime on x86, the same 60 files as before. A pass supports a selection step for this detector, not a general law.

## Result (2026-12-30): FAIL, two of three rules missed by a little
| Rule | Needed | Got |
|---|---|---|
| 1. Spearman with AP loss, 60 files | at least 0.7 | **0.657** |
| 2. Two bad draws ranked worst with 100 images | at least 95% | **100%** (also 100% with 20 and 50) |
| 3. Mean AP lost by the pick | at most 0.412 (half of 0.824) | **0.420** |

Agreement with the float model finds the bad draws and does not choose among the good ones. Inside groups the correlation runs from -0.52 (min/max, 8 images) to 0.73. The earlier 0.81 used the label file to choose classes. The plain number of boxes separates the bad draws just as well. Files: `results/p1_label_free/choose.json`, `box_counts.json`.

**Exploratory, no rule:** at score 0.25 the min/max files with 128 images return 3.1 to 10.3 times the boxes of the float model, MER files 0.72 to 1.37 times.

## Follow-up question, exploratory (written before it is computed)
Does a new cut-off per file repair this? For each file, take the cut-off at which it returns as many boxes as the float model does at 0.25 on images 1 to 1,000 (no labels), then compare precision and recall at IoU 0.5 on images 1,001 to 2,000 with the float model at 0.25. No pass rule; reported whatever it shows.

**Follow-up result (exploratory).** Medians over ten draws; the float model has precision 83.4 and recall 15.8 at 0.25.

| Files | Cut-off matched | Precision at 0.25 / matched | Recall at 0.25 / matched |
|---|---|---|---|
| min/max, 128 | 0.57 | 67.0 / 82.7 | 20.1 / **9.1** (bad draws 4.1 and 4.7) |
| MER, 128 | 0.25 | 83.1 / 83.2 | 14.8 / 14.5 |
| 99.99th percentile, 128 | 0.19 | 86.0 / 81.3 | 10.8 / 14.7 |

A new cut-off repairs the percentile files and not the min/max files at 128 images. File: `results/p1_label_free/match_cut.json`.
