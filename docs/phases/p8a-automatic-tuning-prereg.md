# P8: does automatic tuning on a small set make inflated gains worse?

Status: plan written 2026-12-31, before any script. Run once on 2026-12-31. Results are below the line at the end. Changed before any run by Part C of `p8a-more-detectors-prereg.md`: more detectors, and how a box is ranked.

## Question
P8 shows that the gain of a fixed change looks larger on a small set. A tuner also *chooses* on that set. How much of a tuned gain is luck of the choice, how much is set size, and how much is left on other images? Does a bandit (simple reinforcement learning) do better than plain search?

## What we already know (not a blind test)
- One setting for all classes was tested before (`p8a-small-set-prereg.md`, rule S3, failed). Choosing among 5 to 7 settings on 1,000 images cost only about 0.02 AP. Repeating that with a bandit would add nothing.
- The rare/common score offsets gave no gain when fitted on tune2 (`selection_large_yw.json`).
- All full-set values of the settings below have been seen. Not seen: any choice made separately for each class.
So this test uses **one choice per class**, where each choice rests on few images.

## Earlier work (search of 2026-12-31: web search and excerpts, not full texts; OpenAlex was not available)
| Work | What it has | What it leaves open |
|---|---|---|
| Cawley and Talbot, JMLR 2010 | Overfitting in model selection | Detection |
| Schneider et al., "Overtuning in Hyperparameter Optimization", PMLR 293, 2025 | Tuning often overfits, more so on small data | Detection, and AP that rises on small sets by itself |
| "Agentic Search for Deployment-Specific Configuration of Promptable Detectors", arXiv 2612.13066 | **Closest.** Automatic search for frozen detectors. With 10 labels per class the mean gain falls from 0.236 on the holdout to 0.098 on test, and 4 of 19 regress | Luck and set size are not separated in the parts read; not on LVIS there |
| OVOD-Agent, arXiv 2511.21064 | A bandit for open-vocabulary detection, reported on LVIS minival | Whether such gains depend on set size |

A bandit for this kind of detector is therefore **not new**, and neither is the general fact that tuning overfits. The possible new part is the split into luck, set size and real gain on LVIS. Before any text is written: read the last two papers and Schneider et al. in full, and look for published versions.

## Data
Stored detections of YOLO-World S v2 and OWLv2 on the 13,000 confirm images. No model is run. CPU only.
Per draw, take disjoint random sets: T (tuning, n images), F (fresh, n images) and R (all remaining images). n = 500, 1,000, 2,000, 4,000; 40 draws; seed 1. n = 1,000 is primary.

## Settings
- YOLO-World: NMS IoU 0.5, 0.6, 0.7, 0.8. OWLv2: the same, plus "a photo of" and the synonym mean at IoU 0.7.
- Baseline: bare names, IoU 0.7. Budget 1,000. Class-agnostic NMS is left out, because it is not a choice for one class.
- A class with no ground truth in T keeps the baseline. Ties keep the baseline.
- After the choice, the boxes of all classes are merged per image, sorted by score and cut to 1,000.

## Tuners
1. **Full search:** the setting with the highest AP of the class on T.
2. **Random:** one random setting per class. A sanity check.
3. **Bandit:** T is split into batches of 100 images. In each batch every class tries one setting by Thompson sampling. The reward is the AP of the class on the batch, minus the baseline's. At the end the setting with the highest mean is kept.
4. **Equal split:** as 3, but settings take turns. This shows whether the learning in the bandit matters.
5. **One setting for all classes**, by full search. Links to the earlier test.
6. Reported only: full search, but only for classes in at least 10 images of T.

**Details fixed in the script before the first run** (commit 9b7c35dd; added here on 2026-12-31 while the job was running and before any result was read): a class learns only from batches that contain it. The baseline is never tried, because its reward is 0 by definition. Thompson sampling uses a normal prior with mean 0 and sd 5 AP, and a noise sd of 10 AP.

## Measures
For each tuner: gain over the baseline on T, F and R, each averaged over the classes with ground truth in that set.
- **Luck** = gain on T - gain on F.
- **Set size** = gain on F - gain on R.
- **Real gain** = gain on R.
Intervals: mean over the 40 draws with the 2.5 and 97.5 percentiles of the draws. Draws share images, so this is spread over subsets and not over new images.

## Rules (n = 1,000, full search, one choice per class)
- **A1, luck is large:** mean luck is at least 0.5 AP and its 2.5 percentile is above 0, on both detectors.
- **A2, the gain does not last:** the real gain is at most half the gain on T, on both detectors.
- **A3, learning helps:** the bandit's real gain is higher than that of the equal split by at least 0.1 AP, with the 2.5 percentile of the paired difference above 0, on both detectors.

## Decision
- A1 and A2 hold: one short subsection in the paper on tuning, details in the supplement.
- A3 holds as well: the bandit is named in that subsection.
- A3 fails: the paper says in one sentence that the bandit was no better than taking turns.
- A1 or A2 fails: supplement only, a few lines.
The title and the main claims do not change in any case. The rules are not changed after the run.

## Checks before reading
Full-set AP of every setting must match `small_set_test.json` within 0.01 AP. With the baseline as the only setting, all gains must be exactly 0. With shuffled setting labels per class, the mean gain on F must be the same as for tuner 2 within its spread.

## Limits known in advance
- **The bandit has no practical advantage for NMS**, since all NMS settings can be computed from one detector run. It could save runs only for the prompts.
- AP is not a sum over images, so the batch reward is a rough stand-in.
- Two detectors, one dataset, few settings. The confirm images have been used in many earlier tests.
- One choice per class is a stress test. We do not claim that people usually tune NMS this way.

---
## Results
Kaggle CPU job `p8-auto-tuning`, run once on 2026-12-31. Numbers: `results/p8a/auto_tuning.json`.

**Checks.** Full-set AP of all ten settings equals `small_set_test.json` (largest difference 0.000). Shuffled labels give the same mean gain on F as random choice (differences 0.005 and 0.023 AP, well within their spread). The baseline as the only setting gives 0 by construction, since each gain subtracts the baseline's AP; it was not run as a separate case. The table takes the AP of each class from its own setting, where the budget of 1,000 was applied with that setting for all classes. The full search was therefore also scored exactly, with boxes merged and cut. The real gain differs by 0.00 (YOLO-World) and 0.04 AP (OWLv2), inside the script's tolerance of 0.1. On OWLv2 the gain on T and the luck differ more, by 0.19 and 0.12: exact values are 2.59 and 2.05. The exact values lead to the same outcome for A1 and A2. The bandit was not scored exactly. In the paper, use the exact values for the full search.

One setting per class, n = 1,000, mean over 40 draws [2.5, 97.5 percentile], in AP:

| Detector | Tuner | Gain on T | Luck | Set size | Real gain (R) |
|---|---|---|---|---|---|
| YOLO-World | full search | 0.69 [0.56, 0.87] | 0.66 [0.48, 0.83] | 0.00 [-0.10, 0.08] | 0.03 [0.01, 0.04] |
| | bandit | 0.25 [0.17, 0.38] | 0.26 [0.13, 0.41] | -0.01 [-0.07, 0.06] | 0.00 [-0.01, 0.02] |
| | equal split | 0.27 [0.15, 0.39] | 0.27 [0.14, 0.38] | 0.00 [-0.07, 0.06] | 0.00 [-0.01, 0.02] |
| | one for all classes | 0.13 [0.00, 0.30] | 0.05 [-0.11, 0.23] | 0.00 [-0.14, 0.14] | 0.07 [0.00, 0.09] |
| OWLv2 | full search | 2.78 [2.38, 3.29] | 2.16 [1.79, 2.68] | 0.20 [-0.07, 0.43] | 0.42 [0.30, 0.52] |
| | bandit | 0.75 [0.48, 1.07] | 0.50 [0.21, 0.88] | 0.09 [-0.03, 0.32] | 0.16 [0.07, 0.26] |
| | equal split | 0.74 [0.48, 1.04] | 0.47 [0.21, 0.76] | 0.10 [-0.11, 0.31] | 0.17 [0.09, 0.28] |
| | one for all classes | 0.39 [0.01, 0.74] | 0.14 [-0.44, 0.51] | 0.05 [-0.21, 0.35] | 0.20 [-0.05, 0.32] |

**Rules.**
- **A1 holds** on both detectors: luck is 0.66 and 2.16 AP.
- **A2 holds** on both: the real gain is 4% and 15% of the gain on T.
- **A3 fails** on both: bandit minus equal split is 0.00 [-0.02, 0.01] and -0.01 [-0.13, 0.07] AP. The bandit is also below full search on R, by 0.03 and 0.25 AP.

**By the decision above:** a short subsection on tuning, with one sentence saying the bandit was no better than taking turns.

**Also seen (no rule):**
- Almost all of the inflation is luck of the choice. The set-size part has an interval that includes 0 at n = 1,000 on both detectors.
- More images help slowly. With 4,000 tuning images the full search still shows 0.45 and 2.63 AP on T, against 0.06 and 0.84 on R.
- On YOLO-World one setting for all classes gives more real gain (0.07) than one per class (0.03). On OWLv2 it gives less (0.20 against 0.42).

## Three more detectors (2027-01-01)
A1 and A2 also hold on OmDet-Turbo, Detic and RegionCLIP; A3 fails on all three. Table: `p8a-more-detectors-prereg.md`.

## Nearest work, read 2027-01-01 (after all tuning runs)
Read as extracts of the full text, not every page.
| Paper | Version to cite | What it shows | Difference from ours |
|---|---|---|---|
| Go, Agentic Search for Deployment-Specific Configuration of Promptable Detectors | arXiv 2612.13066 (NeurIPS 2026 workshop, no proceedings version found) | An agent picks prompts, calibration and adapters per deployment; a change is kept only if a paired bootstrap on the holdout supports it. Seven datasets: all gain on test. Ten-shot, 19 runs: 13 improve, 4 get worse, 2 change nothing; mean holdout gain 0.236, test 0.098 | Closest. It builds a tuner and measures the loss between holdout and test. It does not split the holdout gain into luck and real gain with shuffled labels, and blames part of the loss on missing labels. We have full labels, one fixed search and five detectors |
| Wang et al., OVOD-Agent | CVPR 2026, pp. 41416-41425 | A UCB bandit explores text and visual actions per image; LVIS AP +0.5 to +1.2 | Bandit over reasoning steps inside an image, no luck measurement. Ours spends a labelled-image budget on settings |
| Schneider, Bischl, Feurer, Overtuning in Hyperparameter Optimization | AutoML 2025, PMLR 293:17/1-43 | About 10% of tuning runs end worse than the default or first setting; worse with little data | Tabular and learning benchmarks, no detectors |
| Schroder et al., Overtuning Mitigation Strategies | AutoML 2026, PMLR 358:3/1-45 | 11 remedies on 51 tabular datasets; several lower overtuning but also test performance. Calls for studies outside tabular data | Supports our reason for the study |

Wording this allows: overtuning is known; the new part is its size for the post-processing settings of open-vocabulary detectors. Do not claim to be the first to see tuned detector settings fail on test data: Go (2026) reports this.
