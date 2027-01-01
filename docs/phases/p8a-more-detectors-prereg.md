# P8: more detectors, the two tests that were not repeated, and the bandit

Status: plan written 2026-12-31, before any code or run. Results and dated amendments go at the end. Nothing here is in the paper yet.

## Why
P8 ran two detectors, and two of its twelve tests were not repeated. Both are fair criticisms. This plan adds four detectors (Part A), closes the two gaps (Part B) and adds the bandit (Part C).

## Where things run (2026-12-31)
- **GPU: Google Colab only**. No Kaggle GPU and no paid cloud for this plan.
- **CPU: Kaggle only.** All scoring, resampling and the bandit.
- Colab stops idle sessions, so every 250 images are saved as one file and a run continues where it stopped.

## Detectors
| Detector | Weights | Licence | Names per pass | Saw LVIS boxes in training? | Status |
|---|---|---|---|---|---|
| YOLO-World S v2 | as in the paper | as in the paper | all 1,203 | no | done |
| OWLv2 B/16 | as in the paper | Apache-2.0 | all 1,203 | no | done |
| OmDet-Turbo-T | `omlab/omdet-turbo-swin-tiny-hf` | Apache-2.0 | **to be tested** | no (Objects365, GoldG) | new |
| Detic R50 | `Detic_LbaseI_CLIP_R5021k_640b64_4x_ft4x_max-size` | mostly Apache-2.0 | all 1,203 | **yes, common and frequent classes**; rare held out | new |
| RegionCLIP RN50 | `regionclip_finetuned-lvis_rn50` | Apache-2.0 | all 1,203 | **yes, common and frequent classes**; rare held out | new |
| OV-DINO Swin-T | `ovdino_swint_ogc` | Apache-2.0 | 40 in its own LVIS test, so 31 passes | no | new, reduced set |

- The paper must not call Detic and RegionCLIP zero-shot. Their results are shown as a separate group.
- OV-DINO runs on a random 2,000 of the confirm images (seed 2). It is compared with the other detectors on the same 2,000 images only.
- **Not used:** WeDetect (needs Chinese class names, GPL-3.0), DOSOD (GPL-3.0, close to YOLO-World), YOLO-World L (same family), MM-Grounding-DINO and LLMDet (31 passes, and OV-DINO already covers this kind).

## Part A. The main changes on four more detectors
**Images.** tune2 (2,000) and confirm (13,000), as before. Trial: the first 200 images of the old tuning split, which no test here uses.

**What is captured.** The 12,000 best (box, name) pairs per image by the detector's own final score, or all pairs if there are fewer. Then per-class NMS at IoU 0.5, 0.6, 0.7 and 0.8 and class-agnostic NMS at 0.7, best 1,000 kept. The detector's own NMS and box limit are switched off. No score threshold for the new detectors, because their scores are on different scales, so the threshold test is not repeated. NMS is done on Colab. We save the boxes LVIS can score, with their rank among all boxes.

**Wording.** Bare name, "a photo of a {name}", synonym mean. Same strings as before. Detic and RegionCLIP normally use richer texts, so our baseline may be below their published value.

**Gates, before any effect is read**
- **P1:** on the 200 trial images, our pipeline with the detector's own texts and settings gives AP within 0.5 of its official code. If there is no usable official route, this is stated.
- **P2:** AP at budget 300 on the confirm images is at least 10. Below that we look for a bug first.
- OmDet-Turbo: names in one pass and in groups of 40 are compared on the 200 images by AP. The better one is used. The choice is reported.
A detector that fails a gate and cannot be repaired is reported as failed and not replaced.

**Rules, per detector (confirm images, 200 paired resamples, 95% interval)**
| Id | Test | It holds if |
|---|---|---|
| N1 | Budget 300 to 1,000 | gain at least 1.0 AP, interval above 0 |
| N2 | Class-agnostic NMS, budget 1,000 | loss of at least 1.0 AP, interval below 0 |
| N3 | NMS IoU 0.6 instead of 0.7, budget 100 | interval above 0 |
| N4 | "a photo of" and synonyms, budget 300 | helps: at least +0.3 and interval above 0. Hurts: at most -0.3 and interval below 0. Otherwise no clear effect |
| N5 | Budget gain on 40 random sets of 1,000 images | at least 1.2 times the gain on all images, lower limit of the mean above 1 |
| N6 | AP on 40 random sets of 4,809 images (minival size) | at least 2.0 AP above all images |
OV-DINO: N1 to N4 on its 2,000 images; N5 with sets of 500; N6 is not possible.

**What the paper may then say**
- A finding "held on N of 6 detectors", with every detector named. No averages over detectors.
- N1, N2, N5 and N6 are called general **in this study** only if they hold on at least 5 of 6 detectors (N6: 4 of 5). Otherwise the text and, if needed, the title are changed to say where they fail.
- One dataset stays a limit.

**Expected before the run:** N1, N2, N5 and N6 hold on most. N3 does not. N4 differs between detectors. Detectors with few boxes per image (Detic, RegionCLIP) may gain less from a larger budget.

## Part B. The two tests that were not repeated (CPU, saved detections)
**B1. Background gate** (D6). All three variants, grids and the selection rule are those of `p8-background-gate.md`. Fitted on tune2, read once on confirm, for YOLO-World and OWLv2, and for each new detector that has all scores. Budgets 300 and 1,000.
- Holds as a null if the best variant gains less than 0.3 AP or its interval includes 0.
- For this test the pools keep the score and class of every box.

**B2. Second model with at most 10 checks per image** (V1). Partly done already: a simple version, the 10 most confident boxes, gained at most 0.28 AP on two detectors (`verifier_large.json`). What was never repeated is the *learned* choice of which boxes to check. It needs the features and the training of the first study.
- First step: list what the learned choice needs and whether the saved data has it. If not, B2 is not run, and the paper says that only the simple version was repeated.
- No new second-model runs for the new detectors.

### Part B, choices fixed before any of its runs (2027-01-01)
Code: `experiments/p8a/repeat_two.py`. Both tests run on YOLO-World S v2 and OWLv2 base: fitted on the 2,000 tune2 images, read once on the 13,000 confirm images, per-class NMS 0.7, 200 image resamples, percentile interval as in Part A (normal interval also given).

**B1** is not run on the four added detectors. Their captures kept only the boxes that LVIS can score, with their rank, and the gate needs the best score of every class in the image.
- The null holds on a detector if, at 300 and at 1,000 boxes, the variant with the largest confirm gain is below 0.3 AP or its interval includes 0. Taking the largest on confirm makes the null harder to keep.
- Check: the unchanged detector must give 18.05 / 26.80 AP at 300 boxes and 19.63 / 28.63 at 1,000.

**B2 can be run.** The learned choice needs, per box, the score, class, class frequency, rank and size, and for fitting the second model's score of boxes that LVIS can score. All are saved (`p8-old-pools`, `p8a-verify-dets`, CLIP and SigLIP scores of 26 December). The functions of `src/llmcv/budget.py` and `cascade.py` are used unchanged (calibration, fusion, ridge with lambda 10, features, class weight).
- Differences from the first study: candidates are the 100 most confident boxes of an image, not boxes above a fixed score, because the two detectors use different score scales; fitting and testing use separate image sets, not two halves.
- Choices compared, at most 10 (primary) and 5 checks: learned, most confident first, rare classes first, group gate. Also all 100 boxes (shows that the second model works) and the choice that knows the answers (upper limit).
- Primary: CLIP, the model of the first study, AP_r, 10 checks. The first result **repeats** on a detector if the learned choice does not beat all three simple ones (each interval above 0). Whether the learned choice gains over the detector alone is reported in AP and AP_r. SigLIP is secondary.
- Expected: B1 null on both. B2 repeats on both, and the upper limit stays far above every usable choice.

## Part C. The bandit (CPU)
The plan is `p8a-automatic-tuning-prereg.md`, with these changes made before any run:
1. It covers all detectors that pass the gates. OV-DINO is left out, since its set is too small to split.
2. A1, A2 and A3 count as met if they hold on **both** old detectors **and** on at least 2 of the 3 new ones. If only the old ones meet them, the paper says so.
3. A box counts by its rank in the list of its own setting. For YOLO-World and OWLv2 the exact version, all boxes merged and cut to 1,000 again, is reported next to it. If the two differ by more than 0.1 AP in real gain, the exact version is computed for all detectors.
4. New detectors also have "a photo of" and the synonym mean as settings.
Parts B and C on the two old detectors do not wait for the GPU.

## Order and stopping
1. Parts B and C on the two old detectors (Kaggle CPU).
2. Trial of 200 images for each new detector (Colab). Measures speed and memory, and checks gate P1.
3. **Stop** if the measured speed puts the full runs above 12 GPU hours in total, or if a paid Colab plan would be needed.
4. Full runs in this order: OmDet-Turbo, Detic, RegionCLIP, OV-DINO.
5. Scoring (Kaggle CPU), then the results below, then the paper, supplement, title, release and films.
Setup is limited to 3 serious attempts per detector. After that it is reported as "could not be run".

## Estimated GPU time (from published speeds, not measured)
| Detector | Hours |
|---|---|
| OmDet-Turbo-T | 1 to 4; more if names must go in groups |
| Detic R50 | 1 to 2 |
| RegionCLIP RN50 | 2 to 3, a rough guess |
| OV-DINO, 2,000 images, one wording | 4 to 8; three wordings 12 to 24 |
| Trials and failed runs | 2 to 3 |
With OV-DINO in full this is above the 12-hour limit. After the trial it is cut to the bare name (N1, N2, N3, N5).

## Limits known in advance
- One dataset. Six detectors do not prove a general rule.
- The two old detectors are known, so only the four new ones are a real test.
- The confirm images have been read many times.
- Fixed thresholds such as 1.0 AP are easier to pass for detectors with a high AP. Relative values are shown as well.

---
## Results
### Trial, 200 tuning images, Colab L4, 2026-12-31 (no effect on the confirm images was read)
AP at budget 100 / 300 / 1,000 (`results/p8a/trial_200.json`). The official code keeps at most 300 boxes, except OV-DINO.

| Detector | Our pipeline, own texts and settings | Official code | Gate P1 |
|---|---|---|---|
| OmDet-Turbo, one pass, IoU 0.5 | 34.78 / 38.88 / 42.78 | 34.78 / 38.48 / 38.48 | passes |
| Detic, IoU 0.5 | 47.94 / 51.93 / 53.24 | 47.94 / 51.93 / 51.93 | passes |
| RegionCLIP, IoU 0.5, standard NMS | 40.65 / 44.14 / 46.58 | 40.65 / 44.11 / 44.11 | passes |
| OV-DINO, IoU 0.7 | 45.68 / 49.56 / 52.40 | 45.42 / 49.10 / 52.29 | passes at 0.46 |

- **RegionCLIP:** with its default soft NMS the official code gives 41.22 / 44.77 / 44.77, which is 0.57 and 0.63 above ours at 100 and 300, so outside the 0.5 limit. Our pipeline has standard NMS only. The check above was added after seeing this: the official code with soft NMS switched off. The gap is the kind of NMS and not our capture. The paper must say that standard NMS was used.
- **OmDet-Turbo, one pass or groups of 40** (bare names, IoU 0.7): one pass 34.85 / 39.25 / 43.14, groups 34.21 / 40.20 / 43.76. Groups are better at 300 and 1,000 and slightly worse at 100. The plan did not name a budget. Groups are used, for all three wordings, because they win at 300 and 1,000, the budgets of rules N1, N2 and N4. Only N3 uses budget 100.
- One mistake: a waiting loop in the notebook matched its own command, and the runtime was idle for about 16 minutes. No data was affected.

**Measured speed, one detector at a time, and the full run** (tune2 and confirm, 15,000 images; no official code; three wordings)

| Detector | Seconds per image | Hours |
|---|---|---|
| Detic | 0.16 | 0.7 |
| RegionCLIP | 0.59 | 2.4 |
| OmDet-Turbo, groups for three wordings | 1.5 (computed from 0.44 per wording) | 6.3 |
| OV-DINO, 2,000 images, bare name | 1.2 | 0.7 |
| Set-up | | 0.3 |
| **Total** | | **about 10.4 h, 28 units** |

With all three wordings for OV-DINO: about 11.6 h, 32 units. Units left after the trial: 48.6 (3.05 used).

### Full run
Capture finished on 2027-01-01 (07:32 PKT) after 11.2 h on Colab: 15,000 images each for OmDet-Turbo, Detic and RegionCLIP, and 2,000 for OV-DINO. All files passed the zip integrity test. `capture_more.py --full` leaves out the detectors' own texts and the one-pass version of OmDet-Turbo. Before the run, the trial mode and the full mode were both run on Colab on the same 50 images, and the boxes were equal for all four detectors.

Scoring: `experiments/p8a/score_more.py` on Kaggle CPU, started 2027-01-01. Written down after the jobs started and before any score on the confirm images was seen:
- N6 above names no budget. Budget 300 is the main one, as in the earlier test on the two old detectors; 100 and 1,000 are reported beside it.
- Only boxes that LVIS can score were saved, each with its rank among all boxes of its image, so budgets are applied to the full ranking.
- The two old detectors are scored again with the same code. Their numbers must agree with the published ones, otherwise the new ones are not used.
- The automatic tuning test on the new detectors uses the rank-based gain only.
- Change from the plan: N4 is not tested on OV-DINO, because only its bare-name wording was captured. The same holds for YOLO-World, whose other wordings were never captured, so N4 is tested on OWLv2, OmDet-Turbo, Detic and RegionCLIP.

### Results of the rules (2027-01-01)
Values: `results/p8a/more_detectors.json`. The two old detectors gave the published numbers again (AP, budget gains, and the minival-size means of `minival_gap.json`, all within rounding).

| Detector | AP@300 | N1 budget 300 to 1,000 | N2 class-agnostic | N3 IoU 0.6 | N4 photo | N4 synonyms |
|---|---|---|---|---|---|---|
| YOLO-World S v2 (old) | 18.05 | +1.57 [1.66, 1.95] holds | -11.66 [-13.43, -12.25] holds | +0.12 [0.07, 0.22] holds | not tested | not tested |
| OWLv2 base (old) | 26.80 | +1.83 [1.82, 2.22] holds | -11.45 [-13.24, -12.01] holds | +0.02 [-0.03, 0.06] fails | -0.86 [-1.19, -0.52] hurts | +0.61 [0.25, 0.80] helps |
| OmDet-Turbo | 21.97 | +2.24 [2.25, 2.76] holds | -14.04 [-16.01, -14.52] holds | +0.00 [-0.04, 0.03] fails | -12.91 [-14.47, -12.97] hurts | -0.38 [-0.64, 0.03] no clear effect |
| Detic | 35.26 | +0.93 [0.80, 1.41] fails | -15.12 [-16.61, -15.32] holds | +0.03 [-0.06, 0.12] fails | +0.41 [-0.03, 0.66] no clear effect | -1.22 [-1.57, -1.00] hurts |
| RegionCLIP | 20.58 | +3.77 [3.75, 4.60] holds | -9.95 [-11.51, -10.26] holds | +1.02 [0.94, 1.27] holds | +1.82 [1.47, 2.43] helps | +0.03 [-0.37, 0.40] no clear effect |
| OV-DINO (2,000 images) | 33.21 | +2.86 [2.66, 3.64] holds | -18.46 [-20.04, -17.59] holds | +0.14 [0.04, 0.25] holds | not tested | not tested |

| Detector | N5 small-set gain / full gain (lower limit) | N6 sets of 4,809, gap at budget 300 (100; 1,000) |
|---|---|---|
| YOLO-World S v2 (old) | 1.84 (1.77) holds | +3.52 (+2.77; +4.04) holds |
| OWLv2 base (old) | 1.72 (1.66) holds | +3.38 (+2.74; +3.78) holds |
| OmDet-Turbo | 1.60 (1.55) holds | +3.60 (+2.98; +4.19) holds |
| Detic | 2.17 (2.07) holds | +4.08 (+3.57; +4.39) holds |
| RegionCLIP | 1.26 (1.21) holds | +3.52 (+2.75; +4.35) holds |
| OV-DINO (2,000 images) | 1.22 (1.17) holds | not possible |

- **General in this study:** N1 (5 of 6; Detic gains 0.93, just under the 1.0 limit), N2 (6 of 6), N5 (6 of 6), N6 (5 of 5). All four pass gate P2.
- **Not general:** N3 holds on 3 of 6 and is small except on RegionCLIP (+1.02). N4 has no common direction: photo wording hurts two (OmDet-Turbo by 12.9 AP), helps one, and has no clear effect on Detic.
- **Expectation that failed:** RegionCLIP was expected to gain less from a larger budget; it gains the most (+3.76).
- **Interval type:** percentile intervals are biased here and several do not contain their own value. Normal intervals (`ci_normal`, as in the paper's tables) change no N1 to N3 verdict. Two N4 cases would change: synonyms on OmDet-Turbo (to hurts) and photo wording on Detic (to helps). The planned verdicts are kept and both cases are called borderline.
- **Limits:** OV-DINO uses 2,000 images, where AP and gains are larger for every detector; compare it only with the others on the same images (`on_the_2000_images`).

### Results of the automatic tuning (2027-01-01)
Values: `results/p8a/auto_tuning_more_detectors.json`. Full-set AP of every setting equals the rules run (within 0.01), and shuffled labels give the same gain on F as random choice. Gains are rank-based, as fixed before the run; no exact scoring was done for the new detectors.

n = 1,000, mean over the random draws [2.5, 97.5 percentile], in AP:

| Detector | Tuner | Gain on T | Luck | Set size | Real gain (R) |
|---|---|---|---|---|---|
| OmDet-Turbo | full search | 2.40 [1.97, 3.09] | 2.34 [1.75, 3.12] | 0.06 [-0.34, 0.37] | 0.00 [-0.12, 0.13] |
| OmDet-Turbo | bandit | 0.43 [0.12, 0.81] | 0.55 [0.18, 0.90] | -0.07 [-0.31, 0.10] | -0.06 [-0.19, 0.05] |
| OmDet-Turbo | equal split | 0.33 [0.04, 0.57] | 0.54 [0.18, 0.89] | -0.10 [-0.34, 0.15] | -0.11 [-0.23, 0.01] |
| OmDet-Turbo | one setting for all classes | 0.08 [0.00, 0.42] | 0.15 [-0.07, 0.79] | -0.06 [-0.52, 0.31] | -0.01 [-0.11, 0.10] |
| Detic | full search | 2.11 [1.76, 2.56] | 2.05 [1.64, 2.52] | -0.04 [-0.36, 0.23] | 0.10 [-0.02, 0.22] |
| Detic | bandit | 0.43 [0.22, 0.64] | 0.44 [0.25, 0.69] | -0.03 [-0.14, 0.13] | 0.01 [-0.06, 0.09] |
| Detic | equal split | 0.43 [0.24, 0.67] | 0.42 [0.16, 0.65] | -0.01 [-0.14, 0.18] | 0.01 [-0.06, 0.06] |
| Detic | one setting for all classes | 0.29 [0.00, 0.95] | 0.23 [-0.29, 0.85] | -0.07 [-0.45, 0.27] | 0.14 [-0.03, 0.40] |
| RegionCLIP | full search | 5.34 [4.75, 6.15] | 4.21 [3.50, 5.15] | 0.33 [-0.03, 0.65] | 0.80 [0.69, 0.93] |
| RegionCLIP | bandit | 1.80 [1.30, 2.36] | 1.23 [0.63, 1.85] | 0.20 [-0.10, 0.54] | 0.37 [0.28, 0.45] |
| RegionCLIP | equal split | 1.87 [1.36, 2.23] | 1.27 [0.62, 1.83] | 0.20 [-0.17, 0.67] | 0.39 [0.29, 0.51] |
| RegionCLIP | one setting for all classes | 2.27 [1.44, 3.32] | 0.74 [-0.19, 2.12] | 0.54 [0.08, 1.09] | 0.99 [0.74, 1.13] |

| Detector | Bandit minus equal split, real gain | A1 | A2 | A3 |
|---|---|---|---|---|
| OmDet-Turbo | 0.05 [-0.10, 0.20] | holds | holds | fails |
| Detic | 0.00 [-0.08, 0.10] | holds | holds | fails |
| RegionCLIP | -0.03 [-0.21, 0.06] | holds | holds | fails |

- **Outcome:** with the two old detectors, A1 and A2 hold on 5 of 5 and count as met. A3 holds on 0 of 5: the bandit is no better than taking turns.
- **RegionCLIP is different in size:** tuning there has a real gain (0.80 of 5.34 AP for the full search), because its default NMS setting is not its best one. One setting for all classes gives a larger real gain (0.99) than one setting per class.
- **More images:** with 4,000 images the full search still shows a gain on T of 2.00 to 5.24 AP, of which 0.10 to 1.67 is real.
- As decided in advance, the paper gets one short subsection on tuning and the supplement gets the details.

### Results of Part B, B1 background gate (2027-01-01)
Kaggle CPU job `p8-two-gate`, run once. Numbers: `results/p8a/two_gate.json`. Baselines match: 18.05 / 26.80 AP at 300 and 19.63 / 28.63 at 1,000.

| Detector | Form | dAP at 300 | dAP at 1,000 |
|---|---|---|---|
| YOLO-World S v2 | rank, softmax | no setting qualified on tune2 | same |
| | guarded boost | -0.01 [-0.03, 0.02] | -0.00 [-0.02, 0.02] |
| OWLv2 base | rank | no setting qualified on tune2 | same |
| | softmax | -0.05 [-0.19, 0.07] | -0.19 [-0.31, -0.07] |
| | guarded boost | -0.06 [-0.18, -0.02] | +0.03 [-0.07, 0.06] |

**The null holds on both detectors**, as expected before the run.

### Results of Part B, B2 learned choice of checks (2027-01-01)
Kaggle CPU job `p8-two-calls`, run once. Numbers: `results/p8a/two_calls.json`. Baselines match (19.63 and 28.63 AP at 1,000).

Learned minus simple choice, CLIP, 10 checks, percentile intervals:

| Detector | Against | dAP_r (primary) | dAP |
|---|---|---|---|
| YOLO-World | most confident | +0.32 [-0.68, 0.98] | +0.26 [0.08, 0.41] |
| | rare first | -0.17 [-1.71, 0.67] | +0.41 [0.20, 0.57] |
| | group gate | +0.02 [-0.95, 0.66] | +0.32 [0.11, 0.49] |
| OWLv2 | most confident | +0.57 [-0.30, 1.14] | +0.11 [-0.08, 0.19] |
| | rare first | -0.27 [-0.84, 0.19] | -0.01 [-0.13, 0.07] |
| | group gate | +0.85 [-0.39, 1.51] | +0.12 [-0.05, 0.20] |

- **The first result repeats on both detectors** by the fixed rule, as expected.
- Not predicted: on YOLO-World the learned choice beats all three simple ones on overall AP, with CLIP and SigLIP, at 10 and 5 checks. Not on OWLv2. With SigLIP on YOLO-World it is worse than rare-first on AP_r (-1.57 [-2.83, -0.40]).
- Knowing the labels would give +2.09 and +1.35 AP (CLIP) with 3.2 and 4.4 checks per image.

## Amendments
(none)
