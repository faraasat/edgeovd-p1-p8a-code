# P2 reduced GPU pilot: group-aware KD into a frozen-feature YOLO-World S head (pre-registration)

Written 2026-10-31 BEFORE any GPU session, any teacher/student AP number, or any training run for this study. Earlier P2 attempt (`p2-pilot.md`): a from-scratch 3.8M student on OWLv2 targets reached only 6.5 AP, so the group question was never testable (J3 arms A2/A4/A5 were implementation defects, A1 = A0 within noise). This pilot removes the weak-student confound: the student is a strong pretrained detector with frozen features, and only a small classification-side adapter is trained. Code: `scripts/p2/`, kernels `notebooks/kaggle/p2_reduced/`, results `results/p2/reduced_*.json`. Lessons applied from P5/P8 (training-free levers were all null or CI-including-0): kill rule, tune/test split, paired bootstrap, nulls reported plainly.

## 1. Question and claim (pilot level)
Does weighting the teacher's per-class distillation signal by LVIS frequency group (rare/common/frequent), with variance-aware weights (VA-GKD style, or a teacher-view-disagreement estimator), transfer more rare-class ability from a larger open-vocabulary teacher into a small student head than plain KD, at equal data and compute?
Claim tested: on LVIS minival tune images, some group-aware KD arm beats plain KD on APr with a paired-bootstrap CI excluding 0, without losing overall AP. Prior ownership: VA-GKD (owner, classification, synthetic benchmark) defined the batch-std group scale; here it is ported to a sigmoid region-text detector on LVIS (novel part), next to a second variance estimator (teacher flip-view disagreement).

## 2. Design
- **Student (frozen except adapter):** YOLO-World S v2 (`yolov8s-worldv2.pt`), FP32, 640x640 letterbox, 1203 LVIS names as text (raw names, `_`->space; the pipeline that gave 24.05). Backbone, neck, box branch and text embeddings are frozen. Input to the adapter is the BN'd 512-d class embedding E at each of the 8400 anchors (the tensor entering the contrastive head), exactly as in `notebooks/kaggle/ovd_int8_v7_full_minival/template_v7.py` (`tail`).
- **Teacher (frozen):** YOLO-World L v2 (`yolov8l-worldv2.pt`), same anchors (strides 8/16/32 at 640), same 1203 text embeddings. Teacher target for anchor n, class c: q = sigmoid(teacher logit). Teacher is fixed a priori (L, not M); no teacher shopping.
- **Adapter (trainable, ~0.65M params):** E' = E + U(D E) (rank 32, U zero-init); text offsets Delta_c (1203x512, zero-init) so w'_c = normalize(w_c + Delta_c); per-class bias beta_c (zero-init). Student logit = (E'.w'_c) * s_level + b_level + beta_c (s, b frozen from the model). Boxes are the frozen student boxes, so KD can only change the classification score, not the geometry (stated limitation: logits are mimicked at the same anchor, boxes of student and teacher at that anchor can differ).
- **Training data:** 5,000 COCO train2017 images chosen by sha1(0|filename), no human labels (teacher-only). Per image 256 anchors: 128 top by teacher max-prob, 64 top by student max-prob not already chosen, 64 uniformly random from the rest. Cached once: E (fp16), teacher logits (fp16) for the original view and for the horizontally flipped view (mirrored anchor index, exact on the grid). Disjoint from LVIS minival (COCO val2017).
- **Eval protocol (frozen from P1/P8):** LVIS v1 minival = 4809 images; order = `numpy.random.default_rng(0).permutation(sorted ids)`; **tune = positions 0-999, test = positions 1000-1999**; Fixed AP (YOLOE `eval_fixed_ap` semantics, `eval_dets.py` of the v7 study), max_det 1000 (primary, matches the 24.05), multi-label NMS conf 0.001, top-30000 candidates, IoU 0.7; APr/APc/APf = LVIS frequency groups. Dets are filtered in the kernel by the protocol's own (image, category) rule after the per-image/per-category truncation, so the saved files are small.
- **Arms** (all share data, adapter, steps, optimiser; hyperparameters fixed below):
| ID | Arm | Role |
|---|---|---|
| A0 | frozen student, no training | no-KD baseline |
| A2 | per-group affine logit calibration (a_g, b_g, 6 params) fitted with the plain-KD loss | strong cheap baseline: is anything beyond group calibration needed |
| A3 | plain KD: soft-label BCE(p_student, q), uniform weights, summed over classes, mean over anchors | reference for every gain |
| A4 | A3 with static group weights (rare 4, common 2, frequent 1; rescaled to class-mean 1) | group-aware |
| A5 | LTKD-style: softmax cross-group + within-group KL (batch rebalanced) + A3 anchor term | comparator (re-implemented from notes, not a verified copy) |
| A6 | VA-GKD-style: A3 with per-(anchor, group) scale lam/(p_G + gamma*std_batch(p_G) + eps), lam 1.5, gamma 2, eps 1e-6, row-mean 1 | the owner's estimator, ported to sigmoid |
| A7 | A4 x TTA-disagreement weight w = max(1/(1+4 var/(q^2+0.01)), 0.2), var = (q - q_flip)^2, group-mean rescaled to 1, original-view target | variance-aware group KD, second estimator |
  Group-aware family G = {A4, A6, A7}. Loss code is the CPU-tested maths of `notebooks/kaggle/p2_pilot/run.py` (copied into `scripts/p2/p2lib.py`, tested in `tests/test_p2_reduced.py`).
- **Hyperparameters (fixed before data):** AdamW wd 1e-2, 5 epochs over the 1.28M cached anchors, batch 4096 anchors, cosine with 5% warm-up, FP32. Single allowed tuning: learning rate in {5e-4, 2e-3, 8e-3} chosen by A3 (seed 0) **tune AP**, then used for all arms. No other tuning; no test-set number is used for any choice.
- **Seeds:** 0, 1, 2 for every trained arm (init of D, data order). A0 is deterministic.
- **Statistics:** paired image bootstrap, B=500, seed 0, same resample for every arm (percentile 95% CI); an arm's AP in a resample is the mean over its 3 seeds. Seed spread (SD across seeds) is reported next to each point estimate; a gain also needs the same sign in all 3 seeds to be called consistent. Because three group-aware arms are compared with A3, a claim of "supported" uses the Bonferroni 98.3% CI; the kill rule uses the 95% CI (the less conservative direction for continuing).

## 3. Hypotheses
- H-A (primary): for some G in {A4, A6, A7}, dAPr(G - A3) > 0 on tune, CI excluding 0, dAP >= -0.3, same sign in 3 seeds.
- H-B: plain KD helps at all: dAP(A3 - A0) >= +0.3 on tune.
- H-C: A3 >= A2 (the adapter does more than group calibration).
- H-D (exploratory): A7 > A6 on APr.
- H-E (headroom): teacher L - student S >= +1.0 AP overall on tune; APr gap reported.

## 4. Gates and kill rules (decided now)
- **V1 pipeline reproduction (before any training):** YOLO-World S v2 through the kernel pipeline on the full 4809 minival must give AP 24.05 +/- 0.15 and APr 17.69 +/- 0.25 at max_det 1000 (reference: `results/ovd_int8_v7_full_minival_summary.json`, FP32 AP 24.0483, APr 17.6877, APc 22.1491, APf 26.8774). Failure: debug the pipeline, no training.
- **KR1 nothing to distil:** teacher L AP minus student S AP on the tune images < +1.0 -> stop; report null "no headroom".
- **KR2 group gain:** after all tune evaluations, stop if for EVERY G in {A4, A6, A7} the 95% CI of dAPr(G - A3) includes 0 AND dAP(G - A3) < 0.3. A stopped line is reported as a null result; the test split is evaluated once for the frozen arms so the null is shown on held-out images, but it cannot revive the line.
- **V3 absorbability:** if dAP(A3 - A0) on tune < +0.3, the adapter cannot absorb teacher information at this budget; the group question is then reported as inconclusive (not as evidence against the idea), and KR2 is applied as written.
- **Test discipline:** test AP is computed once, after the tune verdict is written into section 8 of this file, for the frozen arms only. No arm, hyperparameter or code change after that.

## 5. Budget and compute
Free Kaggle GPU only, one session at a time, no paid compute. Quota read on 2026-10-31 (`kaggle quota`): GPU 30.00 h remaining of 30.00 h, resets 2026-11-07. Plan: G1 gate + smoke <= 0.6 h; G2 main (cache, lr sweep, 19 arm-seeds, eval-forward, in-session tune AP) <= 2.0 h; reserve 1.4 h for one retry. Hard cap 4.0 h total; stop and report if exceeded. Evaluation bootstrap and test scoring run on the Mac CPU, not on GPU quota. Session checkpoints: results JSON and filtered dets written incrementally to /kaggle/working.

## 6. Licence handling
ultralytics / YOLO-World code and weights are AGPL-3.0. They are imported only inside `scripts/p2/` and `notebooks/kaggle/p2_reduced/` (measurement and research scripts); nothing under `src/` imports them or the adapter weights; no checkpoints, adapters or teacher outputs are committed or released. Whether student parameters trained on AGPL-teacher logits inherit the licence is legally unsettled; this pilot is research-only and a closed release would need a permissive teacher. COCO train2017 images are Flickr per-image licences (research use). The training data of the ultralytics worldv2 checkpoints was not verified by us, so overlap with LVIS minival categories/images is not excluded (the same caveat applies to the 24.05 baseline).

## 7. Prior-art check (2026-10-31; OpenAlex x5 queries, Crossref x1, scripts/gscholar.sh x2 (returned no usable rows), arXiv API returned no rows, i.e. not a complete search)
No work found that distils a larger open-vocabulary detector into a small one with frequency-group (rare/common/frequent) or variance-aware weighting evaluated on LVIS APr. Closest, none the same claim: SKDF (open-vocabulary knowledge into open-world detector, TPAMI 2025, doi 10.1109/tpami.2025.3600435); Object-Aware Distillation Pyramid (CVPR 2023, 10.1109/cvpr52729.2023.01076); Head-Tail-Aware KL for spiking networks (IJCNN 2025, classification); MDCS / long-tailed recognition distillation (ICCV 2023); FRACAL fractal calibration for long-tailed detection (CVPR 2025, training-free); Rectify the Regression Bias in Long-Tailed Detection (ECCV 2024). VA-GKD and LTKD are classification methods (see `docs/research/verification/own-papers.md`). Absence of a hit is not proof; the P0/P2 claim stays narrowed to detector transfer + estimator comparison.

## 8. Results
(appended after the run; every number from `results/p2/reduced_*.json`)

### Amendment 1 (2026-10-31, after run 1 tune results; written before any test scoring and before run 2)
Gates: V1 PASS (S v2 on 4809 minival, max_det 1000: AP 24.049 / APr 17.688 / APc 22.149 / APf 26.879 vs reference 24.048 / 17.688 / 22.149 / 26.877), KR1 PASS (tune: teacher L 41.03 AP / 37.47 APr vs student S 30.58 / 21.11; gap +10.45 AP, +16.36 APr). Source `results/p2/reduced_gate.json`.
Run 1 (GPU 0.56 h; `results/p2/reduced_run1_tune.json`, bootstrap B=200 for this record): **V3 FAILED**. Plain KD (A3) is 10.55 AP BELOW the frozen student on tune (CI [-11.92, -9.34]; APr -8.55); every trained arm sits at about 20 AP (A3 20.03, A4 20.04, A5 20.51, A6 20.37, A7 20.68) versus A0 30.58 and A2 30.58 (6-parameter calibration, unharmed). The lr sweep (5e-4 / 2e-3 / 8e-3) gave 19.9 / 19.7 / 19.6 AP, so it is not a learning-rate effect. Differences among the collapsed arms (A7-A3 +0.65 AP, APr +0.16 CI [-0.25, 0.72]) are differences between broken models and are NOT evidence about group-aware KD. KR2 as written does not fire (A7 dAP > 0.3) but is void because V3 failed.
Diagnosis (hypothesis, to be checked by run 2): the cached anchor sample is not representative of the 8400 anchors scored at test time (half teacher-top, a quarter student-top, a quarter random), so per-class parameters (Delta_c, beta_c) learn a score offset for an enriched positive rate and push up scores at unseen background anchors; the 6-parameter A2 cannot, which matches. Second hypothesis: matching the teacher's score at the same anchor is inconsistent with the frozen student's box at that anchor.
Run 2 changes (decided now, a single retry; everything else, arms and hyperparameters, unchanged):
1. Composition 96 teacher-top / 32 student-top / 128 random anchors per image; stratified inverse-inclusion-probability row weights (teacher-top and student-top rows weight 1, random rows weight (8400-128)/128 = 64.6), batch loss self-normalised, so the loss estimates the population loss over all anchors.
2. Diagnostic arm (not pre-registered as an arm, tune only, reported as diagnostic): A3 with the rank-32 visual residual only (no per-class Delta_c, beta_c), same data and lr.
3. The lr sweep is repeated under the new loss with the same rule (A3 seed 0 tune AP).
Run-1 test detections exist and are never scored. Rule for run 2: V3 and KR2 as in section 4; if V3 fails again, the result is reported as "logit KD at matched anchors into a frozen-box student does not transfer; group question inconclusive" and no third run is made (budget decision: GPU used so far 1.17 h of the 4.0 h cap).

### Run 2, tune verdict (2026-10-31; `results/p2/reduced_run2_tune.json`; AP x100, Fixed AP max_det 1000, tune = 1000 images, paired bootstrap B=500, 95% CI; GPU 0.60 h, cumulative 1.77 h of 4.0 h; written BEFORE any test scoring)
| arm | AP | APr | APc | APf |
|---|---|---|---|---|
| A0 frozen student | 30.58 | 21.11 | 31.83 | 30.65 |
| A2 group calibration (3 seeds, sd 0) | 30.64 | 20.73 | 31.12 | 31.01 |
| A3 plain KD (sd 0.08 / 0.39 AP / APr) | 27.27 | 17.68 | 29.46 | 27.00 |
| A4 static group KD | 27.28 | 17.51 | 29.39 | 27.05 |
| A5 LTKD-style | 25.32 | 13.30 | 25.23 | 26.02 |
| A6 VA-GKD-style | 27.38 | 17.30 | 29.13 | 27.31 |
| A7 TTA-variance group KD | 27.35 | 16.80 | 29.54 | 27.13 |
| diagnostic: A3, visual residual only (1 seed) | 28.25 | 18.91 | 28.79 | 28.57 |
Teacher L 41.03 AP / 37.47 APr (gate). lr sweep (A3 seed 0): 5e-4 27.38, 2e-3 26.76, 8e-3 26.60 AP, so lr 5e-4 was used.
Paired contrasts (diff, 95% CI): A3-A0 AP -3.31 [-4.29, -2.45], APr -3.42 [-13.40, 4.20]. A4-A3 APr -0.18 [-1.00, 0.00], AP +0.01 [-0.10, 0.05]. A6-A3 APr -0.38 [-3.00, 0.31], AP +0.12 [-0.04, 0.32]. A7-A3 APr -0.88 [-3.41, 1.52], AP +0.08 [-0.05, 0.24]. A7-A6 APr -0.50 [-3.64, 3.60]. A5-A3 AP -1.94 [-2.53, -1.10]. Diagnostic residual-only minus A3: AP +0.98 [0.32, 1.73].
Decisions: V1 pass; KR1 pass (teacher +10.45 AP); **V3 FAIL again** (A3-A0 = -3.31 AP, CI excludes 0 on the wrong side; plain KD makes the student worse); **KR2 fires**: for A4, A6 and A7 the APr CI against A3 includes 0 and dAP < 0.3 (+0.01, +0.12, +0.08). H-A not supported; H-B false; H-C false (A3 < A2); H-D no difference. Per the Amendment 1 rule, no third run.
Reading: run 2 recovered most of run 1's collapse (-10.6 to -3.3 AP) but not all, and the residual-only diagnostic (-2.3 AP vs A0) shows the per-class parameters are not the only cause. The most likely remaining cause (untested) is the first-listed second hypothesis: distilling the teacher's score at the same anchor into a student whose boxes are frozen and differ from the teacher's, so matched-anchor teacher scores are the wrong target for the student's own detections. The group-aware weights change nothing detectable relative to plain KD in either run, so on this setup there is nothing for them to improve. This is a null result for the claim at the pilot scale and an inconclusive one for the idea in general (distillation itself did not work here).

### Run 2, test split (scored once, after the tune verdict above; `results/p2/reduced_run2_test.json`; 1000 images, B=500)
AP / APr / APc / APf: A0 32.52 / 24.10 / 32.73 / 32.82; A2 32.62 / 20.98 / 32.57 / 33.15; A3 29.39 / 17.72 / 28.41 / 30.25; A4 29.41 / 17.72 / 28.53 / 30.24; A5 27.51 / 20.00 / 25.53 / 28.54; A6 29.36 / 17.72 / 28.47 / 30.19; A7 29.73 / 17.72 / 29.16 / 30.47.
Contrasts (diff, 95% CI): A3-A0 AP -3.13 [-4.12, -2.47] (APr -6.38 [-19.08, 0.63]); A4-A3 AP +0.02 [-0.07, 0.06]; A6-A3 AP -0.03 [-0.15, 0.20]; A7-A3 AP +0.34 [0.20, 0.54]; A7-A6 AP +0.37 [0.14, 0.56]; APr difference among A3/A4/A6/A7 is exactly 0.00 with a degenerate CI [0, 0] (the same rare categories decide APr in all four arms; the split has few rare instances, so APr cannot separate the arms).
Held-out reading: same as tune. Plain KD is 3.1 AP below the frozen student (V3 fails on test too); no group-aware arm moves APr relative to plain KD (APr identical, CI [0, 0]); A7 gains +0.34 AP over A3 (CI excludes 0), which is the only positive group-aware effect found, it sits on a degraded base (A7 is still 2.8 AP below A0), and it is not an APr effect, so it does not rescue the claim. A2 (group calibration only) is +0.10 AP and loses 3.1 APr versus A0.
Final verdict: pre-registered kill rule KR2 fired on tune; the claim "group-aware KD beats plain KD on APr" is NOT supported; the idea is untested in the regime that matters because plain logit KD into this frozen-box student does not help (V3). Untested next steps, if ever pursued: distil at teacher-matched anchors with a trainable box head, or distil into classification embeddings of cropped regions; both leave the frozen-student design.
Resources: GPU 1.77 h of 4.0 h cap (g1 0.61, g2 0.56, g3 0.60; quota 28.23 h left of 30 at 2026-10-31, resets 2026-11-07); no paid compute. Raw detections stay in the scratchpad (not committed).
