# LLMCV frozen-feature head pilot: does a trained head re-classify rare detections better than zero-shot SigLIP? (Kaggle T4, <= 3 GPU h)

Started 2026-10-31. Follows `docs/phases/llmcv-pilot.md` (CPU pilot, pixel route) and `docs/phases/llmcv-feature-pilot.md` (detector-feature heads, F1 fail). Owner approved free Kaggle GPU for this pilot (budget <= 3 GPU h total, no paid compute, nothing downloaded beyond what is listed below).

## 1. Pre-registration (written and committed 2026-10-31 BEFORE any embedding was extracted, any head trained, or any test number computed; do not edit, add dated sections below)

### Question
For rare-predicted YOLO-World S v2 detections on LVIS minival, does a small head trained on LVIS-train detections on top of frozen features (SigLIP-B/16 crop embedding, optionally the detector's stored region features) rank correct above wrong detections better than the zero-shot SigLIP crop score (raw image-text logit of the predicted class), which in the earlier pilots reached rare AUROC 0.93 (235-image CPU pilot) and 0.962 (full minival)? Reference baselines already measured: detector score 0.67 / 0.778, SmolVLM-256M 0.56 (CPU pilot, chance).

### Data (reuse of the stored detections of the feature pilot; no new detector run)
- Detections: YOLO-World S v2 (AGPL; used only in the earlier scripts, nothing from it in `src/`), 1203 LVIS names, labelled by the P4 protocol rule (correct / wrong; unlabelled dropped), "correct" = greedy IoU >= 0.5 match to a GT of the predicted class. Group = LVIS frequency of the predicted class. Stored detections and region features: `/tmp/featwork` (not in git), schema in `llmcv-feature-pilot.md` section 3.
- Train: the 3000 LVIS-train images of the feature pilot (1000 rare-positive + 2000 random), all labelled detections (rare 959, common 1139, frequent 9794). 20% of train IMAGES (seed 0) are held out for early stopping and head selection. Minival is never used for any choice.
- Test: LVIS minival, all 4809 images, saved labelled detections (rare 661 of which **26 correct**, common 1938, frequent 20429). The test split is scored ONCE, after head selection is written to `results/llmcv/frozen_head_selection.json` and committed.
- New computation on the Kaggle T4 (this pilot's only GPU step): SigLIP-B/16-224 (`google/siglip-base-patch16-224`) L2-normalised image embedding of the same crop (box + 15% context, min 16 px, `crop_box`) of every stored detection, plus the 1203 text embeddings of `a photo of a {name}.`. Images come from the attached COCO-2017 Kaggle dataset (LVIS images are COCO images); the stored detections (ids, boxes, classes only, no credentials) go up as one small private dataset. Sanity check: the in-kernel zero-shot raw logit must correlate >= 0.99 with the stored `siglip_raw`; otherwise the run is invalid and is fixed, not reported.

### Compared scorers (all target "detection is correct")
- **Z (baseline for the kill rule)**: zero-shot SigLIP crop raw logit of the predicted class.
- D: detector score. Z+D: mean percentile rank of Z and D (as in the pilots).
- **H1 calibrated fusion**: logistic regression on [Z, logit(detector score), log box area fraction, log aspect]. Isolates what a learned recalibration alone gives.
- **H2 embedding head**: logit = linear([Z, logit score, log area, log aspect]) + MLP(256, dropout 0.2) on [v*t (768), v (768)] where v = crop embedding, t = text embedding of the predicted class; MLP output layer zero-initialised so training starts at H1.
- **H3**: H2 plus the stored detector region features (RoIAlign mean over the 2x2 quadrants, 896-d, and the 512-d cell embedding, standardised on train) as extra MLP inputs.
- Training for all heads: AdamW, wd 1e-2, lr 1e-3, batch 256, <= 40 epochs, early stopping (patience 6) on held-out train images, BCE on correctness, sample weights giving rare/common/frequent equal total weight, 3 seeds; reported score = mean of the 3 seed logits (ensemble). Nothing else is tuned. No search on test, no second configuration.
- **Selection rule (primary head, fixed now)**: the head among H1/H2/H3 with the highest mean held-out-train rare AUROC. Ties within 0.005: the simpler one (H1 < H2 < H3). The selected head is the one that enters the kill rule; the other two are reported as descriptive only.

### Metrics (rare group = predicted class rare; test n = 661, 26 positive)
1. **AUROC** for "detection correct", 95% percentile CI from an image-level bootstrap (1000 resamples, seed 0), and the paired difference (selected head minus Z) over the same resamples.
2. **Gate-level silent error at fixed autonomy** (rare group). Autonomy a = share of the correct rare detections that the verifier lets through unescalated (the P4 definition); silent error = share of rare detections that are answered AND wrong (pooled over the rare detections). For each scorer the answer threshold is set on the test scores so that autonomy equals a in {0.3, 0.5, 0.7} (an operating-curve comparison; no model choice depends on it), reported with paired image-bootstrap CIs of the difference to Z. Secondary and descriptive: the deployable variant with the threshold taken from held-out TRAIN rare detections (train correct share 34% vs 4% on test, so realised autonomy will not match the target; reported only to show the shift).
3. Descriptive, not part of the kill rule: the same AUROC for the tail group (rare + common), common, frequent; rank fusion Z+D+head; head latency per region (Mac CPU, batch 1).

### Kill rule (fixed now)
The head is **null** unless the selected head's rare AUROC minus Z's rare AUROC is **>= +0.02 AND the paired-bootstrap 95% CI of that difference excludes 0 (lower bound > 0)**. Null means: "a trained head on frozen features does not improve rare-class verification over zero-shot SigLIP crop scoring in this setup; the LLMCV verifier case rests on something other than learning a head on these features". The gate-level metric cannot rescue an AUROC null; it is reported as supporting or contradicting evidence only. If the head fails the kill rule but is non-inferior (difference >= -0.02, CI lower bound >= -0.05), that is reported as "no gain".

### Power and caveats stated up front
- Z already scores 0.962 on rare minival, so the ceiling is +0.038 AUROC, and there are 26 positive test detections: a CI that excludes 0 for a +0.02 gain is unlikely even if the head is genuinely better. A null here is weak evidence of no effect and strong evidence that this test set cannot show one; it will be reported as "null by the pre-registered rule", with the CI, not as proof of absence.
- Train is a rare-enriched subset (959 rare detections, 324 correct), 3000 images; no LVIS-train detection beyond the stored subset is added in this pilot (a larger train set would need a detector run on more train images and is a stated limitation).
- One detector, one frozen encoder, federated labels (labelled detections only), SigLIP web data may include LVIS/COCO images (unaudited), no INT8 features, no phone timing, no language model in this pilot: heads on frozen features are a necessary, not sufficient, test of an LLM verifier.
- Head training runs locally on the Mac (small; the stored detector features are 5 GB and are not uploaded); the GPU is used for crop embedding only. Budget: expected < 0.5 GPU h; hard cap 3 GPU h including any rerun.
- Deviations from this text are logged in a dated section below, never edited above.

## 2. Results (2026-10-31; test scored once; `results/llmcv/frozen_head_results.json`, selection `results/llmcv/frozen_head_selection.json`, code `scripts/llmcv/frozen_head.py`, GPU step `notebooks/kaggle/llmcv_frozen_head/`)

### Run log and deviations (none to the protocol)
- GPU: Kaggle T4, kernel `llmcv-frozen-head-emb` (Kaggle). Run 1 (875 s) embedded all train crops but crashed on test: LVIS minival ids are not all in COCO val2017 (some live in train2017), so the image lookup failed; the train embeddings were lost. Fix = look up in both folders plus threaded image loading (no protocol change). Run 2 (520 s) completed. Total about 1400 s = **0.4 GPU h** of the 3 h cap. Sanity gate passed: in-kernel zero-shot raw logit vs stored `siglip_raw` correlation 0.99999999 (train and test).
- Head training on the Mac CPU (seconds). Held-out train rare (215 dets, 72 correct) AUROC, mean of 3 seeds: H1 0.902, H2 0.890, H3 0.865 (Z alone 0.898, detector 0.649). Selected by the pre-registered rule: **H1** (calibrated logistic fusion of Z, detector score, box area, aspect); committed before test scoring.
- Test: 661 rare detections, 26 correct (same set as the feature pilot; Z reproduces 0.962).

### Rare group, AUROC (95% image-bootstrap CI) and paired difference to Z
| scorer | rare AUROC | diff to Z (paired 95% CI) |
|---|---|---|
| Z zero-shot SigLIP crop | 0.962 [0.922, 0.990] | - |
| detector score D | 0.778 [0.701, 0.851] | -0.182 [-0.266, -0.100] |
| Z+D rank fusion | 0.963 | +0.001 [-0.012, +0.017] |
| **H1 (selected)** | 0.966 [0.935, 0.987] | **+0.004 [-0.010, +0.021]** |
| H2 embedding head (descriptive) | 0.954 [0.921, 0.983] | -0.008 [-0.050, +0.037] |
| H3 + detector features (descriptive) | 0.944 [0.910, 0.972] | -0.017 [-0.062, +0.032] |
| Z+D+H1 rank fusion | 0.965 | +0.003 [-0.010, +0.019] |
Seeds, rare AUROC: H1 0.964/0.968/0.967, H2 0.951/0.947/0.949, H3 0.943/0.940/0.938. Descriptive other groups (AUROC Z / H1): tail rare+common 0.899 / 0.915, common 0.883 / 0.903, frequent 0.628 / 0.780 (detector alone 0.806 on frequent). Head latency (H1) 0.003 ms/region on Mac CPU, batch 1; H2/H3 not timed separately.

### Gate level, rare, silent error (answered and wrong, share of the 661 rare detections) at fixed autonomy a (share of the 26 correct let through)
| a | Z | H1 | H1 minus Z (paired CI) | H2 minus Z | H3 minus Z | D |
|---|---|---|---|---|---|---|
| 0.3 | 0.002 | 0.002 | -0.000 [-0.007, +0.007] | -0.000 | +0.005 | 0.065 |
| 0.5 | 0.011 | 0.009 | +0.001 [-0.014, +0.020] | +0.004 | +0.019 | 0.139 |
| 0.7 | 0.018 | 0.036 | +0.011 [-0.012, +0.031] | +0.021 | +0.044 [+0.007, +0.095] | 0.359 |
No head reduces silent error relative to Z; H3 is worse at a=0.7 (CI excludes 0). Deployable variant (threshold from held-out train rare detections): realised autonomy is off target for both (Z 0.46/0.65/0.81, H1 0.27/0.50/0.73 for a = 0.3/0.5/0.7) because the train base rate (34% correct) differs from test (4%); silent error equal or within 0.005 of Z. Pooled-detection counts are tiny (a few detections), so these rates are noise-level.

### Against the kill rule
**NULL.** Selected head H1: difference to Z = +0.004, 95% CI [-0.010, +0.021]; the rule needs >= +0.02 with the CI above 0. It is also non-inferior (>= -0.02, CI lower bound >= -0.05), so the verdict is "no gain over zero-shot", not "worse". Gate-level silent error does not contradict this.

### Reading and limits
- A head on frozen SigLIP crop embeddings (with or without the detector's region features) did not improve rare-class verification over the zero-shot SigLIP crop logit. The richer the head, the worse it did (H2, H3 below Z, as in the earlier feature pilot where distillation lost signal): with 959 rare train detections (324 correct) the 1.5k-dim embedding heads overfit, and the one head that did not (H1, four scalars) is just a recalibration of Z that adds at most +0.004.
- Weak null, as pre-registered: the ceiling above Z is 0.038 and the test has 26 correct rare detections, so the CIs (about +-0.015 for H1) cannot separate +0.02 from 0 and cannot exclude small gains. What it does exclude is a large gain (CI upper bound +0.021 for H1; +0.037 for H2, +0.032 for H3). Not shown: a larger or less rare-skewed train set (only the stored 3000 images; a detector run on more LVIS-train images was not done), other encoders, a language model, INT8 features, a phone run.
- Consequence for the LLMCV story: the verification signal that exists for rare classes is the pixel-crop contrastive score (Z, 0.96 AUROC on 26 positives), which a trained head on these features does not improve; the open case for an LLM verifier is therefore class-list context or correction (re-labelling), not better ranking of the detector's own class. Z itself is unaudited for training-data overlap with LVIS/COCO, and its rare AUROC rests on 26 positives.
- Budget used: 0.4 GPU h (of 3), free tier, no paid compute. No data download beyond COCO images already attached to earlier kernels; the LVIS negative list was not needed or downloaded.
