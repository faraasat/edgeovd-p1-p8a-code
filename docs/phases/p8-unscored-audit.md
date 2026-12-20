# P8 unscored-detection audit (pre-registration)

Written 2026-10-30 BEFORE any verifier score was joined to LVIS labels or any AP sensitivity was run. Edits after the first run go in a dated "Amendments" section at the end, never in place. Source idea: `docs/research/scout/evaluation-audit.md` C4 (kill rule there: AUROC < 0.85 on labelled strata, or spot-check disagreement > 30% on 60 crops).

## Question
Which share of YOLO-World S v2's confident detections (score >= 0.5) fall in (image, class) pairs that LVIS does not score, and of those, how many look correct to an external verifier? What would LVIS AP be if verifier-positive unscored detections counted? The last number is a labelled sensitivity estimate, not ground truth.

## Data (all cached, Mac CPU, no GPU, no paid calls)
- Detections: `cascade/dets/dets_*.npz` (YOLO-World S v2 FP32, max_det 300, 4809 LVIS minival images, 1,442,700 detections). Population: all detections with score >= 0.5 (n = 9,285; 1242 rare, 2234 common, 5809 frequent by class group).
- Evaluator: `llmcv.cascade.LvisFast` (Fixed AP, no per-image cap beyond 300). Labels at IoU 0.5 from `LvisFast.labels`.
- Strata: **scored** = class is in the image's positive (has GT) or verified-negative list (`elig_keys`); within scored, TP = matched, FP = labelled and unmatched (this includes verified-negative pairs and unmatched/duplicate/mislocalised detections of a positive class); scored-but-ignored (not-exhaustive rule) is excluded from the validity check. **Unscored** = neither list.
- Counts looked at before writing this file (counts only, no verifier output): rare 1240 unscored, 1 TP, 1 FP; common 2171 unscored, 47 TP, 16 FP; frequent 3186 unscored, 2501 TP, 104 FP (of which only 22 FPs, over all groups, are verified-negative pairs). **Consequence fixed in advance: verifier validity cannot be measured on rare classes (n = 2); rare estimates are an extrapolation from pooled common+frequent and are labelled as such.**

## Verifier
- Primary: SigLIP base-patch16-224, crop with 15% context, score = image-text logit of the detector's predicted class (`vl` of `scripts/llmcv/cascade_verify.py`, prompt "a photo of a {name}."). Cached in `cascade/ver/ver_siglip_*.npz` for every detection with score >= 0.1, so the population is scored as a census (no sampling needed for this verifier). Secondary: CLIP B/32 `vl`, and `vl - lse` (softmax over 1203 names); reported as AUROC only.
- Independent proxy for the spot check: SmolVLM-256M-Instruct (generative VLM, different family and training data from SigLIP), crop + "Is there a {name} in this image? Answer yes or no.", score = logit(yes) - logit(no); verifier-positive if > 0. Its own AUROC on scored TP vs FP is reported; if < 0.65 it is called a weak proxy in the verdict (the kill test still uses it, as pre-registered). The assistant also reads the 60 crops and records visual labels (not the owner's manual check; labelled as such). Earlier pilot: SmolVLM list prompt AUROC 0.56 (`docs/phases/llmcv-pilot.md`), so a weak proxy is the expected risk.

## Design
1. **Sample (600 crops, seed 0)** for the second verifier: unscored 120 per group (rare/common/frequent) = 360; scored: all TP of rare and common (1 + 47), 72 random frequent TP, all 121 labelled FP; total 601. Used for SmolVLM and CLIP agreement, and the 60-crop spot check.
2. **Spot check (60 crops from the sample, seed 0):** 15 unscored per group (45) + 15 scored (8 TP, 7 FP, random). Disagreement = share of the 60 where SigLIP-positive (score >= tau, below) differs from SmolVLM-positive.
3. **Validity check FIRST:** pooled AUROC of SigLIP `vl` for TP vs all labelled scored FP (score >= 0.5, census), 95% CI by image bootstrap (500 resamples). Secondary: AUROC for TP vs verified-negative-pair FP only (n = 22); by group where both classes have >= 10 members.
4. **Threshold tau:** the value of `vl` at which 90% of pooled scored FP fall below it (specificity 0.90). TPR, FPR at tau from the pooled scored census.
5. **Estimate (only if valid):** for each group, q_u = share of unscored detections with `vl` >= tau. Primary estimate is the Rogan-Gladen corrected share of "probably correct": pi_u = (q_u - FPR) / (TPR - FPR), clipped to [0, 1]. Also report raw q_u. CIs: image bootstrap (500 resamples, tau, TPR, FPR re-estimated inside each resample). Caveats stated in advance: TPR/FPR measured on scored pairs may not transfer to unscored pairs, nor from frequent to rare classes (SigLIP logits are lower for rare names), so rare pi_u is conditional on that transfer; the verifier cannot see annotator intent.
6. **Verifier-adjusted AP (sensitivity, estimate):** pseudo-GT = every unscored detection with score >= 0.5 and `vl` >= tau, per (image, class) greedily deduplicated at box IoU 0.5 by detector score; added to the annotation set as GT (so recall denominators grow as well). Variant B: only that. Variant C: B plus every other unscored detection with score >= 0.5 becomes a verified-negative pair (counted FP). All 300 detections/image are evaluated unchanged. Report AP, APr, APc, APf for base/B/C and paired image-bootstrap CI (200 resamples, same weights, tau fixed at point estimate) of the differences. Note rare AP changes mostly via classes that gain their first GT.

## Kill rules (fixed now)
- K1: pooled AUROC (primary, all labelled FP) < 0.85, then stop: report validity numbers and descriptive stratum counts only; no pi_u, no adjusted AP.
- K2: SigLIP vs SmolVLM disagreement > 30% on the 60 crops, then stop likewise.
- If both pass, rare-class results are still reported as extrapolation (scored n = 2) and may not be quoted as measured.
- Null/negative outcomes reported plainly. Every number in the write-up comes from `results/levers/unscored_audit_*.json`.

## Code and outputs
`scripts/levers/unscored_audit.py` (census, validity, estimate, AP), `scripts/levers/unscored_audit_proxy.py` (sample + SmolVLM/CLIP on the 601 crops); outputs `results/levers/unscored_audit_validity.json`, `unscored_audit_proxy.json`, `unscored_audit_estimate.json` (and `unscored_audit_ap.json` if valid). Crop images and caches stay in the scratchpad, not committed.

## Prior art (to be checked, see Results section)
2609.21822 (re-annotation of COCO/VOC/Cityscapes/KITTI), 2306.09683, Gupta et al. 1908.03195 (LVIS). New-claim check via arXiv/OpenAlex/Crossref.

## Amendments (2026-10-31, before any verifier-vs-label result was seen)
- A1: SigLIP was cached only for the first 1200 images (`docs/phases/p5-cascade.md`); the remaining 3609 images were scored with the same `cascade_verify.py` at `--smin=0.5` (score >= 0.5 detections only, ~8 min Mac CPU), so the SigLIP census covers all 9,285 detections. Used only at score >= 0.5.
- A2: the assistant visual read of the 60 crops was not done: K1 and K2 both fired first.

## Results (`results/levers/unscored_audit_validity.json`, `unscored_audit_proxy.json`)
- Strata (score >= 0.5, n = 9,285): unscored 1240/2171/3186 (rare/common/frequent); scored TP 1/47/2501; scored labelled FP 1/16/104 (verified-negative FP 1/12/9, 22 total).
- **K1 met.** SigLIP `vl` AUROC, TP vs all labelled scored FP: 0.707 [0.652, 0.760] (n 2549/121); softmax variant 0.734; CLIP `vl` 0.607. Verified-negative FP only (n = 22): 0.930 [0.882, 0.970] (softmax 0.967; CLIP 0.793). By group: common 0.886 (47/16), frequent 0.673 (2501/104), rare not estimable (n = 2). The gap is plausibly because most labelled FPs are duplicate/mislocalised detections of a class that is present, which a crop-level presence verifier cannot reject; this reading is a hypothesis, not tested here. The pre-registered primary is the all-FP number, so the audit stops.
- **K2 met.** tau (pooled scored FP specificity 0.90) = 0.587. SigLIP vs SmolVLM-256M yes/no disagreement on the 60 spot-check crops: 21/60 = 35% (unscored 13/45, TP 4/8, FP 4/7). SmolVLM is itself weak (AUROC 0.666 on scored TP vs FP in the 601 sample; SigLIP 0.705 there), below the 0.65 weak-proxy line only barely; the proxy and primary verifier do not agree on what is "correct".
- Not run (kill rules): the share-correct estimate pi_u and the verifier-adjusted AP (`estimate`/`ap` modes of `scripts/levers/unscored_audit.py` are implemented but were not executed). Descriptive only: 1240/1242 rare, 2171/2234 common, 3186/5809 frequent confident detections are unscored; verifier-positive rates among unscored sampled crops (SigLIP at tau): rare 0.8%, common 4.2%, frequent 10.0%, not corrected for error rates, not a precision.
- Verdict: pilot killed by its own rule; a CLIP/SigLIP-B crop verifier does not validate on LVIS scored pairs. Rare classes cannot be validated at all (2 scored detections at score >= 0.5). A stronger verifier (large VLM) or human labels would be needed for the idea to be testable.

## Prior-art check (arXiv API 2026-10-31)
- 2609.21822 "Object Detection Benchmarks are Incomplete: The Role of Label Errors and Annotation Uncertainty" (abstract read): re-annotation of COCO, VOC, Cityscapes, KITTI; reports large increases in annotated objects (+40% COCO) and that rankings remain largely stable; human re-annotation, not LVIS, not a model verifier.
- 2306.09683 is OWLv2 "Scaling Open-Vocabulary Object Detection" (abstract read; nothing on unscored LVIS pairs found there); 1908.03195 is the LVIS dataset paper that defines the federated protocol. No paper on verifier-based auditing of LVIS-unscored detections was found in a few arXiv/OpenAlex queries (not a systematic search); `scripts/gscholar.sh` not used.
