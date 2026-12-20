# LLMCV feature-route pilot: does the detector's own neck feature at a box carry a verification signal? (Mac CPU/MPS)

Started 2026-10-28. Tests the NOVEL core of `docs/phases/llmcv-design.md` (RoI tokens from the detector's own PAN neck, no pixel re-encoding) with small heads, without any language model and without GPU quota. The pixel-route comparators are in `docs/phases/llmcv-pilot.md`.

## 1. Pre-registration (written 2026-10-28 BEFORE any head was trained or evaluated; do not edit, add dated sections below)

### Question
For a detection of YOLO-World S v2 on LVIS minival, can a small head that reads (a) RoIAlign of the P3/P4/P5 neck outputs at the box, (b) the contrastive-branch embedding at the originating cell, (c) box geometry and the detector's own scores, predict whether the detection is correct better than the detector score, and how close does it come to a crop re-scorer (SigLIP-B/16, CLIP B/32) that re-encodes pixels?

### Data
- Detector: `yolov8s-worldv2.pt`, 1203 LVIS names, imgsz 640 rect, conf 0.001, NMS IoU 0.7 multi-label, top-100 (ultralytics only in `scripts/llmcv/`, measurement only).
- Train split: 3000 LVIS-train images = 1000 rare-positive (P4 stratum 1) + 2000 uniform random (stratum 0) from the cached P4 shift run. Heads are trained and early-stopped here (20% of the train IMAGES held out for early stopping). Evaluation images are never used for any choice.
- Test split: LVIS minival (4809 images; as many as extracted before the time limit; the image order was randomised so a partial run is a random subset).
- Saved detections: all labelled (P4 protocol rule, LVIS federated labels) rare- and common-predicted detections, plus at most 6 random labelled frequent-predicted detections per image. Group = LVIS frequency of the PREDICTED class. Target = "detection is correct" (greedy IoU>=0.5 match to a GT of the predicted class).
- Teachers (same prompt and 15% context crop rule as the pilot): SigLIP-B/16-224 raw logit and list-softmax over the detector's overlapping-detection candidate list (<=4), CLIP B/32 likewise.

### Heads (inputs: roi = mean of the 2x2 pooled RoIAlign tokens (896-d), cell embedding (512-d), geometry+score block (16-d))
- logistic regression and 2-layer MLP (256) on flat features; tiny transformer on 6 tokens (4 RoI quadrants, 1 cell, 1 geometry; d=128, 2 layers, 4 heads, ~0.5M params).
- Targets: GT correctness (BCE), distillation of the standardised SigLIP raw logit (smooth-L1), or both (multi-task). Weights: rare/common/frequent get equal total weight. 3 seeds; the reported score is the mean over seeds (an ensemble; single-seed range also reported).
- Fixed in advance, no search on test: AdamW, wd 1e-2, lr 3e-3 / 1e-3 / 5e-4 (logreg/MLP/token), 40 epochs max, early stopping on held-out TRAIN images.
- Ablations: input blocks (roi only, cell only, geometry+score only, all), and the same heads with the detector score removed from the inputs (does it learn more than the score?).

### Metrics
AUROC and precision of the answered set at escalation budgets e in {0.3, 0.5, 0.7} (answer the top 1-e by score), per predicted-class group, 95% percentile CIs from an image-level bootstrap (1000 resamples; paired for differences). Fusion = mean percentile rank of detector score and head score (as in the pilot).

### Criteria (fixed now)
- **F1 (the feature route has signal)**: on rare detections the best feature head's AUROC exceeds the detector score's, paired image-bootstrap 95% CI of the difference above 0, with >= 100 rare detections of each class (correct/wrong) not required but n reported. If F1 fails: "detector features are insufficient for rare classes; use pixels" (design section 6.5 fallback).
- **F2 (pixel parity)**: best feature head within 0.05 AUROC of the better of SigLIP raw / CLIP raw on rare (CI of the difference includes -0.05 or above). Informational on how much a pixel route still adds.
- **F3 (design criterion S-P5-1, literal)**: head precision at e=0.5 on rare >= CLIP list re-scoring + 3 points with CI of the difference excluding 0, on >= 150 rare detections. The design applies this to the full LM verifier; a trivial head failing it does not falsify an LM, but a head that passes it makes the LM unnecessary.
- **F4 (frequent safety)**: on frequent, rank-fusion of detector and head must not be worse than the detector alone by more than 0.01 AUROC.
- **F5 (cost)**: head latency per region on Mac CPU (batch 1) below 1 ms and analytic FLOPs per region reported; compared with the measured crop re-scoring latencies (CLIP 36 ms, SigLIP 70 ms, Mac CPU). Phone latency is not measured: an analytic FLOP count plus a stated assumed throughput is the only estimate.
- Decision rule for "worth training an LM verifier on these tokens": F1 passes AND the head is below the teacher (F2 fails, or F3 not passed) so there is a gap an LM with class-list context could plausibly close; if F1 fails the feature route is dead for this detector; if the head already reaches the teacher, an LM adds cost, not accuracy.

### Deviations from the design, stated up front
- The design's "cell token" is the cls-branch tower feature; here it is the 512-d contrastive-branch embedding (cv3 output) at the originating anchor, the vector the detector's own class logits are computed from.
- RoIAlign is 4x4 per level then pooled to 2x2 (4 tokens) for the transformer; no C2f adapter, no context tokens in the heads (P5 2x2 context was saved, not used), no class tokens, no LM, no INT8 features (S-P5-2 untested), no box-refinement head.
- Train-image exposure of YOLO-World to COCO train images is unaudited (P4 risk): the train-vs-minival detector AUROC is reported as a check.

## 2. Results (2026-10-28; Mac CPU extraction + MPS teachers, heads on CPU; `results/llmcv/feat_results.json`, code `src/llmcv/featverify.py`, `scripts/llmcv/feat_{prep,extract,teacher,eval}.py`, tests `tests/test_featverify.py`)

### Data actually obtained (pre-registered design, run as written)
| split | images | labelled dets rare / common / frequent | correct rare / common / frequent |
|---|---|---|---|
| train (heads fit; 80% of images) | 3000 selected (1000 rare-positive + 2000 random; ~2400 had labelled dets) | 959 / 1139 / 9794 (all train incl. 20% early-stop images) | 324 / 301 / 5877 |
| test = LVIS minival (all 4809 images extracted) | 4809 | 661 / 1938 / 20429 | **26** / 471 / 11901 |
Important: only **26 correct rare detections** exist in minival under the protocol rule (4% of 661), versus 34% correct among rare detections in the rare-enriched train subset. The train-to-test base rate shift is large; AUROC is rate-free but precision at budget is not informative (all rare precisions are 0.05-0.13 vs base rate 0.04). Frequent-group test detections are a random capped subset (6 per image). Detector AUROC on rare: train 0.68, test 0.78 (no sign that train images are easier for the detector, as far as this check goes). Teacher scores reproduce the pilot exactly on shared detections (corr 1.0).
The coordinator offered one Kaggle GPU kernel for more data; not used: local extraction finished (about 2.5 h) and all of minival was covered, so the binding limit is the number of correct rare detections in minival (26), which no extra compute changes; only the train set (959 rare dets) would grow.

### Rare-predicted detections, AUROC for "detection correct" (95% image-bootstrap CI), test n=661
| method | rare AUROC | common | frequent | rare precision at e=0.5 (answer 50%) |
|---|---|---|---|---|
| detector score | 0.778 [0.70, 0.85] | 0.757 | 0.806 | 0.073 |
| SigLIP crop raw (teacher) | 0.962 [0.92, 0.99] | 0.883 | 0.628 | 0.076 |
| CLIP crop raw | 0.898 [0.83, 0.96] | 0.804 | 0.596 | 0.076 |
| CLIP crop list | 0.724 [0.64, 0.80] | 0.742 | 0.543 | 0.064 |
| logistic head, GT target (**pre-registered selection**, best held-out-train rare AUROC 0.71) | 0.754 [0.66, 0.83] | 0.730 | 0.788 | 0.067 |
| MLP head, GT | 0.775 [0.69, 0.86] | 0.729 | 0.798 | 0.073 |
| 6-token transformer, GT (post-hoc pick, not the selected head) | 0.834 [0.76, 0.90] | 0.770 | 0.819 | 0.076 |
| 6-token transformer, multitask GT+KD (GT output) | 0.829 [0.75, 0.90] | 0.761 | 0.809 | 0.076 |
| distilled heads (KD target = SigLIP raw), best: transformer multitask KD output | 0.723 [0.61, 0.83] | 0.691 | 0.676 | 0.061 |
| rank fusion detector + transformer(GT) | 0.822 [0.75, 0.89] | 0.786 | 0.826 | 0.076 |
| rank fusion detector + SigLIP raw | 0.963 | 0.893 | 0.781 | 0.079 |
Seeds (3, ensemble reported): transformer GT rare AUROC per seed 0.82/0.82/0.81; KD heads 0.60-0.73 (unstable). Latency: logistic 5.7 kFLOP, 2.9k params, 0.004 ms; MLP 0.86 MFLOP, 0.43M params, 0.02 ms; transformer 4.3 MFLOP, 0.47M params, 0.20 ms (Mac CPU, batch 1, 1 thread, head only, excluding RoIAlign). Teacher crop re-scoring on the same Mac (MPS, batch 1): SigLIP 24 ms, CLIP 17 ms (CPU, pilot: 70 / 36 ms). Phone: not measured; at an ASSUMED effective 5-10 GFLOP/s the transformer head would be under 1 ms (an estimate from FLOPs, no device run). Precision-at-budget CIs overlap everywhere; the only separations are in AUROC.
Ablation (MLP, GT target, rare AUROC): all inputs 0.775; without score-derived inputs 0.756; geometry+score only 0.798 (!); cell embedding only 0.755; RoI features only 0.720. Rare-class AUROC of the image features alone is below the detector's own score-and-geometry block.

### Against the pre-registered criteria
| criterion | result |
|---|---|
| F1 feature head beats detector on rare, paired CI > 0 | **FAIL** for the pre-registered head (logistic: -0.025 [-0.108, +0.057]). Post-hoc best (transformer GT): +0.055 [-0.002, +0.124], also not clear of 0; fusion with detector +0.044 [+0.010, +0.086] is the only positive interval (small, post-hoc) |
| F2 within 0.05 AUROC of the better crop teacher | **FAIL**: transformer vs SigLIP raw -0.127 [-0.215, -0.044]; vs CLIP raw -0.064 [-0.160, +0.031] (CLIP gap not excluded) |
| F3 precision at e=0.5 >= CLIP list + 3 points, CI excluding 0 | **FAIL** (+0.002 [-0.016, +0.022]; base rate 4%, 26 positives) |
| F4 frequent not hurt by fusion | pass (+0.018 [+0.014, +0.021] AUROC vs detector) |
| F5 cost | pass (head 0.004-0.2 ms vs 17-70 ms crop scoring) |
Decision rule: F1 fails, so by the pre-registration the detector-feature route does not show a rare-class verification signal beyond the detector's own score at this scale, and distillation from SigLIP (the point of the design) lost most of the teacher signal (best KD head 0.72 vs teacher 0.96).

### Reading and limits
- Honest verdict: for YOLO-World S v2, the RoIAlign + cell embedding features read by small heads trained on about 1000 rare detections do NOT reproduce the pixel-route signal. Most of what the heads learn is geometry/score information the detector already exposes. Reading these tokens with a language model is unlikely to recover what the features do not contain; the evidence supports "use pixels (or a crop-level contrastive re-scorer) for rare classes", with the cheap feature head at best a small booster in fusion.
- What this does not rule out: a larger or better-aligned head (e.g. the C2f adapter, more rare training data, 12k+ train images), features from a different detector, or an LM that also gets class-name tokens; the transformer head was the only one trending above the detector (post-hoc, CI touches 0). A fair LM test needs more rare supervision than 959 train detections and cannot be decided with 26 positive test cases.
- Single detector, 26 positive rare test detections, train/test base rate mismatch (rare-enriched train), federated labels (labelled detections only), no INT8 features (S-P5-2 untested), no phone timing, heads selected by held-out-train rare AUROC (logistic won on val while the transformer won on test: the validation rare set is also small, 239 detections, 94 correct).
- Teacher dependence: SigLIP/CLIP web data may include LVIS/COCO images (unaudited, as in the pilot).

## 3. Stored-feature schema (not in git; `/tmp/featwork/feat_{val,train}_{k}.npz`, 5.0 GB incl. images; teacher scores in `teach_*.npz` row-aligned)
Per saved detection (N rows per shard): `img` int64 LVIS image id; `ctx_i` index into `ctx`; `box` xyxy original-image px; `boxlb` xyxy letterboxed (640-rect) px; `cls` int16 LVIS class index (sorted by category id); `score` float32; `correct` bool; `true` int16 class of best-IoU GT of any class (-1 none); `freq` int8 (0 rare, 1 common, 2 frequent, of the predicted class); `lvl` int8 / `cell` int16 (row, col) originating anchor; `top_c`,`top_s` top-5 classes and sigmoid scores at that cell; `cands` int16 [N,4] candidate classes (pred first, -1 pad); `hw` int16 (orig h, w, letterbox h, w); `roi` float16 [N,16,896] RoIAlign 4x4 (row-major bins) of P3|P4|P5 neck outputs (128+256+512 channels concatenated); `cellemb` float16 [N,512] contrastive-branch embedding at the cell; `ctx` float16 [n_img,4,512] P5 pooled 2x2 per image. Teacher file: `siglip_raw`, `siglip_list`, `clip_raw`, `clip_list`. Rebuild: `feat_prep.py` -> `feat_extract.py` (val, train) -> `feat_teacher.py` -> `feat_eval.py` (header comments give commands; ultralytics, transformers, sentencepiece installed ad hoc).
