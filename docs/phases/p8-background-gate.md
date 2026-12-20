# P8 background / absent-class gate: training-free image-level evidence fixes for YOLO-World S v2 on LVIS (PRE-REGISTRATION)

Written 2026-10-30 BEFORE any variant was run. Edits after the first run go in a dated "Amendments" section at the end, never in place.

## Question
Ruis et al. (ICLR 2026, "Fantastic Tractor-Dogs...") report that early-fusion open-vocabulary detectors emit many absent-class (background) false positives that standard benchmarks hide, and fix this training-free for six early-fusion models (YOLO-World, a late-fusion model, was not among them per our fetched summary; see `docs/research/scholar-gap-ranking-2026-10-30.md` #3 / N1). Does a training-free, post-hoc, image-level evidence rescoring of the detector's OWN output raise LVIS Fixed AP (and not lower APr) for YOLO-World S v2 (FP32, ultralytics, 1203 prompts, imgsz 640)?

## Caveat fixed in advance (limits the possible gain)
The LVIS protocol only scores a detection of class c in image i if c is a positive or a verified-negative class of i (`LvisFast`: other detections are ignored, not FP). So absent-class FPs hurt AP only on verified-negative pairs; AP can move less than the raw FP rate suggests. For that reason a separate background-FP metric is reported (below).

## Data, splits, base detections
- Same as `docs/phases/p8-decode-levers.md`: LVIS minival, seed-0 order (`img_order.json`), **tune = positions 0-999, test = positions 1000-1999**, same cached pre-NMS candidates and the same post-NMS pools (per-class NMS IoU 0.7, thr 0.001, top-1000 pool, `decwork/pools/{tune,test}_0.7_cls.npz`). Evaluator `llmcv.cascade.LvisFast` (Fixed AP, no per-image cap beyond the budget). Mac CPU only.
- Budgets: max_det **300 and 1000**. Baseline = original scores, plain top-B (same numbers as the decode-levers `plain` rows).
- Image-level evidence, from the detector's own scores only (no GT, no other model): `m_c(i)` = score of the best pool detection of class c in image i; classes with no pool detection get the image's minimum pool score (the pool is the top 1000 post-NMS detections, so this is an upper bound for them). `L_c = logit(m_c)`, `r_c` = rank of class c among the 1203 classes by `L_c` in image i (1 = best).
- A variant changes the score of every detection of (i, c) by a factor that depends only on image-level evidence, so within-(image, class) order and NMS are untouched. The AP uses the new score; the budget keeps the top-B pool detections by the new score.

## Variants (3 only; all parameters fitted on tune only)
- **V1 rank gate (presence gate from rank).** score' = score * (1 if r_c <= R else lam). R in {5, 10, 20, 40, 80, 160}, lam in {0.5, 0.2, 0.05}. (18 configs)
- **V2 vocabulary softmax with class-prior de-biasing.** `z_c = L_c - beta * mu_c`, where `mu_c` = mean of L_c over the TUNE images minus its grand mean (class prior / hubness of the text embedding, estimated unsupervised from the detector's scores; the same `mu` is used on test, so no test statistic enters), `q_c = softmax_c(z / T)` over the 1203 classes, score' = score * q_c^gamma. beta in {0, 1}, T in {0.5, 1, 2}, gamma in {0.1, 0.25, 0.5, 1}. (24 configs) The 1203 text-embedding geometry is used only through this score-derived prior (no explicit embedding neighbours; that would be a further variant and is not run).
- **V3 presence-guarded rare boost.** key = logit(score) + b if (class is LVIS-rare and m_c >= tau and r_c <= 20), else logit(score); score' = sigmoid(key). b in {0.5, 1, 2}, tau in {0.05, 0.1, 0.2, 0.3}. (12 configs) Earlier unguarded rare boosts lost 1.6-6.9 AP at B<=300 (p8-decode-levers, post-hoc); the guard is the new element.
- Frequency labels (rare/common/frequent) are used only by V3 and for reporting; they are LVIS metadata, not test labels.

## Selection rule (tune only, frozen before test)
Per variant, among its configs keep those whose tune APr (mean of the two budgets) is >= the baseline's; of these pick the one with highest tune AP (mean of AP@300 and AP@1000). If none qualifies, the variant is the identity (= baseline, gain 0). The best variant is the one with largest tune gain. The test split is evaluated ONCE, for the three frozen configs and the baseline, after this freeze; nothing is re-fitted after seeing test.

## Metrics
- AP, APr, APc, APf (Fixed AP, x100) at max_det 300 and 1000.
- Background-FP rate (computed from each system's own ranking, per image, then averaged): BGFP@k = share of the system's top-k detections of an image whose class has no GT box in the image (absent class; includes unlabelled-but-present objects, so an upper bound on true FPs), k in {10, 30}, at the 1000-pool; and VNEG@k = same but counting only LVIS verified-negative (image, class) pairs (unambiguous FPs). A gate should lower both.
- Uncertainty: paired bootstrap over images (200 resamples, same weights for variant and baseline), 95% percentile CI on dAP, dAPr, dBGFP. Selection bias on tune is not corrected (tune CIs are optimistic); test is the clean number. APr rests on a few dozen rare boxes per split (decode-levers: 16 rare classes, 29 boxes on test), so APr CIs are wide; stated, not corrected.

## Hypotheses and kill rule
- H1: the best variant raises tune AP by >= +0.3 (mean of AP@300 and AP@1000) with the paired 95% CI excluding 0, and tune APr does not fall.
- H2: that gain reproduces on test (point dAP >= +0.3, CI excluding 0, dAPr >= 0).
- H3: the gate lowers BGFP@10 and VNEG@10 (CI excluding 0) at equal or better AP.
- **Kill rule (on tune, decides whether the line continues):** stop if the best variant's tune gain is < +0.3 AP OR its 95% CI includes 0 OR its APr drops. A killed line is reported as a null result; test is still run once for the three frozen variants so the null is shown on held-out images, but it cannot revive the line.

## Outputs
`src/llmcv/bggate.py` (numpy), `tests/test_bggate.py`, `scripts/levers/bggate_run.py`; `results/levers/bggate_tune.json`, `bggate_test.json`, `bggate_summary.json`. No GPU, no Kaggle, no paid compute.

## Amendments
(none yet)

## Results (2026-10-30; files `results/levers/bggate_tune.json`, `bggate_test.json`; AP x100, paired bootstrap 95% CI over images, 200 resamples)
Setup facts: baseline = decode-levers `plain` (test AP@300 28.96, AP@1000 32.41; tune 27.24 / 30.49). No config of any variant beat the baseline on tune: best tune AP in the grid was 28.862 (V2) vs baseline 28.867 (mean of the two budgets). Selection (APr-non-decreasing, then best AP) froze V1 R=160 lam=0.5, V2 beta=1 T=1 gamma=0.1, V3 b=0.5 tau=0.3.

| variant | split | budget | dAP [CI] | dAPr [CI] |
|---|---|---|---|---|
| V1 rank | tune | 300 / 1000 | -0.10 [-0.34, +0.08] / -0.05 [-0.22, +0.06] | +0.53 [0.0, +2.2] / +0.24 [-0.13, +1.1] |
| V2 softmax | tune | 300 / 1000 | +0.02 [-0.08, +0.11] / -0.03 [-0.12, +0.02] | -0.04 [-0.07, 0.0] / +0.07 [-0.19, +0.73] |
| V3 boost | tune | 300 / 1000 | -0.04 [-0.07, 0.0] / 0.00 | 0.0 / 0.0 |
| V1 rank | test | 300 / 1000 | -0.04 [-0.27, +0.14] / -0.08 [-0.26, +0.04] | -2.81 [-10.0, 0.0] / -1.17 [-2.5, 0.0] |
| V2 softmax | test | 300 / 1000 | -0.02 [-0.27, +0.17] / -0.04 [-0.14, +0.05] | -2.81 [-10.0, 0.0] / -0.47 [-0.95, 0.0] |
| V3 boost | test | 300 / 1000 | -0.04 [-0.11, -0.01] / 0.00 | 0.0 / 0.0 |

Background FP (test, 1000-pool, % of an image's top-k detections; base -> variant): absent class @10 84.40 -> V2 83.86 (d -0.71 [-0.71, -0.35] points), V1 unchanged, V3 85.03; verified-negative @10 0.28 for all (V2 0.29). So the absent-class share is ~84% at top-10 (mostly unlabelled-but-present or truly absent classes that LVIS does not score) while verified-negative FPs are ~0.3-0.5% of top-k: the protocol rarely scores the FPs the gate removes, and V2 lowers the unscored share by 0.5-0.7 points without changing AP.

**Verdict: kill rule met on tune** (best variant gain <= +0.02 AP, CI includes 0; V1 and V2 also changed tune APr within noise, V1 test APr -2.8 at B=300). Null result: training-free image-level gating/softmax/guarded boost of YOLO-World S v2's own scores gives no LVIS AP gain; this line is not a route to beat published numbers on this evidence. Limits: one detector, 1000+1000 images, pool truncated at 1000 post-NMS detections (evidence for absent classes is an upper bound), evidence only from the detector's own scores (no external CLIP/SigLIP image-level pass, no explicit text-embedding neighbour variant, not run), FP32 not INT8, APr on 16 rare classes / 29 boxes.

Prior-art note (limited, 2026-10-30): OpenAlex and Crossref title searches for the Ruis et al. paper return nothing (not indexed; Google Scholar helper returned empty), so it is known only from the abstract summary in `scholar-gap-ranking-2026-10-30.md`; no check of an image-level absent-class gate on late-fusion YOLO-World was possible beyond that. Because the result is null, no novelty claim is made.
