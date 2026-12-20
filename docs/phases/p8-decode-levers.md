# P8 decode levers: zero-latency-cost decoding / post-processing for YOLO-World S v2 on LVIS (PRE-REGISTRATION)

Written 2026-10-29 BEFORE any decoding variant was run or any raw detection was cached. Edits after the first run go in a dated "Amendments" section at the end, never in place.

## Question
At no added model latency, how much do the detection budget (max_det), score threshold, NMS IoU, per-class vs class-agnostic NMS, and frequency-aware selection under a small budget change LVIS Fixed AP / APr / APc / APf for YOLO-World S v2 (FP32, ultralytics, 1203 prompts, imgsz 640)?

## Data and splits
- Images: LVIS minival (4809), order = seed-0 permutation of sorted minival ids written by `scripts/llmcv/cascade_detect.py` (`img_order.json`). **Tuning = positions 0-999, test = positions 1000-1999** (disjoint, fixed here). Everything that has a parameter (offsets, quotas, caps, best NMS config) is fitted on tuning only; test is read once per configuration, no re-fitting after seeing test.
- Raw candidates: one forward pass per image on the Mac CPU, capturing the pre-NMS prediction tensor; keep the top K=12000 (anchor, class) candidates with score > 0.001 (ultralytics itself keeps at most 30000; truncation is checked against ultralytics' own max_det-300 and 1000 output on 20 images and any mismatch is reported). All variants then run offline on this cache. ultralytics (AGPL) is imported only in `scripts/llmcv/decode_capture.py`; `src/llmcv/decode_levers.py` is numpy only.
- Evaluator: `llmcv.cascade.LvisFast` (Fixed AP, no per-image cap beyond the budget under test). Baseline = ultralytics defaults: per-class NMS IoU 0.7, score >= 0.001, plain top-k by score at the same budget.

## Settings
- Budget B in {50, 100, 200, 300, 1000} detections/img.
- Score threshold in {0.001, 0.005, 0.01, 0.02, 0.05}; NMS IoU in {0.5, 0.6, 0.7, 0.8}; NMS mode in {per-class, class-agnostic}. (Threshold is applied after NMS; for greedy NMS this is identical to applying it before.)
- Frequency-aware selection (applied to the post-NMS pool, baseline NMS 0.7 per-class, top-1000 pool). The AP uses the ORIGINAL detector score; the lever only decides which detections survive the budget:
  - `plain`: top-B by score (baseline).
  - `offset`: key = logit(score) + b_g, b_f = 0, b_r in {0, .5, 1, 1.5, 2, 3}, b_c in {0, .25, .5, 1, 1.5} (per-group score rescaling).
  - `quota`: reserve q_r% of B for the best-scoring rare-class detections and q_c% for common (q_r in {0, 5, 10, 20}, q_c in {0, 10, 20}); the rest by global top-k over what is left.
  - `classcap`: at most m detections per class are eligible in the first pass (m in {1, 2, 3, 5, 10, 20}), then the remainder fills to B by score (class-balanced top-k).
- Fitting objective on tuning: AP (all classes). One exploratory variant of `offset` maximises APr subject to tuning AP not dropping more than 0.3; it is labelled exploratory.

## Uncertainty
Paired bootstrap over test images (200 resamples, same weights for lever and baseline), 95% percentile CI on dAP and dAPr per lever vs `plain` at the same budget; number of rare classes (with GT in the test split) that improve / worsen / are unchanged (|dAP_c| < 1e-4); all of it repeated with classes having <= 2 GT boxes in the test split removed. Splits are only 1000 images: APr rests on roughly 10-15 rare classes with a few dozen boxes, so APr CIs will be wide; this is stated, not corrected.

## Hypotheses and decision rules
- H1 (budget). AP is monotone non-decreasing in B; replicating the runbook gap, AP(B=1000) - AP(B=300) on test >= +1.0 AP. Rule: reported as observed; H1 "replicated" only if the gap is >= 1.0 and the paired CI excludes 0.
- H2 (NMS). Per-class NMS at IoU 0.7 is within 0.3 AP of the tuning-selected best (IoU, mode) at every budget; class-agnostic NMS loses >= 1.0 AP at B=1000. Rule: if the tuning-selected config beats the baseline on test with paired CI lower bound > 0 at some budget, report it as a gain; otherwise null.
- H3 (threshold). At B <= 300 raising the threshold from 0.001 to 0.01 changes AP by < 0.1 (top-k already dominates); at B=1000 thresholds >= 0.01 lose AP. Observation only, no gain claim.
- H4 (frequency-aware selection; the primary claim). A fitted lever (`offset`, objective AP) improves APr at small budgets. **Primary family = `offset` vs `plain` at B in {50, 100, 200, 300}.** The claim "frequency-aware selection helps rare classes at zero latency" is SUPPORTED only if, at >= 2 of these 4 budgets, test dAPr >= +1.0 with the 95% paired CI excluding 0 AND test dAP >= -0.2, AND the result survives removal of classes with <= 2 GT boxes (dAPr point estimate still >= +0.5). If it holds at 1 budget it is "suggestive"; otherwise it is a NULL result and is reported as such. `quota`, `classcap` and the exploratory offset variant are secondary (no claim from them alone). Because four primary comparisons are made, CIs at 98.75% are also reported; the claim needs the 95% rule above and is called "fragile" if the 98.75% CI includes 0.
- H5 (cost). Zero-latency means: selection + NMS variants add <= 1 ms/img on the Mac over the baseline NMS+top-k, measured as median wall-clock over 200 test images, single-threaded numpy. This is a PROXY: phone NMS cost is unmeasured and the numpy NMS here is not the TFLite/ultralytics implementation. Threshold/IoU settings change the NMS candidate count and therefore its cost; this is reported per setting.

## Outputs
Code `src/llmcv/decode_levers.py` + `tests/test_decode_levers.py`; scripts `scripts/llmcv/decode_capture.py` (ultralytics, measurement only) and `scripts/llmcv/decode_run.py`; summaries `results/levers/decode_*.json` (small). The raw-candidate cache stays in the scratchpad and is not committed.

## Results (2026-10-30; test = positions 1000-1999; files `results/levers/decode_*.json`)
Setup facts: cache = top-12000 candidates/img (real pre-NMS median 56582, so truncation affects 97% of images); offline numpy NMS finds 99.4% (max_det 300) / 99.2% (1000) of ultralytics' own detections on 20 images (min 97%, `decode_validate.json`). Test has **16 rare classes with GT but only 29 rare boxes; only 2 rare classes have > 2 GT**, so APr and every "<= 2 GT removed" number is nearly empty. Subset AP is higher than the 4809-image AP (22.11 at 300) because of the 1000-image subset (runbook caveat).

Plain top-k, NMS 0.7 per-class, thr 0.001 (AP / APr / APc / APf):

| B | AP | APr | APc | APf |
|---|---|---|---|---|
| 50 | 21.19 | 6.25 | 17.97 | 22.98 |
| 100 | 24.35 | 7.50 | 21.68 | 26.03 |
| 200 | 27.53 | 11.30 | 26.44 | 28.63 |
| 300 | 28.96 | 19.74 | 26.98 | 30.06 |
| 1000 | 32.41 | 23.13 | 33.83 | 32.32 |

- **H1 replicated**: AP(1000) - AP(300) = +3.45 [+3.08, +4.32] (APr +3.4 [-1.7, +12.4], APc +6.9, APf +2.3). The budget is the largest lever found; it is not zero-latency (more detections to decode/NMS/transfer).
- **H2 mostly null**: class-agnostic NMS is catastrophic (AP 14.6 at B=1000 for IoU 0.7 vs 32.4; APr 0), because LVIS multi-label alternatives are suppressed. The IoU grid is flat: tuning picked IoU 0.6 per-class at B=100/200/300; on test dAP = +0.33 [+0.06, +0.60], +0.15 [-0.00, +0.32], +0.07 [-0.01, +0.27] (dAPr 0). So 0.7 is NOT within 0.3 of the tuned best at B=100 (0.33), but the gains are tiny; IoU 0.8 loses 0.3-0.9 AP. Real but negligible.
- **H3**: thr 0.01 changes AP by <= 0.02 at every B. thr 0.02 is free for B<=200 (27.52 vs 27.53 at 200) but costs 0.20 AP and 5.6 APr at B=300 and 0.93 AP at B=1000; thr 0.05 costs 0.1-4.1 AP. Raising thr to 0.01-0.02 cuts the NMS candidate set (median capped at 12000 -> 4368 / 1846), which is the only lever with a real cost saving, at the price of rare recall at larger budgets.
- **H4 NULL (primary claim not supported)**: fitting `offset` on tuning with the AP objective selected the identity offset (b = 0) at all four budgets, so test dAP = dAPr = 0 exactly (CI [0, 0]; 0 rare classes improved or worsened). `quota` selected q_r = 0.2 only at B=100 (test dAP -0.06, dAPr 0.0); `classcap` selected m = 20 (no-op, dAP <= +0.006). The constrained exploratory `offset_rare` (AP loss <= 0.3 on tuning) found nothing at 50/100/300 and b_c = 0.25 at 200 (test dAP -0.37, dAPr 0.0). Tuning grids (`decode_fit_tuning.json`) show a pure trade-off: every rare boost that raises tuning APr lowers AP (B=50: b_r=1 gives APr 5.3 -> 11.6 but AP 19.8 -> 17.6).
- **Post-hoc, not pre-registered (amendment 1), fixed rare boosts never fitted** (test dAP / dAPr, 95% CI): b_r=1: B=50 -3.05 [-3.86, -2.62] / +1.25 [0.0, 2.9]; B=100 -2.33 [-2.92, -1.91] / +3.8 [0.0, 7.6]; B=200 -2.26 / +7.5 [0.0, 20.0]; B=300 -1.61 / +0.3 [-1.7, +2.8]. b_r=2: B=100 -6.93 [-8.38, -6.54] / +11.3 [0.0, 24.1] (4 rare classes improved, 0 worsened of 16); B=300 -5.78 / +0.9 [-1.7, +4.2]. APr CI lower bounds sit at 0 (few classes; most are unchanged), AP loss is clearly nonzero. Rare AP can be bought at small budgets, but only by paying more frequent/common AP than it gains overall; whether that trade is wanted is an application choice, not a free lunch.
- **H5 cost (Mac proxy; numpy; machine heavily loaded by other jobs, so ms are inflated/noisy; phone NMS UNMEASURED)**: selection alone on a 1000-det pool: plain 0.001, offset 0.01-0.02, quota 0.007, classcap 0.14 ms/img: all <= 1 ms (the levers themselves are free relative to NMS). The numpy NMS (12000 candidates) is 168-211 ms/img for a 1000 pool, 14 / 27 / 52 / 75 / 192 ms when it stops after B = 50 / 100 / 200 / 300 / 1000 kept, 6-15 ms class-agnostic, 1.8 ms at thr 0.05. These are ratios for one implementation, not phone numbers.

Verdict: the detection budget and the score floor are the only things that move AP materially; NMS IoU 0.5-0.7 is flat, class-agnostic NMS is harmful, and frequency-aware selection fitted on tuning gives a null on test (the AP-optimal fit is "do nothing"). Limits: one detector, 1000 test images, 29 rare boxes, K=12000 candidate cap, FP32 not the phone INT8 model, post-NMS pool capped at 1000.

## Amendments
1. 2026-10-30 (after the pre-registered run): added post-hoc fixed rare boosts b_r in {1, 2} on test and a selector-only timing stage; both labelled post-hoc, excluded from the verdict. Added the paired CI for AP(1000) - AP(300) (`decode_h1.json`). The class-agnostic grid uses IoU 0.5-0.8 as in the per-class grid. Tuning/test splits are positions in the seed-0 permutation (`img_order.json`), as stated above.
