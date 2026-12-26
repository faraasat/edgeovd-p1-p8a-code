# P1 calibration-variance study (v6): pre-registration

Written 2026-10-28 BEFORE any study run. Only a 40-image smoke/timing pilot (kernel `edgeovd-ovd-int8-v6-pilot`) precedes this text being final; its numbers are not used in any analysis.

## Question
The v4 r14 result (YOLO-World S v2, COCO-80 baked vocabulary, 500 COCO images, reference kernels) gave 38.46 AP with 32 calibration images and 36.17 with 100, versus FP32 41.94, from ONE calibration draw per size. Is that difference real, or draw-to-draw noise? How much does full-INT8 AP depend on which images and how many are used for calibration?

## Design (fixed)
- Model/recipe: YOLO-World S v2, 1203 LVIS prompts baked in, cut graph, float contrastive head and float decode tail (v4 r15 recipe: `onnx2tf` saved model, `TFLiteConverter` DEFAULT optimisation, min/max PTQ). One saved model per kernel; only the representative dataset changes.
- Evaluation: first 1000 images of LVIS minival (LVIS val images in COCO val2017, sorted by id; sha1 of the id list in `configs/ovd_int8_v6_calibration_draws.json`), standard LVISEval bbox, max_dets 300, AP/APr/APc/APf. Inference in a clean subprocess with no TensorFlow import, `OpResolverType.BUILTIN_REF`, 4 single-thread workers. If CPU time forces fewer images, the first N of the same 1000 are used for ALL runs and the change is recorded in the "Amendments" section before any study kernel starts.
- Calibration: sizes {8, 32, 128} x seeds {0,1,2,3,4}, each an independent draw without replacement from the 100,170 LVIS v1 train images (`np.random.default_rng([size, seed])`; id lists committed in `configs/ovd_int8_v6_calibration_draws.json`, drawn before any run). Control: size 32 x seeds 0-4 drawn from COCO val2017 images disjoint from the evaluation images (3809-image pool). Seeds are fixed; no re-draws or added seeds after seeing results (extra seeds would be reported as a separate extension).
- References: FP32 TFLite (same saved model, no quantisation) with reference kernels, and FP32 torch with the same float tail, same images.
- Statistics: per size, mean, sample SD (ddof=1), min, max, and a 95% percentile bootstrap CI of the mean over seeds (10,000 resamples, rng seed 0; with 5 seeds this CI is coarse and is reported as such). Paired-by-seed is not meaningful (draws are independent); size contrasts use a bootstrap of the difference of means. Script: `scripts/ovd_v6/analyze.py`.

## Hypotheses and decision rule
- H1 (draw noise is material): at some calibration size the across-seed range of AP (max-min) is >= 2.0 AP, i.e. as large as the v4 r14 gap (38.46 vs 36.17, 2.3; the single-draw summary quoted elsewhere is 38.5 vs 36.4).
- H2 (fewer images is better, the r14 pattern): mean AP(n=8) or mean AP(n=32) exceeds mean AP(n=128) by >= 1.0 AP AND the 95% bootstrap CI of that difference excludes 0.
- Reading of outcomes:
  - H1 true and H2 false: the r14 "32 beats 100/1000" is declared draw noise; P1 reports INT8 AP as mean ± SD over draws and never a best draw.
  - H2 true: calibration size is reported as an effect with its CI; the recommended size is the one with the best mean, with the worst seed also stated.
  - H1 false and H2 false: INT8 AP is stable (range < 2.0) and size-insensitive; r14 is declared an artefact of its COCO-80/500-image setting, not reproduced here.
  - Neither rule is evaluated on APr alone (15 rare categories, 54 instances in the 1000 images: APr is reported but treated as descriptive).
- Pool control: LVIS-train vs COCO-val calibration at n=32 is reported as a difference of means with bootstrap CI; a domain-of-calibration claim is made only if the CI excludes 0.
- INT8 vs FP32: gap reported as mean(AP INT8) - AP(FP32 TFLite ref) per size, with min/max.

## Validity rules (applied before looking at INT8 numbers)
- Pipeline check: FP32 TFLite (ref kernels) must be within 1.0 AP of FP32 torch on the same images, and FP32 torch should be near the v4 r15 value (30.15 AP at 1000 images; only meaningful if N=1000). If the first fails, all runs of that kernel are invalid.
- A run is INVALID (excluded from statistics, listed with reason) if the build fails, detections are missing, or the evaluation image-list hash differs from the pre-registered one. A low AP (even near 0) from a completed reference-kernel run is a VALID result and stays in the statistics.
- All numbers in write-ups come from `results/ovd_int8_v6_*.json`; failures and invalid runs are listed in the results file.

## Amendments
- 2026-10-28, before any study kernel: the 40-image smoke pilot (not used in analysis) ran end to end. Cost: saved-model build 333 s per kernel, TFLite INT8 conversion 127 s, reference-kernel evaluation about 4 s/image for INT8 (4 workers) and 7.7 s/image for FP32. N_EVAL stays 1000. Plan: 10 INT8 kernels with 2 configs each plus 1 FP32 kernel, all CPU-only, run in parallel. The pilot's FP32 torch and FP32 TFLite-ref APs were identical to 4 decimals on 40 images; the validity check above is therefore applied on the full 1000 images and I will state if the two paths are suspiciously identical.

## Results (2026-10-28; `results/ovd_int8_v6_calvar_summary.json`, `results/ovd_int8_v6_calvar_fp32ref_report.json`)
Setup as pre-registered: N=1000 LVIS minival images (15 rare / 142 common / 356 frequent categories present; 54 / 764 / 9594 instances), BUILTIN_REF, Kaggle Xeon 2.20 GHz, 5 seeds per group, all 20 INT8 runs plus both FP32 paths completed. FP32 (torch float tail and TFLite reference kernels, identical to 4 decimals on all metrics): AP 30.15, APr 27.74, APc 27.29, APf 31.39 (matches v4 r15: 30.2 / 27.7).

| calibration (pool, n images) | AP mean | SD | min | max | 95% CI of mean | gap to FP32 (mean) | APr mean (SD) |
|---|---|---|---|---|---|---|---|
| LVIS train, 8 | 28.54 | 0.26 | 28.29 | 28.90 | [28.34, 28.76] | -1.61 | 23.6 (2.3) |
| LVIS train, 32 | 27.55 | 0.32 | 27.11 | 27.88 | [27.30, 27.79] | -2.60 | 25.3 (3.8) |
| LVIS train, 128 | 26.77 | 0.32 | 26.38 | 27.17 | [26.52, 27.01] | -3.38 | 23.7 (3.1) |
| COCO val2017 (disjoint), 32 | 26.97 | 0.48 | 26.41 | 27.52 | [26.60, 27.34] | -3.18 | 24.6 (3.8) |

Contrasts (difference of means, bootstrap 95% CI): AP n8-n128 +1.77 [1.45, 2.09]; n32-n128 +0.78 [0.43, 1.12]; n8-n32 +0.99 [0.68, 1.32]; COCO control minus LVIS at n=32 -0.58 [-1.04, -0.13]. APr differences have CIs spanning 0 (n8-n128 -0.09 [-3.2, 2.8]); APr per-run values range 19.3-29.0 and are descriptive only (15 categories).

Pre-registered rules: H1 (range >= 2.0 at some size) = FALSE (ranges are 0.61 (n8), 0.77 (n32), 0.79 (n128), 1.11 (control)). H2 (n8 or n32 beats n128 by >= 1.0 with CI excluding 0) = TRUE via n=8 (+1.77); n=32 alone does not meet the 1.0 threshold (+0.78). Reading: draw-to-draw noise is small (SD 0.3-0.5 AP), and the monotone "fewer calibration images is better" pattern of r14 is reproduced on this graph; it is an effect of size, not seed noise. The older single-draw comparison (38.5 vs 36.4/36.2 on COCO-80, 500 COCO images) was a different vocabulary, graph build and eval set, so it is not directly comparable in magnitude (here the 8-to-128 spread is 1.8 AP). Calibration from LVIS train versus disjoint COCO val2017 differs by 0.6 AP in the direction of LVIS being better; the CI excludes 0 but the control mixes pool and train-vs-val split, so it is only suggestive.

Failures and invalid runs: none invalid. One infrastructure failure: first launch of shard c died after about 9 minutes because the LVIS val dataset was not mounted in the kernel (no result produced); shard c was re-run unchanged and completed. Caveats: 5 seeds per group (coarse CIs); the best result (n=8) is still 1.6 AP below FP32; against the <= 3 AP loss target, n=8 and n=32 pass on the mean and n=128 (-3.4) does not; no n<8 or intermediate sizes were run; phone XNNPACK accuracy is not measured; the earlier v4 r16 LVIS INT8 number (22.6 AP, 200 val-drawn calibration images) is far below every run here and is unexplained, so it should not be quoted next to these.
