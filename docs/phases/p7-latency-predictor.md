# P7 pilot: is phone latency predictable from cheap graph quantities?

Written 2026-10-29 BEFORE any new latency run or fit. Groundwork for latency-in-the-loop search (docs/phases/later-phases.md, Phase 7). No architecture search is run here and nothing in this note is a NAS result. Numbers in write-ups must come from `results/android/p7_*.json`.

## Question
On the TECNO CE7j (mt6768), CPU, XNNPACK, 4 threads, can the median latency of a TFLite detector graph be predicted from quantities readable off the graph (MACs, params, number of ops, activation elements, and MACs on quantised weights), well enough to rank or filter candidates without running them, and where does a linear predictor fail?

## Model set (fixed now; reuse of existing phone TFLite files, no new export)
Already on the phone, pulled to scratch for graph reading: YOLO-World S (fp32, fp16-weights, dynamic INT8, mix-ops, A16W8, full INT8 `yw6_cal_coco80`, `yw6_deny_attn`, prompt-count variants n=80/300/1203 as fp32 and INT8), RF-DETR S (fp32 tanh-GELU, dynamic INT8, `b4_fp32`), CLIP ViT-B/32 image tower fp32, MobileNetV1 (non-detector anchor), contrastive-head-only micro graphs (n=80/300/1203). Models that fail to run on the phone are reported as failures and excluded from fits.
**Input-size sweep (320/416/512/640): planned, not feasible here.** (a) The existing graphs cannot be resized (anchor constants; ai-edge-litert resize fails at Concatenation/Reshape, checked 2026-10-29 for YOLO-World 320, RF-DETR 384, INT8 416); (b) no torch/ultralytics/onnx2tf/TF in the local env and a Kaggle/Colab export was not started (needs the user's go-ahead for remote runs). Consequence: input resolution is NOT varied; the set varies precision, prompt count, architecture family. Any statement about size scaling is out of scope.

## Measurement protocol (same as scripts/bench/phone_latency_v2.py)
`benchmark_model --use_xnnpack=true --num_threads=4 --num_runs=15 --warmup_runs=3`, 5 repetitions per model, median of the 5 per-repetition averages, 10 s pause between repetitions, battery temperature before/after each repetition, USB powered, no core pinning. Session 1 = all models; session 2 = 3 models re-measured later (same day or later, after the phone has been idle) to give a noise level. Command: `python scripts/bench/phone_latency_v2.py CONFIGS OUT 5 15 10` with output `results/android/p7_latency_s1.json`, `p7_latency_s2.json`.

## Features (scripts/bench/p7_graph_stats.py, ai-edge-litert, no default delegates, static shapes)
MACs: conv + depthwise + fully-connected + batch-matmul (contraction dim from shapes); params = constant weight elements of those ops; n_ops = operator count; act = sum of op output elements; macs_q = MACs whose weight tensor is int8/int16.

## Predictors (all ordinary least squares, intercept, fit on latency in ms)
- M1: MACs.
- M2: MACs + n_ops.
- M3: MACs_float + MACs_quant + n_ops (separates INT8-weight work).
- M4 (reference, not a model of the hardware): log-log fit of latency on MACs.
Evaluation: leave-one-model-out (LOO) MAPE, Pearson r and Spearman rho of LOO predictions vs measured; reported on (i) all runnable models, (ii) YOLO-World family only. Per-model signed errors reported; the worst models are named with their op mix. The script is `scripts/bench/p7_fit.py`; no feature or model is added after seeing results (additions go in an Amendment below with date).

## Decision rule (fixed now)
Noise floor N = median over the re-measured models of |session 2 - session 1| / session 1.
- Good enough as a search filter: best pre-registered model has LOO MAPE <= max(10%, 2N) on the all-model set AND Spearman >= 0.9.
- Marginal (usable only to prune clearly slow candidates, then measure): LOO MAPE 10-20% or Spearman 0.8-0.9.
- Not good enough: LOO MAPE > 20% or Spearman < 0.8; then latency-in-the-loop must measure on device, and the predictor is at most a pre-filter.
With ~15 points and families that are heterogeneous, these are weak tests; a pass would not show that the predictor transfers to unseen backbones, and no result here supports any claim about search quality.

## Results
### What happened (2026-10-29)
- Session 1 (`results/android/p7_latency_s1.json`, 5x15, XNNPACK, 4 threads): the phone dropped off USB after the first 3 models; the next 5 entries in the file are failures ("adb: no devices/emulators found", NOT model failures) and the run was killed; `adb kill-server/start-server` did not bring the device back (needs a physical replug). Measured: YOLO-World S fp32 969.4 ms, fp16-weights 995.5 ms, dynamic INT8 536.9 ms. The other models of the planned set, the full session 1 and the planned session 2 (3-model re-measure) were NOT run.
- Amendment 1 (same day, after the interruption): because a fresh sweep was impossible, the fit was run on ALREADY-RECORDED phone medians (`p7_retro_collect.py` -> `results/android/p7_retro_latency.json`; 3 reps x 15 runs from 2026-10-24..28, one 5x15 clip run, different dates and states; 16 models) against graph features of the same files (`p7_retro_fit.json`). This is exploratory and weaker than the pre-registered protocol; the decision rule is still applied but with that caveat. Noise comes from cross-occasion repeats of the same file (`p7_noise.py` -> `p7_noise_crossday.json`) instead of a planned second session.
- Post-hoc additions to the fit sets (labelled `posthoc_*`, added after seeing that one graph dominates): exclude the A16W8 graph (25.4 s), and a "full detectors only" set (no heads, no CLIP, no A16W8).

### Noise (cross-occasion repeats, same file name, same flags)
YOLO-World S fp32: 992.2 / 985.8 / 969.4 ms (10-23, 10-24, 10-29), spread 2.3 %. YOLO-World dynamic INT8: 479.5 / 493.2 / 536.9 ms (10-24, 10-28, 10-29), spread 12.0 % (the dynamic file identity across the 10-24/10-28 result names is by name only). yw5_n1203_int8cc: 374.5 / 376.5 (10-27, 10-28), 0.5 %. Median spread 2.3 %, range 0.5-12 %; within one session the 5-rep min-max spread is under 3 % for the YOLO fp32 and fp16 models (`p7_latency_s1.json`). Noise floor N is therefore about 2 % for fp32 graphs, up to 12 % for dynamic INT8 across days.

### Predictors, leave-one-model-out (p7_retro_fit.json)
| set (n) | M1 MACs | M2 MACs+ops | M3 MACs_float+MACs_int8w+ops | log-log MACs |
|---|---|---|---|---|
| all 16 (pre-registered set) | 731 % MAPE, rho 0.45 | 628 %, rho 0.09 | 642 %, rho -0.04 | 66 %, rho 0.51 |
| all minus A16W8 (15, post-hoc) | 137 %, rho 0.75 | 105 %, rho 0.61 | 42 % (median 18 %), r 0.98, rho 0.85 | 53 %, rho 0.64 |
| full detectors only (11, post-hoc) | 55 %, rho 0.51 | 55 %, rho 0.54 | 11.1 % (median 11.4 %), r 0.99, rho 0.89 | 48 %, rho 0.42 |
| YOLO-World family only (9) | 670 %, rho -0.65 | 2124 % | 2397 % | 130 % |
| YOLO-World minus A16W8 (8, post-hoc) | 78 %, rho -0.91 | 84 % | 16.8 %, rho 0.69 | 70 % |

Fitted M3 on the 11 detectors (descriptive only): about 64 ms/GMAC float, 27 ms/GMAC for int8-weight work, 0.35 ms/op, intercept -161 ms (negative intercept = the model is extrapolating, not physical).

### Where it fails
1. **A16W8 (16-bit activations, 8-bit weights) YOLO-World: 25 380 ms measured vs about 800 ms predicted (-97 %)** (1 rep x 3 runs; result-file-to-tflite mapping by name). Same MACs as the fp32 graph; kernel choice, not arithmetic, sets the time. Any predictor using MACs alone is wrong by 30x here.
2. **INT8 weights**: MACs alone mispredict INT8 graphs by +17 to +103 % (M1) because int8-weight conv runs about 2.4x faster per MAC than fp32; MACs have to be split by weight dtype (M3). The dynamic-INT8 RF-DETR (attention-heavy) is -11 % and YOLO dynamic INT8 -20 % even under M3.
3. **Small and non-conv graphs**: contrastive-head-only graphs (0.3-5 GMAC, 26-405 ms, one FULLY_CONNECTED/BMM op) and CLIP ViT-B/32 (4.4 GMAC, 294 ms; the high-MAC/low-latency transformer) are not fitted by a conv-dominated linear model (M3: head n=80 -256 %, CLIP +104 %); relative error on a 26 ms graph is large for any small absolute miss.
4. Attention: RF-DETR (1412 ops, many reshape/transposes/gathers) is predicted within 0-11 % under M3, but it is the only transformer detector in the set (3 near-duplicate files), so this is no evidence the predictor handles attention generally.

### Verdict against the pre-registered rule
- Pre-registered all-model set: **NOT good enough** (MAPE far above 20 %, Spearman < 0.8), driven by one 25 s graph and the non-detector graphs.
- Post-hoc full-detector set with dtype-split MACs: LOO MAPE 11.1 % and Spearman 0.89, which sits in the "marginal" band (10-20 % MAPE, rho 0.8-0.9) and, with a 2-12 % cross-day noise floor, is about at noise. It rests on 11 models in four near-duplicate groups (YOLO-World S x precision/prompt count, RF-DETR S x precision), a 4-parameter fit, and a rule/set chosen after seeing the data; it says nothing about unseen backbones or input sizes.
- Practical reading: a MACs/ops predictor is at best a pre-filter; precision/kernel path (INT8 variants, A16W8) must be a categorical feature or the graph must be run on the phone. Input-size scaling and new-backbone transfer were not tested (no exports possible here). Not run: input-size sweep, session 2, the pre-registered 5x15 sweep over all models. Rerun needed once the phone is back: `python scripts/bench/phone_latency_v2.py "$(cat cfg1.json)" results/android/p7_latency_s1.json 5 15 10` (config list in this note's model set).
