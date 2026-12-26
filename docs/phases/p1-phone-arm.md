# P1 phone ARM accuracy: pre-registration

Written 2026-10-28 BEFORE any accuracy run (a one-image plumbing smoke test of `benchmark_model --output_filepath` is allowed; its numbers are not used). Results go to `results/android/p1_phone_arm_*.json`; every number in write-ups must come from those files. Companion latency study: `results/android/p5_latency_v2.json` (see `docs/phases/p5-cascade.md`).

## Question
Does the INT8 PTQ YOLO-World S graph `yw6_cal_coco80.tflite` keep its AP when executed on the phone's arm64 CPU (TECNO CE7j, mt6768, Cortex-A55/A75, Android 11) with (a) the XNNPACK delegate and (b) the non-XNNPACK built-in kernels, compared with the x86 results in `docs/phases/p1-kernel-matrix.md` (XNNPACK 34.36, BUILTIN_REF 34.18, FP32 37.37 on the same 500 images)?

## Method (fixed)
- Runner: the TFLite `benchmark_model` binary already on the phone (`/data/local/tmp/benchmark_model`), one process per image, `--num_runs=1 --warmup_runs=0 --num_threads=4 --input_layer_value_files=... --output_filepath=...`. No Python/Termux/NDK-linked runner exists on the phone; the Mac does preprocessing (letterbox 640, /255, float32 input; text embedding input = the same 1203 LVIS prompt tensor as the kernel matrix) and the float tail (DFL decode, contrastive matmul, NMS, LVIS Fixed AP) exactly as in `notebooks/kaggle/ovd_int8_v6_kernel_matrix/full_a/run.py`. The phone executes only the quantised graph.
- Images: the same 500 ids as the kernel matrix (rebuilt with the same rule; sha1 must equal `8f09f4db5dcc77560adc2f7ceb848fd190446369`, else the run is flagged).
- Arms: A = `--use_xnnpack=true`; B = `--use_xnnpack=false` (built-in optimised NEON kernels). **Deviation from the x86 design: BUILTIN_REF (reference kernels) cannot be selected in `benchmark_model`; arm B is therefore NOT the same thing as the x86 REF arm.** Whether `--use_xnnpack=false` really disables XNNPACK is checked from the log line "Created TensorFlow Lite XNNPACK delegate" / "Explicitly applied XNNPACK" and recorded.
- Order: arm A over all images, then arm B. One repeat per arm (time budget); a determinism check re-runs 20 images of arm A and compares outputs bit for bit.
- Pipeline validity (first): on the first 20 images, phone arm A output tensors vs the Mac `ai-edge-litert` XNNPACK output tensors: min cosine >= 0.99 per output. Output tensor order/layout from `--output_filepath` is verified against the Mac interpreter shapes before use.
- Budget: about 2 h wall. If the per-image cost makes 500 images impossible, run the first N images (N reported) and compare against the x86 AP computed on the same N images is NOT available, so such a partial run is reported as partial with no AP comparison beyond the same-N Mac litert XNNPACK run (which I will compute locally).

## Decision rules
- MATCH: |AP_phone_A - 34.36| <= 1.0 (x86 XNNPACK) ; COLLAPSE: AP_phone_A <= 0.5 * 34.18; between = PARTIAL.
- Arm B vs arm A reported as a difference only. No mechanism claims. Cosine < 0.99 on the validity check = the phone arm is reported as numerically different regardless of AP.
- Failures (runs that crash, truncated outputs) are listed with counts and excluded images are stated.

## Amendments
A1 (2026-10-28, before the 500-image runs; found in the one-image smoke): (i) `benchmark_model` cannot take tensor names containing ':' in `--input_layer_value_files`; the two input tensor names were renamed in place (`serving_default_txt:0` -> `serving_default_txt_0`, same byte length, graph otherwise byte-identical) in `yw6_renamed.tflite`. (ii) `--min_secs=0 --warmup_min_secs=0` added so one image = one inference (the tool otherwise loops >=1 s). (iii) The validity reference is the Mac (Apple arm64) `ai-edge-litert` XNNPACK output on the first 20 images, not an x86 output (no x86 outputs were saved). (iv) The 20-image smoke (AP on 20 images, not used) confirmed the dump order equals the interpreter output order and that the log shows the XNNPACK delegate applied.

## Results (2026-10-28; raw: results/android/p1_phone_arm_500.json; scripts/bench/p1_phone_arm_{drive,common}.py, run from a scratch dir with ids.json/text.bin/macref20.npz generated as in A1; the scripts hard-code scratchpad paths)
500 images, sha1 matches. 0 failed images in both arms. LVIS Fixed AP (APr descriptive only):

| arm | AP | AP50 | APr | APc | APf |
|---|---|---|---|---|---|
| x86 XNNPACK (kernel matrix, 4 hosts) | 34.36 | - | - | - | - |
| x86 BUILTIN_REF | 34.18 | - | - | - | - |
| x86 FP32 | 37.37 | - | - | - | - |
| phone arm64 XNNPACK (A) | 34.43 | 49.03 | 34.64 | 34.63 | 34.37 |
| phone arm64 built-in NEON, no XNNPACK (B) | 34.37 | 49.29 | 34.41 | 34.03 | 34.46 |

- Log check: arm A shows "Explicitly applied XNNPACK delegate"; arm B has no XNNPACK delegate line, so XNNPACK was off.
- Decision rule: A - x86 XNNPACK = +0.07 AP -> **MATCH**; no collapse. B - A = -0.06 AP. Arm B is not BUILTIN_REF (see Method).
- Pipeline validity: phone A vs Mac arm64 litert XNNPACK, 20 images, per-output minimum cosine 0.983-0.995 (two outputs, the 40x40 and 80x80 box maps, below 0.99: 0.986 and 0.983); max abs diff 18.4. Under the pre-registered rule (cosine < 0.99) the phone outputs are reported as **numerically different** from the Mac outputs even though AP agrees; B vs Mac min cosine 0.964. Whether x86 vs ARM raw outputs differ by the same amount was not checked (no x86 outputs saved).
- Not done: determinism re-run (the planned 20-image bit-for-bit rerun was not executed), a repeat of either arm (one run each, so no run-to-run spread), FP32 on the phone, BUILTIN_REF on arm. The AP difference of 0.07 is within what the x86 REF-vs-XNNPACK gap (0.18) shows, but no confidence interval was computed.
- Cost: about 14 min (A) and 22 min (B) for 500 images over adb.
