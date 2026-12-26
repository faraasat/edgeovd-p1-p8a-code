# P1 engine check, second detector: plan (written 2026-12-25, before the run)

Question: does the silent XNNPACK failure go beyond YOLO-World?

**Detector.** OWL-ViT B/32 (Apache-2.0): open vocabulary, vision transformer, 24 BATCH_MATMUL operations, 768 px. Full static INT8 already failed on it with the built-in kernels (1.7 of 36.9 AP, `p1-second-tflite-plan-2026-12-23.md`), so that failure is not this engine problem, and a full INT8 file cannot be used. Mixed files are used instead: heavy operations in INT8, the rest in float. The dense-only recipe kept about 73% of AP on 8 images there.

**Files.** MER ranges from the same 8 calibration images, from the calibrated file saved by `edgeovd-owlvit-int8-diag`.

| File | In INT8 | Role |
|---|---|---|
| A | convolution, dense, BATCH_MATMUL | first candidate |
| B | dense, BATCH_MATMUL | second candidate |
| C | BATCH_MATMUL only | third candidate |
| D | dense only | control: no INT8 BATCH_MATMUL |

**Choice.** On 40 images outside the test set (minival positions 3,401 to 3,440), built-in kernels, 2.3.0: take the first of A, B, C that keeps at least 50% of float AP. If none does, stop and report that. The choice does not look at XNNPACK or at any failing release.

**Test.** First 100 minival images, 1,203 prompts. Chosen file with XNNPACK on 1.4.0, 2.1.1, 2.1.2, 2.1.3 and 2.3.0, and with built-in kernels on 2.3.0; file D with XNNPACK on 2.1.2 and 2.3.0 and built-in on 2.3.0.

**Predictions, fixed now**
1. The chosen file collapses with XNNPACK on 2.1.1 and 2.1.2: AP below half of the built-in kernels' AP on the same images, no error raised.
2. It does not collapse on 1.4.0, 2.1.3 or 2.3.0.
3. File D does not collapse on 2.1.2, because it has no INT8 BATCH_MATMUL.

All three hold: the failure is shown on a second architecture and tied to that operation. Prediction 1 fails: the effect on whole detectors stays a YOLO-World finding, and the paper says so. Crashes or load errors are reported as such.

**Cost.** Free Kaggle CPU, about 2 to 3 h. Phones afterwards only if prediction 1 holds.

## Amendment 1 (2026-12-25, after the 8-image trial, before the full run)
- The calibrated file saved by the diagnostic run carries ranges from 2 images, not 8 as written above. The full run takes the 8-image ranges saved by `edgeovd-owlvit-int8-pilot` for the same graph and stops if the tensor names differ. Nothing else changes: same files, choice rule, test images and predictions.
- What was seen before this amendment: the trial used the 2-image ranges, 8 choice images and the first 8 of the 100 test images. File A was picked. AP with XNNPACK was 16.8 on 2.1.1 and 2.1.2 against 40.6 with built-in kernels, 40.0 to 40.8 on 1.4.0, 2.1.3 and 2.3.0; file D had 43.4 on both 2.1.2 and 2.3.0. So the predictions were already supported on 8 images when the full run started, and the collapse (41% of the built-in AP) is not far below the 50% rule.

**Run log.** The first full run (2026-12-25, ended 19:05) stopped in set-up: the COCO images were attached but not found on the machine, probably a mounting fault. No file was built and no image was scored. The same code was submitted again. If that also fails, look at `/kaggle/input` first. Submit: `bash notebooks/kaggle/p1_engine_second/queue.sh full`; output goes to `~/research-store/edgeovd/p1_loss_limit/second_full/`.

## Result (2026-12-25, second submission, complete)
File A was picked: 29.7 of 43.6 float AP on the 40 choice images (68%). Of its 24 INT8 BATCH_MATMUL operations, 19 have a nonzero zero point on the second matrix. Test on 100 images; float AP 34.9.

| File | Engine | AP | Share of built-in AP |
|---|---|---|---|
| A | built-in, 2.3.0 | 29.2 | 100% |
| A | XNNPACK 2.1.1 and 2.1.2 (same outputs) | 17.0 | 58% |
| A | XNNPACK 2.1.3 and 2.3.0 (same outputs) | 26.4 | 90% |
| A | XNNPACK 1.4.0 | 27.9 | 95% |
| D (control) | built-in, 2.3.0 | 29.7 | 100% |
| D (control) | XNNPACK 2.1.2 and 2.3.0 (same outputs) | 31.0 | 104% |

- **Prediction 1 failed.** 58% is above the 50% line fixed beforehand, so this is not a collapse by our rule. The 8-image trial (41%) overstated it.
- **Predictions 2 and 3 held.**
- What can be said: on OWL-ViT the broken releases lose 12.3 AP against built-in kernels and 9.5 AP against fixed XNNPACK on the same file, with no error; the control without INT8 BATCH_MATMUL gives identical outputs on 2.1.2 and 2.3.0. What cannot be said: that whole-detector collapse occurs beyond YOLO-World.
- Limits: 100 images, no confidence interval computed, one mixed-precision recipe, one machine.
- By the plan, no phone runs follow, because prediction 1 did not hold.
