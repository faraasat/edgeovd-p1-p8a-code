# P1 engine check on phones: plan (written 2026-12-25, before any phone run)

Question: does the silent XNNPACK failure found on computers (`p1-engine-check.md`) reach real Android phones, through the packages app developers install?

| Item | Choice |
|---|---|
| Engines | Android package `com.google.ai.edge.litert:litert` 1.4.2 (before), 2.1.1 (failing range; 2.1.2 was never published for Android), 2.1.3 (first fixed) |
| Files | `lvis_n8_s4_minmax`, `lvis_n128_s4_mer`, the same INT8 files as on Kaggle |
| Images | first 20 of the 100 Kaggle images with XNNPACK; first 5 also with built-in kernels |
| Extra | the 48 one-operation models |
| Phones | at least 3 with different processors, Google Tensor, Snapdragon and MediaTek or Exynos, on Firebase Test Lab |
| App | plain `Interpreter` interface, default options except thread count (4) and the XNNPACK switch; code `experiments/p1_phone/engine_app/` |

Fixed before the run:
- **Failure on a phone** means AP on the 20 images below half of the AP from the built-in kernels on a computer for the same file and images, with no error raised.
- **Same as computer** means the one-operation test fails in the same cases as on Kaggle.
- A phone or engine that crashes or does not finish is reported, not dropped.
- 20 images are enough to see a collapse, not to measure small AP differences; none will be claimed.
- Speed is recorded but not compared between phones.

Limits: one detector, CPU only (no GPU or NPU), three engine versions.

## Result (2026-12-25): the failure reaches phones
Four phones and one virtual phone, three engines each, 15 runs, no crash and no error in any of them. Summary: `results/edgeovd/p1-engine-check/phone_summary.json`.

| Device | Processor | One-operation test, wrong of 48: 1.4.2 / **2.1.1** / 2.1.3 | Median ms per image, two files: 1.4.2 | **2.1.1** | 2.1.3 |
|---|---|---|---|---|---|
| Pixel 8 | Google Tensor G3 | 0 / **24** / 0 | 491, 663 | **148, 160** | 432, 529 |
| Galaxy S24 | Snapdragon 8 Gen 3 (SM8650) | 0 / **24** / 0 | 354, 336 | **139, 132** | 328, 311 |
| Galaxy A54 | Exynos (s5e8835) | 0 / **24** / 0 | 882, 770 | **302, 297** | 676, 669 |
| Galaxy A16 | MediaTek MT6789 | 0 / **24** / 0 | 1053, 1016 | **368, 373** | 1127, 1091 |
| Virtual phone | cloud ARM server | 0 / **24** / 0 | 340, 313 | **128, 122** | 328, 333 |

Accuracy on the 20 images, scores of 0.1 and up as stored for Kaggle:

| File | Built-in kernels on a computer (2.3.0) | 2.1.1 with XNNPACK on the phone | 1.4.2 with XNNPACK on the phone |
|---|---|---|---|
| n8 s4 min/max | 41.6 | **0.1** | 40.8 |
| n128 s4 MER | 41.0 | **2.2** | 39.3 |

- The failure rule is met for both files. The 24 failing one-operation cases are exactly the ones with a nonzero second zero point, as on computers.
- **Every output is identical on all five devices**: 50 of 50 model and image runs per engine by checksum, so AP was computed once, on the virtual phone, and holds for the others. The virtual phone's XNNPACK outputs of 1.4.2 and 2.1.3 are also identical, 40 of 40.
- In 2.1.1 the phone gives the same boxes as the Kaggle computer (275 of 275 and 74 of 74 at IoU 0.95): the wrong answer is reproducible too.
- **Not planned, seen afterwards:** the failing engine is 2.2 to 4.1 times faster than the other two on every device. Choosing an engine by latency alone would pick the wrong one. Likely cause, checked on an Apple M4 Pro with the n8 file only: 2.1.1 runs the model in 3 XNNPACK parts, 2.1.3 in 7. The model has 4 BATCH_MATMUL operations, so the four extra splits fit those operations being handed back to the slower built-in kernels (58 against 359 ms, random input). The fix gives up speed for a right answer. Which operations sit between the parts was not read out, and 1.4.2 was not checked.
- **Added 2026-12-27:** the corrected release, 2.1.3, was scored on the virtual phone too: 40.8 (n8 s4 min/max) and 39.3 (n128 s4 MER) with XNNPACK, the same AP as on the Kaggle computer (382 of 382 and 266 of 266 phone boxes matched at IoU 0.95).

Limits: one detector, two files, 20 images, CPU, default settings; each phone was run once per engine.

**Fifth phone, Galaxy A12 (MediaTek MT6765, Android 11), added later the same day.** 2.1.1 finished in 158 s and fails like the others (24 of 48, same outputs). 1.4.2 and 2.1.3 were cut off by the 3-minute cap that protects the free minutes: all 40 XNNPACK outputs were saved for each, but most built-in runs and the one-operation summary were not. By file checksum against the Pixel 8, every saved output is identical: 40 of 40 (1.4.2), 50 of 50 (2.1.1), 41 of 41 (2.1.3).
