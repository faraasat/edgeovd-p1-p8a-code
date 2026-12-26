# P1 engine and processor check: plan (written 2026-12-25, before the run)

Exploratory, no pass rule for the paper. Free Kaggle CPU, private. Code: `notebooks/kaggle/p1_engine_check/`.

Known: 20 of 20 INT8 files collapse with XNNPACK in ai-edge-litert 2.1.2 and none in 2.3.0 (`p1-loss-limit-pilot.md`). One file gave different boxes on two Xeon types with the built-in kernels.

| Question | Test |
|---|---|
| 1. Which releases fail? | 17 releases from 1.1.2 to 2.5.0; 4 INT8 files with XNNPACK, 2 of them also with built-in kernels; first 100 pilot images |
| 2. Which operation goes wrong? | Expose every intermediate tensor and compare XNNPACK with built-in kernels, 2.1.2 and 2.3.0; then expose one tensor at a time, because exposing all of them can change how operations are merged |
| 3. Does the processor change the boxes? | Built-in kernels, same file and release, with the matrix library limited to AVX, AVX2 or AVX-512 (`RUY_PATHS`); also against the boxes saved from the cloud machines |

Fixed before the run:
- **Collapse** means AP below half of the built-in kernels' AP for the same file.
- **A changed box** is a box with score at least 0.25 that has no same-class partner at IoU 0.95.
- Files: `lvis_n8_s4_minmax`, `lvis_n128_s7_minmax`, `lvis_n128_s4_mer`, `lvis_n128_s4_p9999` (one per range rule plus the worst draw).
- A release that cannot be installed or run is reported as such, not dropped.

A result here covers x86 computers and one detector. It says nothing yet about ARM phones.

## Interim result (2026-12-25): cause found on ARM, Kaggle part still waiting for a slot
Run on an Apple M4 Pro while all Kaggle CPU slots were in use by other runs. Not in the plan above, which covered x86 only. Raw outputs were compared (8 images), so there is no AP here. Data: `results/edgeovd/p1-engine-check/`.

| ai-edge-litert on ARM | 4 INT8 files, XNNPACK against built-in kernels |
|---|---|
| 1.4.0, 2.0.2, 2.0.3 | not tested: the macOS package lacks a library it needs |
| 2.1.0 | no macOS package |
| 2.1.1, 2.1.2 | outputs unrelated on all 4 files (mean correlation 0.50 to 0.68), no error raised |
| 2.1.3 to 2.5.0, except 2.1.5 | close (0.95 to 1.00) |
| 2.1.5 | load error (XNNPACK fails to prepare node 308); the test stopped there, so it does not show how many of the 4 files fail |

**Cause.** All 142 operations before the first BATCH_MATMUL (index 0 to 141) give the same difference in 2.1.2 and 2.1.3. At operation 142, the product of image features and prompt features, correlation is -0.41 in 2.1.2 and 1.00 in 2.1.3. In 48 one-operation models with random data, 2.1.1 and 2.1.2 are wrong in all 24 where the second matrix has a nonzero zero point and right in all 24 where it is zero. Batch size, transposition, the first matrix's zero point, and constant or variable input make no difference. From 2.1.3 on all 48 are right. Built-in kernels are right throughout.

**Already fixed upstream, so this is not a new bug.** LiteRT commit `3d796311b9` and XNNPACK commit `ecb6799358`, both dated 2026-03-10, deal with exactly this zero point. The 2.1.3 release notes, as far as read, do not list it. A short GitHub search found no public issue describing the effect on a model; that search is not proof that none exists.

**Workaround (not tested on the full model):** quantise the second matrix symmetrically, so its zero point is 0.

Still open: x86 confirmation, releases before 2.1.1, the processor question, and phones.

## Kaggle smoke run and a correction (2026-12-25)
- x86 confirmed on one file (Xeon 2.20 GHz, 12 images): XNNPACK AP 4.6 on 2.1.2 and 45.8 on 2.3.0, built-in kernels 46.4 on both. The one-operation test fails in the same 24 of 48 cases on 2.1.2 and none on 2.3.0.
- Built-in kernels gave bit-identical raw outputs with AVX, AVX2 and automatic choice.
- **Correction:** the observation behind question 3 (one file, different boxes on two Xeon types) was a mix-up of files; see `p1-fresh-test.md`. Question 3 now has no evidence behind it. The run still tests it.
- Kaggle's Python 3.13 has no packages for releases before 2.1.0, so the full run uses a Python 3.12 environment.

## Full Kaggle result (2026-12-25)
Xeon 2.20 GHz (AVX2, no AVX-512), 100 images, 4 INT8 files, float AP 37.5. Summary: `results/edgeovd/p1-engine-check/kaggle_summary.json`.

**Question 1, which releases fail.** AP with XNNPACK; the built-in kernels give 31.0 to 36.6 on the same files.

| ai-edge-litert | n8 s4 min/max | n128 s4 MER | n128 s7 min/max | n128 s4 p99.99 | One-operation test, wrong of 48 |
|---|---|---|---|---|---|
| 1.1.2 to 1.4.0 (4 releases) | 35.9 | 36.1 | 31.4 | 35.8 | 0 |
| **2.0.2 to 2.1.2 (5 releases)** | **2.0** | **3.7** | **0.5** | **7.3** | **24** |
| 2.1.3 to 2.5.0 (7 releases, without 2.1.5) | 35.5 | 36.2 to 36.4 | 30.9 to 31.1 | 35.3 | 0 |
| 2.1.5 (rerun) | 35.5 | does not load | 30.9 | does not load | 0 |

It is a regression: right in 1.x, wrong in five releases, right again from 2.1.3. All 20 file and release pairs in the failing range meet the collapse rule and no valid pair outside it does. No release failed to install.

**Question 2, which operation.** Same as on ARM: on the MER file the first operation below 0.95 correlation in 2.1.2 is BATCH_MATMUL (operation 143, -0.33), and nothing falls below 0.95 in 2.3.0. On the 8-image min/max file some earlier operations already sit at 0.90 to 0.95 in both releases, so those are ordinary rounding differences and not the failure. Exposing all tensors did not change the final outputs.

**Question 3, processor.** No effect found. Raw outputs are bit-identical with AVX, AVX2 and automatic choice for all 4 files. Against the cloud machines (one AMD EPYC, one Xeon 2.80 GHz), 0 of 16,176 boxes at score 0.25 or more changed. AVX-512 was not tested here because this processor lacks it.

**Runner bug, found and fixed.** When a worker crashed, `infer.py` reused the partial files of the previous run. Two rows for 2.1.5 were such copies (raw outputs equal to another file's, 26 s instead of about 70 s) and are marked invalid. The pilot and fresh test used the same runner, so all pairs of builds within a shard were compared image by image (1,050 and 390 pairs): no image has identical boxes in two builds, so neither result is affected.

**Rerun of 2.1.4 and 2.1.5 with the fixed runner (AMD EPYC 7B12, AVX2).** 2.1.5 loads two files and gives normal AP; the other two stop with an error (XNNPACK fails to prepare node 308). This is a visible failure, unlike the silent one in 2.0.2 to 2.1.2. All 10 rows with a valid earlier result are bit-identical to the Xeon run, so XNNPACK also shows no difference between these two processors.
