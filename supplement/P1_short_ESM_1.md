# Online Resource 1

**Article:** Fast Builds Can Detect Nothing: Open-Vocabulary Object Detection on a Phone Under a Time Budget

**Author:** Farasat Ali, Independent researcher

**Keywords:** open-vocabulary object detection; post-training quantisation; calibration data; Android phones; inference latency; study protocols

This file holds the protocols, the full tables and the studies without a clear outcome that the article refers to. "MER" is the mean of per-image extremes. TFLite is TensorFlow Lite. Section and table numbers with an S belong to this file.

## S1 Protocol

**Accuracy.** We use COCO val2017 (5,000 images, pycocotools) and the 4,809 LVIS v1 validation images that are also in COCO val2017 (official `lvis-api`). Results are AP, AP$_r$, AP$_c$ and AP$_f$ (rare $<10$, common 10–100, frequent $>100$ training images). Text-prompted models receive all category names as prompts, zero-shot, with confidence threshold 0.001, multi-label NMS (IoU 0.7), at most 1,000 detections per image and 640 px input. LVIS results are Fixed AP. A first version of our harness used single-label NMS and under-reported LVIS AP by about 9 points. Quantisation studies use cheaper subsets, stated per table. These are the first 500 COCO val2017 images (80-class vocabulary baked in), 500 LVIS images for the kernel and phone checks, and the first 1,000 LVIS minival images for the calibration studies (15 rare, 142 common and 356 frequent categories present). The calibration studies use at most 300 detections per image. Subset AP is not comparable with full-set AP. The split configuration is frozen in the released code.

**Export and operators.** PyTorch $\rightarrow$ ONNX $\rightarrow$ TFLite (FP32, FP16, dynamic-range INT8, static INT8 with calibration sets of 1 to 1,000 images; float32 inputs and outputs). We log the distinct ONNX operator types and every conversion or delegate failure.

**Phone latency.** TFLite `benchmark_model` over adb, phone on USB power, 15–30 timed runs after warm-up, pauses between runs. Device card: model, SoC, Android version, core topology, battery temperature. Delegates: CPU (XNNPACK), GPU, NNAPI.

**INT8 accuracy and evaluation kernels.** INT8 accuracy is computed on Kaggle CPU hosts with the TFLite reference kernels (`BUILTIN_REF`) or, where stated, the optimised built-in kernels without XNNPACK ("OPT"). The process must not have imported TensorFlow. Evaluations in a process that had were invalid, and we discarded them. Phone latency is measured with XNNPACK on the phone. The phone's arm64 path was measured once, for one file (Section S5). Every other static-INT8 accuracy row comes from x86 kernels and its latency from the phone.

**Pre-registration.** The kernel, phone-accuracy, calibration and range-estimator studies each have a protocol file with hypotheses and decision rules written before the runs. Amendments are listed at the end of this section.

**Benchmark script.** The benchmark script drives the TFLite `benchmark_model` binary over adb for the delegates `cpu` (XNNPACK), `cpu_fp16` (XNNPACK with FP16 arithmetic forced), `gpu` and `nnapi`. It repeats each run with a pause and writes one JSON file with a device card. A failing delegate is recorded with its error lines. Export, operator-list and analysis scripts sit next to it, and accuracy runs execute in Kaggle kernels outside the phone script. Almost every number traces to a committed JSON result file. The number-trace document in the released code lists the exceptions. A few values are transcribed from phase documents. The detection caches behind the gate intervals (Section S7) and the per-image data of the YOLO-World scaling study are not committed, so those intervals cannot be recomputed from the repository.

**Amendments and what was seen.** Amendment 1 of the range-estimator protocol chose the estimator for M from the 8 of 10 $n{=}128$ S draws that had finished when one shard overran. MER was also best on all 10. But M tested only MER, and the S and M choices were made on the same evaluation images. No estimator hyper-parameter was tuned. The phone-accuracy protocol was amended before the 500-image run (tensor renaming, one inference per image, a Mac arm64 reference). Amendment 1 of the size study changed no measured quantity.

## S2 Setup

Models: RF-DETR S (Apache-2.0) [1], YOLO-World S and M v2 and YOLOE-11s (AGPL-3.0; measured only). GPU: Kaggle Tesla T4. CPU evaluation hosts: Kaggle Intel Xeon 2.20 GHz (AVX2, no AVX-512, no VNNI) and one AMD EPYC 7B12. Phone: TECNO CE7j (MediaTek mt6768, 2 cores at 2.0 GHz and 6 at 1.7 GHz, 5.9 GB RAM, Android 11). Three more phones, a Samsung Galaxy A07 (MediaTek MT6789), A36 (SM6475) and A26 (Exynos 1380), are used only for the accuracy check of Section 5.3 of the article.

**Where each number comes from.** Accuracy, simulation and latency do not share a model, split and runtime throughout. The pairings are as follows.

- *Calibration studies (Section 5.1 of the article):* YOLO-World S as static-INT8 TFLite files, scored on Kaggle x86 CPU hosts with TFLite kernels, on the first 1,000 minival images with at most 300 detections, and on the full minival set for Section 5.1 of the article.
- *Vocabulary studies (Section S3 and Section S4):* FP32 models on GPU or CPU, with INT8 latency for the same vocabularies measured on the phone.
- *Second family (Section S6 and Section S9):* OWLv2 and YOLO-World in a PyTorch simulation of INT8 weights and activations. It does not model integer arithmetic, and OWLv2 uses 250 evaluation images.
- *Latency (Section 6 of the article and Section S8):* one phone, one SoC, with the TFLite benchmark binary. Accuracy for those files comes from the x86 hosts, except one file on the phone's arm64 CPU (Section S5).
- *Other phones (Section 5.3 of the article):* three phones, 10 to 50 images per model, one cold run each. They check direction only.

Gaps remain: there is no on-phone accuracy for the full set, no TFLite build of OWLv2, and the simulation does not reproduce the bad-draw spread of the TFLite files.

**Table S1.** Accuracy (AP, %). RF-DETR S is trained on COCO classes and cannot take a 1,203-class vocabulary. LVIS columns are Fixed AP with multi-label NMS, 1,000 detections per image, as in the YOLO-World and YOLOE papers; for YOLO-World S our values are within 0.5 AP of those published for YOLO-Worldv2-S. LVIS for YOLOE-11s is not reported because our run did not reproduce the published value.

| Model | COCO AP | LVIS AP | AP$_r$ | AP$_c$ | AP$_f$ |
|---|---|---|---|---|---|
| RF-DETR S | 52.8 | n/a (closed set) | – | – | – |
| YOLO-World S | 37.0 | 24.1 | 17.6 | 22.2 | 26.9 |
| YOLOE-11s | 33.1 | – | – | – | – |

**Table S2.** Latency per image on the phone (4 threads; YOLO-World S: 80-class model, CPU median of 3, GPU one run; RF-DETR S: single runs). “Partial”: 663 of 1,437 nodes on the GPU delegate; `GATHER_ND` and `TOPK_V2` fall back to the CPU. T4 numbers are raw PyTorch forward passes without post-processing. NNAPI failures are `ANEURALNETWORKS_BAD_DATA`.

| Model (FP32) | CPU (ms) | GPU (ms) | NNAPI | T4 (ms) |
|---|---|---|---|---|
| RF-DETR S | 2086 | 1515 (partial) | fails | 24.3 |
| YOLO-World S | 986 | 854 | fails | 11.1 |

**Work outside the network on the main phone.** A single-threaded Java program ran on 20 COCO images, five passes each, with outputs of the real network. The medians are 6.0 ms for JPEG decoding, 14.8 ms for resizing with padding, and 2.8 ms for box decoding and NMS at a score threshold of 0.25 (10.4 ms at 0.001, the threshold used for AP). The total is 24 ms (95th percentile 36 ms) at 0.25 and 33 ms at 0.001.

## S3 Prompt count: accuracy on a fixed set of classes

Accuracy can also change when more prompts are present, even if only the same classes are scored. *Setup.* FP32 PyTorch on a Mac CPU, confidence 0.001, NMS IoU 0.7, at most 1,000 detections per image (a rerun with 10,000 is described at the end of this section). We froze an evaluated set $E$ of 80 LVIS classes with ground truth in both splits before any scored run (2 rare, 28 common and 50 frequent, so AP$_r$ is not interpretable). The vocabularies $V_n$ with $n\in\{80,160,320,640,1203\}$ are nested: $V_n$ is $E$ plus the first $n-80$ classes of a fixed random permutation of the other 1,123 classes, with three independent permutations for $n\in\{160,320,640\}$. Two decoding paths come from one forward pass. "STD" runs multi-label NMS over all $V_n$ classes and then keeps the detections of $E$ classes. "CTRL" drops the non-$E$ class scores before NMS. The neck is still conditioned on all of $V_n$, so CTRL differs from STD only in decoding, and the two coincide at $n=80$. The metric is $\mathrm{AP}_E$, the mean per-class Fixed AP [2] over the 80 classes (per-class top 10,000 detections per split), and $\Delta\mathrm{AP}(n)=\mathrm{AP}_E(V_n)-\mathrm{AP}_E(V_{80})$. The two splits are 1,000 images each ("tune" is positions 0–999 and "test" positions 1,000–1,999 of the seed-0 random order of the minival). Intervals are 95% paired bootstrap over images (1,000 resamples, one weight set shared by every configuration), so they reflect image sampling only. The study was pre-registered. Sanity checks passed. STD equals CTRL at 80 prompts. STD at 1,203 prompts equals the earlier name-prompt detections restricted to the 80 classes (34.82 against 34.82 on tune; 32.10 against 32.11 on test). The lvis-api agrees with the in-house evaluator to 0.005 AP.

**Table S3.** AP over the 80 fixed classes (FP32, Fixed AP, 1,000 images per split): the 80-prompt row is AP; other rows are the change from it (draw-averaged for 160–640; 95% paired-bootstrap intervals over images).

| Prompts | tune STD | tune CTRL | test STD | test CTRL |
|---|---|---|---|---|
| 80 | 36.35 | 36.35 | 35.22 | 35.22 |
| 160 | $-0.32$ [$-1.24$, $+0.17$] | $-0.06$ [$-0.95$, $+0.41$] | $-0.49$ [$-1.07$, $-0.25$] | $-0.41$ [$-1.00$, $-0.17$] |
| 320 | $-0.42$ [$-1.45$, $+0.16$] | $+0.10$ [$-0.89$, $+0.66$] | $-1.48$ [$-2.18$, $-0.66$] | $-1.05$ [$-1.66$, $-0.22$] |
| 640 | $-1.10$ [$-2.65$, $-0.40$] | $-0.14$ [$-1.56$, $+0.43$] | $-2.38$ [$-3.54$, $-1.38$] | $-1.34$ [$-2.24$, $-0.30$] |
| 1,203 | $-1.53$ [$-3.95$, $-0.85$] | $-0.58$ [$-2.49$, $+0.15$] | $-3.11$ [$-4.45$, $-1.91$] | $-1.46$ [$-2.47$, $-0.24$] |


Larger vocabularies lowered AP on the same 80 classes: $-1.53$ AP at 1,203 prompts on tune and $-3.11$ on test. The intervals exclude 0 and lie outside the pre-registered $[-0.5,+0.5]$ band, so the null rule did not trigger, and the expected decline at 1,203 prompts in $[-4,-1]$ AP was met on both splits. The decline is not shown to be monotone: on tune the 160 and 320 intervals include 0, so the formal monotone-scaling claim is not met. The draw of added classes matters at single steps (STD $\mathrm{AP}_E$ spans up to 0.7 AP over the three draws at 160 prompts on tune and 0.9 AP at 320 on test), so the expected draw spread below 0.5 AP was not met.

*Decoding path.* The CTRL path loses less than STD. At 1,203 prompts its loss is 0.58 AP on tune (interval includes 0) and 1.46 AP on test (interval excludes 0), 38% and 47% of the STD loss as ratios of point estimates. The STD and CTRL intervals on test overlap ($[-4.45,-1.91]$ and $[-2.47,-0.24]$), so we do not claim that the two losses differ. CTRL compares two decoding paths of one forward pass, so it is not a neck ablation. The pre-registered statement that CTRL would reproduce at least half of the gap was not met as worded.

*Detection cap.* We reran both decoding paths on the same two splits with the per-image cap raised from 1,000 to 10,000 detections. At the 1,000 cap the rerun reproduces the stored values (80 prompts and 1,203 prompts: tune 36.35 and 34.82, test 35.22 and 32.10). On test, the STD drop at 1,203 prompts is $-3.11$ AP at the 1,000 cap (interval $[-4.45,-1.91]$) and $-1.62$ at 10,000 ($[-2.67,-0.38]$). Raising the cap therefore removes about half of the drop, and about 1.6 AP is left, with an interval that still excludes 0. On tune the STD drop goes from $-1.53$ to $-0.93$ ($[-2.82,-0.19]$). The CTRL drop on test barely moves ($-1.46$ at 1,000 and $-1.48$ at 10,000), so with the higher cap STD and CTRL lose nearly the same amount on test. At 320 prompts the STD drop on test is $-1.50$ at 1,000 and $-1.11$ at 10,000, and the second interval ($[-1.82,0.21]$) includes 0. The rerun has one draw of added classes at each intermediate size, no interval is attached to the difference between caps, and 10,000 is a higher cap, not an unlimited one.

## S4 Prompt count: a second detector and a second dataset

*Design.* We repeated the scaling study with OWLv2 (base, patch 16, ensemble checkpoint; Apache-2.0) [3], whose image encoder does not see the text queries, so each class score depends on that class only. We used the same 80 evaluated classes, nested vocabularies, splits, decoding paths and analysis code as in Section S3. We also ran a second dataset, the Open Images V7 validation set [4] (boxes CC BY 4.0, images CC BY 2.0). For Open Images we drew 2,000 unrotated validation images with seed 0 (tune and test as before), 80 evaluated leaf classes, and vocabularies of 80, 160, 320 and 601 prompts (all boxable classes). As in the Open Images challenge, classes without a verified image-level label in an image are ignored. The prompt is "a photo of a {name}". Hypotheses, decision rules and one amendment were written before any AP was computed. The amendment lowers the box-count threshold for choosing the evaluated classes, because 80 classes with at least 5 boxes per split do not exist in 2,000 images. OWLv2 was run in FP32 on a Mac, and we made no INT8 build. The released OWLv2 ensemble checkpoint was fine-tuned on LVIS base-category annotations, so its LVIS numbers are not zero-shot and are not comparable with YOLO-World's.

**Table S4.** OWLv2, FP32. AP$_E$ at 80 prompts, then the change in AP$_E$ at the largest vocabulary (95% paired-bootstrap interval over images). STD and CTRL are the decoding paths of Section S3; cap is the per-image detection limit.

| Dataset, split (largest vocabulary) | AP$_E$ at 80 | STD, cap 1,000 | STD, cap 10,000 | CTRL, cap 1,000 |
|---|---|---|---|---|
| LVIS, tune (1,203 prompts) | 57.36 | $-1.02$ $[-1.32,-0.67]$ | $0.00$ $[-0.04,0.03]$ | $0.00$ |
| LVIS, test (1,203 prompts) | 56.24 | $-0.85$ $[-1.57,-0.52]$ | $-0.03$ $[-0.13,-0.00]$ | $0.00$ |
| Open Images, tune (601 prompts) | 54.37 | $-0.09$ $[-0.14,-0.06]$ | $0.00$ $[-0.00,0.00]$ | $0.00$ |
| Open Images, test (601 prompts) | 50.01 | $-0.63$ $[-1.52,-0.08]$ | $0.01$ $[-0.01,0.02]$ | $0.00$ |

*Results.* On LVIS the STD drop at 1,203 prompts is $-1.02$ $[-1.32,-0.67]$ AP on tune and $-0.85$ $[-1.57,-0.52]$ on test. On Open Images the STD drop at 601 prompts is $-0.09$ $[-0.14,-0.06]$ AP on tune and $-0.63$ $[-1.52,-0.08]$ on test, smaller but present. In both cases CTRL, which drops distractor scores before the cap, is unchanged at every vocabulary size (Table S4). With the cap lifted to 10,000 the penalty is gone: on LVIS the STD change at 1,203 prompts is $0.00$ on tune and $-0.03$ on test, and on Open Images the change at 601 prompts is $0.00$ on tune and $0.01$ on test. The Open Images drop is small on tune and larger on test. We did not investigate why, and AP$_E$ there rests on classes with few boxes. For YOLO-World S the changes were $-1.53$ and $-3.11$ AP at the same cap and $-0.93$ and $-1.62$ at 10,000.

*Reading.* All pre-registered hypotheses held (G0 to G3 of the pre-registration). The penalty at the 1,000 cap reproduces for a second family on a second dataset. It is nearly absent at the 10,000 cap, and CTRL shows no loss. For OWLv2 the whole vocabulary penalty is therefore a detection-cap effect: distractor detections take per-image slots that evaluated classes would otherwise fill. For YOLO-World the cap explains about half of the test loss and the other half remains. That remainder is absent here, which fits the reading that it comes from features conditioned on the larger vocabulary (the neck of YOLO-World). But the two detectors also differ in architecture, training data and score calibration, so this is consistent with that reading and not a test of it. The lesson for reporting is to state the cap and to score a fixed class set with the vocabulary size varied.

## S5 Kernel paths, a collapse that did not reproduce, and its likely cause

Our first static-INT8 results reported that full INT8 of YOLO-World S collapses to 0.03–0.04 AP. Re-evaluating the same files in clean processes gave 27.6 (default interpreter) and 27.54 (reference kernels), so the 0.04 figure came from evaluating in a process that had imported TensorFlow, and we withdraw it. A second observation survived that correction. On one Kaggle Xeon host the default XNNPACK interpreter gave collapsed APs for static-INT8 files whose reference-kernel AP was sensible. Four calibration builds scored 0.46–2.95 AP against 31.73–38.46 under reference kernels, and an LVIS file scored 0.12 against 22.64 under the optimised built-in kernels. We took this for a kernel or CPU effect.

A pre-registered kernel matrix did not bear this out. On 500 LVIS images the same INT8 file scored 34.36 AP with XNNPACK and 34.18 with reference kernels on each of four x86 hosts, and 34.43 with XNNPACK on the phone. No host collapsed. The hosts of that matrix used LiteRT 2.3.0. We had not recorded the library version of the collapsed runs.

A later check points to the engine release. Table S25 gives four static-INT8 files under 17 LiteRT releases on one x86 host. Releases 2.0.2 to 2.1.2 fail with XNNPACK, and the built-in kernels of the same releases do not. The failure comes from the integer matrix product (`BATCH_MATMUL`) when the second matrix has a nonzero zero point: of 48 one-operation models, the 24 with such a zero point were wrong and the other 24 were right. Other runs of the same period as the collapse recorded release 2.1.2, and the size of the loss matches. This is the likely cause. It cannot be confirmed, because the collapsed runs recorded no version.

**Table S25.** AP on 100 LVIS images by LiteRT release (x86, XNNPACK unless stated; FP32 37.5).

| Release | Min/max, 8 images | MER, 128 | Min/max, 128 (bad draw) | 99.99th percentile, 128 | MER, 128, built-in kernels |
|---|---|---|---|---|---|
| 1.1.2, 1.2.0, 1.3.0, 1.4.0 | 35.9 | 36.1 | 31.4 | 35.8 | 36.6 |
| 2.0.2, 2.0.3, 2.1.0, 2.1.1, 2.1.2 | 2.0 | 3.7 | 0.5 | 7.3 | 36.5 |
| 2.1.3, 2.1.4, 2.1.6, 2.2.0, 2.3.0, 2.4.1 | 35.5 | 36.4 | 31.0 | 35.3 | 36.5 |
| 2.1.5 | 35.5 | not loaded | 31.0 | not loaded | 36.5 |
| 2.5.0 | 35.5 | 36.2 | 31.1 | 35.3 | 36.5 |

The practical lesson is to evaluate every static-INT8 file with at least two kernel paths, record host flags and library versions, and re-run a fixed canary file in each session. Section S12 gives the matrix, the phone runs and a test for integer saturation.

## S6 Simulated INT8: second detector and further range rules

*Why a simulation.* The TFLite pipeline above has no recipe for OWLv2 (a ViT with 3,600 tokens at 960 px) and no route for MSE or entropy ranges. We therefore ran a simulated W8A8 quantiser in PyTorch on an L4 GPU for both detectors. Weights are int8 per channel. Activations are int8 per tensor at the input of every convolution (YOLO-World, plus the six head outputs) or every linear layer and the patch convolution (OWLv2). Heads, attention matmuls and elementwise operations stay float. The calibration draws are those of Section 5.1 of the article (10 draws at 8 and 128 images, 5 at 32), and all estimators share each draw. AP is the official LVIS AP with 1,203 prompts and 300 detections on the first 500 (YOLO-World) or 250 (OWLv2) minival images, so the intervals below cover draws only (Table S5). Two further range estimators are added to Section 5.1 of the article: MSE (the clip pair that minimises rounding plus clipping error on a pooled histogram) and entropy/KL (TensorRT style). The study was pre-registered with one amendment before the main run. A first KL implementation had collapsed in a pilot, so we replaced it by the standard form, and we cut the evaluation sets to fit the budget. Nothing here simulates integer accumulation, so these AP values are not comparable with Table S18.

**Table S5.** Simulated W8A8 AP over calibration draws: mean, SD and worst single draw (10 draws at 8 and 128 images, 5 at 32; "–": not run). FP32 reference through the same code: 30.93 AP (YOLO-World S, 500 images) and 56.87 AP (OWLv2, 250 images).

| Detector, eval | $n$ | Statistic | min/max | MER | EMA | p99.9 | MSE | KL |
|---|---|---|---|---|---|---|---|---|
| YOLO-World S, 500 imgs | 8 | mean | 30.77 | 31.08 | 31.16 | 29.30 | 30.98 | 0.10 |
|  |  | SD | 0.26 | 0.22 | 0.35 | 0.20 | 0.21 | 0.20 |
|  |  | worst | 30.38 | 30.66 | 30.51 | 28.99 | 30.64 | 0.00 |
|  | 32 | mean | 30.94 | 30.81 | 30.88 | 29.43 | 31.06 | 0.02 |
|  |  | SD | 0.23 | 0.16 | 0.11 | 0.09 | 0.07 | 0.05 |
|  |  | worst | 30.60 | 30.58 | 30.73 | 29.33 | 30.98 | 0.00 |
|  | 128 | mean | 30.71 | 30.92 | 30.97 | 29.46 | 30.95 | 0.14 |
|  |  | SD | 0.25 | 0.14 | 0.14 | 0.14 | 0.26 | 0.21 |
|  |  | worst | 30.33 | 30.70 | 30.70 | 29.21 | 30.67 | 0.00 |
| OWLv2 B/16, 250 imgs | 8 | mean | 48.58 | 49.08 | – | – | 44.74 | 36.90 |
|  |  | SD | 0.35 | 0.30 | – | – | 0.89 | 1.37 |
|  |  | worst | 47.92 | 48.52 | – | – | 43.22 | 33.83 |
|  | 32 | mean | 48.06 | 49.08 | – | – | 44.44 | 37.94 |
|  |  | SD | 0.19 | 0.35 | – | – | 0.73 | 0.88 |
|  |  | worst | 47.90 | 48.72 | – | – | 43.83 | 37.17 |
|  | 128 | mean | 47.75 | 48.96 | – | – | 44.75 | 38.54 |
|  |  | SD | 0.39 | 0.35 | – | – | 0.60 | 0.99 |
|  |  | worst | 47.05 | 48.21 | – | – | 43.62 | 37.11 |

*YOLO-World S: the TFLite effect is not reproduced.* For the five draws whose TFLite min/max AP is stored per draw (seeds 5 to 9, $n{=}128$), simulated and TFLite AP have a Spearman correlation of 0.70. But the size of the effect is lost: simulated AP lies between 30.47 and 31.22, and TFLite AP between 21.83 and 27.21. There is no size trend either: 8 minus 128 images is $0.06$ AP (95% CI $[-0.12,0.25]$).

MER gains $0.21$ AP over min/max at 128 images ($[0.04,0.35]$, 8 of 10 draws), far below the $+3.00$ of the TFLite study. At 32 images both min/max and MSE come out ahead of MER, though only the MSE interval excludes 0 (Table S14). At 8 and 128 images MER and MSE are level. The 99.9th-percentile estimator is 1.46 AP below MER at 128 images. Entropy (KL) ranges collapse the detector (mean AP 0.14). We read this as a verdict on our implementation, not on entropy calibration (Section S11).

*OWLv2: the direction carries over, at a smaller size.* OWLv2 B/16 loses far more than YOLO-World to per-tensor W8A8. FP32 scores 56.87 AP on the first 250 images, and min/max ranges bring it down to between 47.75 and 48.58. The size trend is present but small: 8 minus 128 images is $0.83$ AP ($[0.55,1.09]$). No bad-draw tail like the TFLite one appears, and the worst draw at 128 images is 47.05.

MER gains at every size, up to $1.21$ AP at 128 images ($[0.94,1.46]$, 10 of 10 draws). There it also beats MSE by $4.21$ AP and KL by $10.42$, with the same sign at 8 and 32 images (Table S14). Of the pre-registered rules, H1 (size trend) fails on YOLO-World and holds on OWLv2, H2 (MER gain) holds on both, and MER is beaten only by MSE at 32 images on YOLO-World. The simulation therefore supports the claim that MER is a safe default against the stronger range estimators tried, and supports the size trend only on OWLv2. It does not support the large draw variance seen with TFLite files, which we cannot attribute to ranges alone.

*Stronger baselines.* We also tried 99.99th-percentile ranges and AdaRound-style learned rounding on a subset of the same draws (Section S11). On YOLO-World S the percentile ranges are level with MER, and learned rounding loses AP in every draw. On OWLv2 the percentile ranges fall 6.80 to 7.78 AP short of MER. The best rounding cell is 0.35 AP above it, which our rule does not count as a gain because the draws disagree in sign. With three OWLv2 draws these results are descriptive.

## S7 Other measurements

These results either predate the calibration studies, used one draw or one build, did not reach a conclusion, or are side results of Section 5 of the article. They are kept short so that others do not have to repeat them. Numbers are as in the result files named in the repository trace.

**Recipe ladder for full INT8 of YOLO-World S.** Each row of Table S6 uses one calibration draw (first 500 COCO val2017 images, 80-class vocabulary, reference kernels). Cutting the graph before the box decoding lifted full INT8 from 27.54 to 33.01 AP, and the float tail itself loses nothing (41.94 AP on FP32 outputs). A float contrastive head and a short quantisation-aware fine-tune recovered more, but the best row is still 5.6 AP below FP32. 16-bit activations gave 41.3 AP but take 25.4 s per image because XNNPACK has no 16-bit-activation kernels. That AP comes from the period of the unreproduced collapse and was not re-evaluated. Selective float fallback, percentile clamping and float denylists did not beat the cut graph. A PyTorch fake-quantisation simulation scores 39.1–40.3 AP, 6 to 7 AP above the real TFLite cut model. We did not isolate the gap.

**Table S6.** Recipe ladder for YOLO-World S on the first 500 COCO val2017 images. The 339 ms covers the INT8 model only; the float tail takes 20.2–26.8 ms per image on a Kaggle CPU.

| Variant | AP | Size (MB) | Phone CPU (ms) |
|---|---|---|---|
| FP32 | 41.94 | – | 986 |
| Dynamic INT8 | 40.65 | 12.9 | 479 |
| Full INT8 | 27.54 | – | – |
| + cut before box decoding, float tail | 33.01 | 13.0 | 339 |
| + float contrastive head | 35.16 | – | 323 |
| + quantisation-aware fine-tune (450 steps, distillation from FP32, learned clamps) | 36.38 | – | 391 |
| 16-bit activations, 8-bit weights | 41.3 | – | 25,400 |

**Repeated calibration of the float-head build.** The best row of Table S6 before fine-tuning comes from one min/max calibration. We calibrated that build again on six image sets with both range rules and scored it on the same 500 images with the reference kernels (Table S26). The calibration images are disjoint from the test images. MER is better on all six sets. The optimised built-in kernels, run for the COCO set only, give 33.23 and 41.20 AP. FP32 scores 41.94 on these images and dynamic INT8 40.65. The new min/max file with COCO images scores 1.80 AP below the row in Table S6, which was made with an earlier export.

**Table S26.** YOLO-World S with float decoding and class head, first 500 COCO val2017 images, 80 prompts. Gain: MER minus min/max.

| Calibration images | AP, min/max | AP, MER | Gain | AP50, min/max | AP50, MER |
|---|---|---|---|---|---|
| 300 COCO images | 33.36 | 41.22 | 7.86 | 44.86 | 56.66 |
| 128 LVIS images, draw 0 | 33.81 | 40.60 | 6.79 | 46.23 | 55.87 |
| 128 LVIS images, draw 1 | 37.54 | 40.65 | 3.11 | 51.53 | 55.84 |
| 128 LVIS images, draw 2 | 32.88 | 40.57 | 7.69 | 44.74 | 55.70 |
| 128 LVIS images, draw 3 | 33.35 | 40.87 | 7.52 | 45.40 | 56.52 |
| 128 LVIS images, draw 4 | 34.82 | 40.76 | 5.94 | 46.88 | 55.75 |
| Mean of six | 34.29 | 40.78 | 6.48 | 46.61 | 56.06 |

**Mixed precision on the full minival did not pay.** Keeping the 5 or 10 most sensitive transferable layers in float gains $+0.19$ (CI 0.07 to 0.37) and $+0.17$ (0.01 to 0.34) AP over MER on the same three draws, below the pre-registered bar of 0.5 AP. It costs $+8.6\%$ and $+16.1\%$ model-only phone latency (365.8, 397.4 and 424.7 ms) and $+2.1$ and $+2.4$ MB. Against FP32 on those draws, MER with 5 or 10 layers in float is still 0.61 and 0.63 AP below.

**INT8 damage to rare categories.** On the full minival (Section 5.1 of the article), the relative loss of MER against FP32 is 12.5% for AP$_r$, 2.7% for AP$_c$ and 3.6% for AP$_f$ (point estimates), which we treat as suggestive only. The ratio of the rare drop to the overall drop is 3.29 (95% interval $-0.78$ to $5.41$), which includes 1. MER does not reduce the tail drop more than the head drop (difference of reductions $+0.025$, interval $-0.087$ to $+0.162$). Tail damage is *not established*.

**A per-prompt latency model.** Over the three vocabulary sizes $N$ of Section 4.2 of the article the phone latency is close to linear, $t(N)\approx t_0+cN$. Lines through the 80- and 1,203-prompt points give $t_0\approx 324$ ms and $c\approx0.042$ ms per prompt for the INT8 graph (the 300-prompt point lies within 1 ms) and $c\approx0.14$ ms for the FP32 graph (two points only). For the class matmul alone, $c\approx0.82$ ms in float and $c\approx0.17$ ms in INT8. The isolated matmul slopes exceed the whole-graph slopes, so micro-benchmarks do not add up to graph latency. The model is used only within 80–1,203 prompts.

**Confidence-gate thresholds across INT8 builds.** A pre-registered study tested a group-conditional confidence gate calibrated on FP32 detections against INT8 detections for 6,682 LVIS images ($\alpha=0.10$). FP32-calibrated thresholds required recalibration on all 4 scale-matched min/max builds (excess silent error up to $+0.43$ for rare detections on the three typical draws, $+0.56$ on the bad draw) and on none of 3 scale-matched MER builds. A fourth MER build whose scales differed from the committed dump (20 of 375 tensors) did require it and is excluded, so MER builds are not shown never to need recalibration.

**Detector-side levers (FP32 YOLO-World S v2, 1,203 prompts; 1,000 tuning and 1,000 test LVIS minival images).** A fitted per-group score offset, a rare quota and a per-class cap gave no gain on test. Class-name prompts were not beaten by any of six variants (templates lose 3.9 to 4.6 AP on test, definitions 6.7 to 12.4). The detection budget is what moved AP: 1,000 detections give 3.45 AP more than 300 (95% percentile CI 3.08 to 4.32). Score floors and per-class NMS IoU of 0.5–0.7 are flat, and class-agnostic NMS is harmful (14.6 against 32.4 AP).

**A MAC-based latency predictor (fails the pre-registered rule).** Fitted on 16 phone medians recorded on different days, four predictors reach leave-one-model-out MAPE of 66 to 731% and Spearman $-0.04$ to $0.51$, which fails the rule (MAPE $>20$% or $\rho<0.8$). The A16W8 graph runs in 25,380 ms against 419 to 827 predicted. A MAC predictor is at most a pre-filter, and the precision and kernel path must be a feature.

**Other negative results.** Percentile and EMA estimators were not better than MER (Section 5.1 of the article). NNAPI failed for the two FP32 models tested and for YOLO-World S INT8 with the same error (a MobileNetV1 smoke test ran on it). The GPU delegate beat FP16 on the CPU for no model, and both modes broke RF-DETR S (Section 6 of the article). Keeping the attention operators in float gave no gain and was slower on the phone (530 against 375 ms at 1,203 prompts). A CLIP verification cascade (294 ms per crop on the phone) is not carried into this version.

**Study design overview.** Table S7 lists the design of every experiment: model, precision, runtime, evaluation images, detection cap and vocabulary, calibration draws and the main finding.

**Table S7.** Study design overview. R: real integer execution of TFLite files; S: simulated INT8 in PyTorch (no integer arithmetic); no mark: float (FP32) model. D: descriptive or small-sample, no firm effect size. "det." is the per-image detection cap; "Draws" are independent calibration draws.

| Experiment (section) | Detector, precision | Runtime, device | Images | Cap, vocabulary | Draws | Key finding |
|---|---|---|---|---|---|---|
| Section 5.1 of the article Calibration size and range [R] | YOLO-World S v2, static INT8 TFLite | x86 Xeon, TFLite kernels | LVIS minival, first 1,000 | 300 det.; 1,203 prompts | 10 per size (1 to 128 images) | MER gains $+3.00$ AP at 128 images |
| Section 5.1 of the article Full minival [R] | YOLO-World S v2, static INT8 TFLite | x86 CPU; phone latency only | LVIS minival, all 4,809 | 1,000 det.; 1,203 prompts | 5 (3 for mixed precision) | MER beats min/max by $+2.05$ AP; $-0.91$ below FP32 |
| Section 4.2 of the article Vocabulary latency [R] | YOLO-World S, INT8 and FP32 graphs | TECNO CE7j CPU, 4 threads | no accuracy | 80, 300, 1,203 prompts | median of 3 runs | INT8 graph takes 327 to 375 ms |
| Section S3 Vocabulary and AP | YOLO-World S v2, FP32 | Mac CPU, PyTorch | LVIS minival, 1,000 per split | 1,000 and 10,000 det.; 80 to 1,203 | 3 draws at 160 to 640 | STD loses $-3.11$ AP; the cap explains half |
| Section S4 Second detector, dataset | OWLv2 B/16, FP32 | Mac; LVIS and Open Images | 1,000 per split | 1,000 and 10,000 det.; 80 to 1,203 (601) | as above | Penalty vanishes at the 10,000 cap |
| Section 6 of the article RF-DETR S operators [R] | RF-DETR S, FP32, FP16, dynamic INT8 | TECNO CE7j CPU and GPU | COCO val2017, first 500 | COCO classes | median of 3 runs; AP on the phone, 100 and 500 images | GPU delegate and FP16 faster than FP32 CPU, both at 0 AP |
| Section S8 Delegate blockers [R, D] | RF-DETR S, YOLO-World S | TECNO CE7j GPU delegate | micro-models | – | – | Constant-operand `BATCH_MATMUL` blocks the GPU |
| Section S5 Kernel paths [R] | YOLO-World S v2, static INT8 TFLite | 4 x86 hosts; phone arm64 CPU | LVIS minival, first 500 | 1,203 prompts | 1 file; 3 runs per arm | Earlier collapse not reproduced |
| Section S6 Second family, simulated [S] | YOLO-World S, OWLv2 B/16, W8A8 | L4 GPU, PyTorch | first 500 and 250 minival | 300 det.; 1,203 prompts | 10 at 8 and 128; 5 at 32 | TFLite effect not reproduced; MER gain $0.21$ and $1.21$ AP |
| Section 5.3 of the article More phones [R, D] | YOLO-World S, static INT8 TFLite | Galaxy A07, A36, A26 CPU | LVIS subset, first 50 (A07), 10 | 1,203 prompts | 4 builds, 1 run each | Phone and x86 AP differ by 0.0 to 1.1 |
| Section S9 Repeatability [S, D] | YOLO-World S, W8A8 | L4 GPU, PyTorch | first 500 minival | as in Section S6 | 20 at 8 images | MER minus min/max $0.21$ AP; no bad draw |
| S10.1 Vocabulary shift [R, D, inconclusive] | YOLO-World S v2, static INT8 TFLite | x86 CPU, OPT kernels | LVIS minival, first 1,000 | 300 det.; 4 calibration, 3 deployment vocabularies | 5 | Inconclusive; penalty $+0.65$ AP |

**One INT8 file in two other engines.** The choice of engine can matter as well. We ran one INT8 file of RF-DETR S through two other engines on an x86 server, with 100 COCO images. Sixteen releases of ONNX Runtime (1.17.3 to 1.32.0) scored 57.7 to 58.3 AP. Eight releases of OpenVINO (2024.1 to 2026.5.1) scored 50.4 to 51.5, and a ninth refused to load the file. The floating-point model scored 61.0 in both engines. With only the last convolution before the decoder in INT8, OpenVINO 2026.5.1 lost 8.1 AP, about as much as with the whole file. The server's processor lacks the VNNI instructions for 8-bit arithmetic, and OpenVINO documents overflow in INT8 models on such processors [5]. A quantised YOLOv12 that detects nothing is in its public issue list [6]. Weights limited to 7 bits, the documented remedy, did not reduce the loss here, so we cannot name the cause. The comparison rests on one INT8 file, 100 images and one type of server processor.

## S8 Which operator blocks which delegate

**RF-DETR S: tanh-GELU and a GPU-delegable graph.** Replacing the 12 `Erf`-based GELU activations by the tanh approximation changes AP on the first 500 COCO images from 55.05 (original ONNX) to 55.09 (ONNX) and 55.09 (TFLite FP32). The converter then also produces FP16 and dynamic-range INT8 models (Table S8). On the phone, FP16 arithmetic halves the CPU latency (2,235 to 1,025 ms), and dynamic INT8 with FP16 arithmetic reaches 861 ms. The GPU delegate behaves differently for this model: only 35 of 1,412 nodes are offloaded, in 3 partitions, and GPU latency (2,424 ms) is above CPU latency. The logged reasons are in Table S9.

A second rewrite (rank-4 tensors only, no 64-bit integer operations, constant-operand `BATCH_MATMUL` turned into `FULLY_CONNECTED` or made runtime-valued) gives a model of 1,267 nodes, all accepted in one GPU partition. ONNX outputs agree with the original to $6.2\times10^{-5}$ (maximum absolute difference of logits), and AP is 55.05 (ONNX) and 55.09 (TFLite CPU). The GPU delegate initialises and runs in 1,318 ms (median of the raw repeat, reps 1,309–1,326 ms). That is a 1.64$\times$ speed-up over 2,167 ms for FP32 CPU, and CPU with FP16 arithmetic is faster still (1,026 ms), but both modes return no usable output on the phone (Section 6 of the article). A per-block micro-benchmark attributes little of the time to the transformer parts (12 MLP blocks 47 ms, 12 attention blocks 70 ms, 3 deformable-attention blocks 38 ms, selection 15 ms). The remainder is presumably backbone convolution, which we did not profile. Dynamic INT8 of the GPU-delegable graph is not GPU-delegable (159 of 1,267 nodes, 3 partitions).

**Table S8.** RF-DETR S after the `Erf`$\rightarrow$tanh-GELU change, first 500 COCO val2017 images (AP differs from the 52.8 of Table S1, which uses all 5,000; compare only within one image set), 512 px input. Phone medians of 3 runs of 15, 4 threads. The GPU-delegable model is a separate graph rewrite measured in a different session. Dynamic-INT8 GPU latency is for the partially delegated tanh model. AP is from x86 hosts. An asterisk marks modes whose outputs on the phone were scored and found broken (Section 6 of the article); the FP16 and GPU runs of the first row were not scored.

| RF-DETR S (tanh-GELU) | AP | Size (MB) | CPU (ms) | CPU+FP16 (ms) | GPU (ms) |
|---|---|---|---|---|---|
| FP32 | 55.09 | 115.6 | 2,235 | 1,025 | 2,424 (35/1,412 nodes) |
| FP16 weights | 55.11 | 58.6 | – | – | – |
| Dynamic INT8 | 54.94 | 32.4 | 1,343 | 861$^{*}$ | 1,311 |
| GPU-delegable FP32 | 55.09 | – | 2,167 | 1,026$^{*}$ | 1,318$^{*}$ (1,267/1,267 nodes) |

Table S9 collects every blocker we logged for RF-DETR S and YOLO-World S, the stage at which it appears, and the workaround. Two observations are reusable beyond this model.

*Rule for constant-operand `BATCH_MATMUL`.* The TFLite GPU delegate rejects a `BATCH_MATMUL` with a constant operand at initialisation ("Not supported batched mat mul case", reproduced in micro-models). Runtime-by-runtime batched matmuls (3D and 4D, batch up to 16) are accepted. RF-DETR S has two such sites. One is the proposal selection (a constant matrix times the encoder output), which we rewrote as a 2D constant `FULLY_CONNECTED`. The other is the self-attention value of the first decoder layer, whose input is the constant query embedding. We made it runtime-valued by adding $0\times k$. This is an empirical rule for one delegate version on one phone, found by bisection on micro-models, and not documented behaviour.

*Accepted-node counts do not show initialisation.* An intermediate build had 1,004 of 1,277 nodes accepted in 2 partitions and still failed to initialise, on a rank-3 constant `CONCATENATION` and two broadcast `ADD`s ($(1,300,256)+(300,256)$). Both were fixed in the final graph. Delegate logs should therefore report initialisation status next to the accepted and total node counts and partition count.

**Table S9.** Blockers observed, by runtime. The `GATHER_ND`/`TOPK_V2` fallback also applies to the original RF-DETR S export (663 of 1,437 nodes on the GPU; Table S2).

| Blocker | Where | Effect | Workaround |
|---|---|---|---|
| `Erf` (GELU) | TFLite conversion (RF-DETR S) | no FP16 or INT8 file | tanh GELU (12 nodes) |
| rank-5 tensors, int64 operations (46 of 1,412 operators) | GPU delegate | nodes rejected | rank-4, 32-bit rewrite |
| `GATHER` with batch dims, `GATHER_ND`, `TOPK_V2` | GPU delegate | CPU fallback | absent after second rewrite |
| constant-operand `BATCH_MATMUL` | GPU delegate, init | init fails | `FULLY_CONNECTED` or runtime value |
| rank-3 constant `CONCAT`, broadcast `ADD` | GPU delegate, init (intermediate build) | init fails | fixed in final graph |
| dynamic-range INT8 weights | GPU delegate | 159 of 1,267 nodes, 3 partitions | none (CPU only) |
| FP32 YOLO-World S and RF-DETR S, INT8 YOLO-World S | NNAPI | `BAD_DATA` error | none; cause not isolated |
| 16-bit activations | XNNPACK (CPU) | 25.4 s per image | none |



## S9 Repeatability, 20 draws and tensor diagnostics in simulated INT8

*Determinism.* We ran the simulation twice, one run after the other in separate containers on an NVIDIA L4 GPU (same device identifier, PyTorch 2.6.0 with CUDA 12.4), for draws 0, 1 and 2 at 8 images and draw 7 at 128 images. We used min/max and MER ranges on 500 evaluation images (8 cells). The protocol was written before the runs, with thresholds of 0.05 AP between runs and 0.15 AP against the stored values. In every cell the detections hash to the same SHA-1 and all calibration ranges are identical in the two runs, so the AP difference is 0.00. The ranges and the AP also equal the stored values of Section S6 exactly (largest difference 0.00 AP). The simulation is therefore repeatable on one GPU model and software stack. This does not test other GPUs or library versions, and it says nothing about the phone runs.

*Twenty draws at 8 images.* We then drew 10 new sets of 8 images by the committed rule (seeds 10 to 19; the rule reproduces the ten committed draws exactly before any new AP is computed). We scored them with the same simulated pipeline on the same 500 images, giving 20 draws at 8 images. FP32 is 30.93 AP on these images. Min/max ranges give a mean of 30.82 AP (SD 0.21, worst draw 30.38), and MER ranges give 31.03 (SD 0.19, worst 30.66). The paired difference MER minus min/max is $0.21$ AP over the 20 draws (95% percentile bootstrap interval $0.10$ to $0.33$, MER higher in 14 of 20 draws), $0.30$ on the first ten draws and $0.12$ on the ten new ones alone (interval $-0.01$ to $0.26$, MER higher in 7 of 10). Of the three pre-registered expectations, two held and one failed. The interval of the difference was expected to include 0, and it excludes 0 over the 20 draws, although it includes 0 on the ten new draws taken alone. No draw falls more than 1.0 AP below FP32 (the lowest min/max draw is 0.55 AP below), and the SD of min/max is below 0.5 AP (0.21). This is a simulation that does not reproduce the TFLite bad draws, and no new TFLite draws were run.

*Mechanism.* To look for a mechanism we logged three quantities for every activation quantiser: the fraction of elements outside the range, the noise-to-signal ratio of the quantisation error and the range width relative to the median per-image width. We used the first 50 evaluation images with the stored ranges of 20 draws at 8 images and 10 at 128 (descriptive, planned before the run, no threshold). At 128 images the mean clipped fraction of min/max ranges is below $10^{-6}$ in every draw, and the mean $\log_{10}$ noise-to-signal ratio is between $-3.48$ and $-3.45$ in all ten, so the simulated draws are nearly equal on these summaries. The Spearman correlation of each summary with the simulated AP of the draw is weak to moderate (absolute value up to 0.71 over both estimators and both sizes). It changes sign between cells. For example, it is $-0.49$ for the largest tensor noise at 128 images with min/max ranges and $0.34$ for the mean noise at 8 images. Draws 7 and 9, the two TFLite bad draws, rank 3rd and 2nd of 10 on mean clipped fraction and 5th and 1st on the largest tensor noise (min/max ranges), so no summary singles out both. Against the TFLite AP of the five draws that have one (seeds 5 to 9) the correlations are $-0.90$ for the clipped fraction and $0.10$ for the mean noise, which five draws cannot support. We conclude that the tensors we logged do not explain the bad draws, which keeps the explanation open: the loss may arise in operators the simulation does not quantise.

## S10 Null and withdrawn results

Four things we tried or first believed are listed in Table S10 so that a reader sees what does not stand, and none of them is counted among the findings of the article.

**Table S10.** What does not stand. Unit of resampling and counts are given in each section.

| Item | Where | Status | Why it supports no claim |
|---|---|---|---|
| Calibration-vocabulary shift | Section S10.1 | Inconclusive | The pre-registered interval neither confirmed nor excluded an effect |
| XNNPACK collapse of static-INT8 files | Section S5 | Withdrawn | Did not reproduce in a pre-registered multi-host test |
| Percentile ranges and AdaRound-style rounding | Section S6 | No gain | Neither beat the mean of per-image extremes in simulation |
| Measurements outside the main findings | Section S7 | Descriptive | Single runs or intervals spanning 0 |

### S10.1 An inconclusive study: calibration-vocabulary shift

This study asks whether an INT8 open-vocabulary graph that takes the text embedding as an input loses AP when deployed with a vocabulary other than the one it was calibrated with, and whether MER ranges reduce that sensitivity. It was pre-registered and replaces earlier single-build observations, whose class-bootstrap intervals ignored a build-to-build variation of about 3 AP on the same data (COCO-80 scored 34.92 and 31.82 AP on two calibration image sets).

Calibration vocabularies were COCO-80, 80 random LVIS names (redrawn per draw), all 1,203 LVIS names and a disjoint rare-only half (rare-A). Deployment vocabularies were all 1,203 names, the other rare half (rare-B, 12 categories, descriptive only) and the 80 COCO names (AP over the 57 LVIS categories whose name matches a COCO name). The same 5 calibration image draws ($n{=}128$, seeds 0–4) are reused across vocabularies. Evaluation is on the first 1,000 minival images sorted by image id (not the splits of Section S3), with OPT kernels and 300 detections. FP32 on these images is 30.15 (1,203 names) and 47.13 (COCO-80 names).

The *mismatch penalty* of an estimator is the average, over deployments and the calibration vocabularies other than the deployment's matched one, of AP(matched) minus AP(mismatched), paired by draw. The pre-registered rule (H-A) calls the effect present if the min/max penalty is at least 1.0 AP, its 95% bootstrap interval over draws excludes 0 and it is positive on at least 4 of 5 draws. The effect is null if the interval lies inside $[-1,1]$, and inconclusive otherwise. The MER comparison (H-B) was to be evaluated only if H-A held. Table S11 gives the cell means.

**Table S11.** Mean AP over 5 calibration draws (first 1,000 minival images sorted by id, OPT, 300 detections). SD over draws for min/max at the 1,203-name deployment is 1.78 (COCO-80), 2.43 (LVIS-80, which also varies with the 80-name draw), 0.31 (LVIS-1203) and 0.56 (rare-A).

| Deployment, estimator | COCO-80 cal. | LVIS-80 cal. | LVIS-1203 cal. | rare-A cal. |
|---|---|---|---|---|
| 1,203 names, min/max | 23.88 | 25.97 | 26.97 | 27.12 |
| 1,203 names, MER | 28.80 | 28.99 | 28.78 | 29.09 |
| COCO-80 names, min/max | 43.22 | 44.39 | 44.33 | 44.75 |
| COCO-80 names, MER | 46.79 | 46.51 | 46.73 | 46.93 |

*Pre-registered decision.* The min/max mismatch penalty is $+0.65$ AP (95% CI 0.15 to 1.20), positive on 4 of 5 draws. Neither the $+1.0$ bar nor the null interval is met, so the outcome is *inconclusive*. The 3-draw value of $+1.03$ available earlier did not hold up. For MER the penalty is $-0.41$ ($-1.53$ to $0.28$), and min/max minus MER is $+1.07$ (0.13 to 2.28), not formally evaluated.

*Post hoc, not pre-registered.* Per deployment (percentile bootstrap over the 5 draws) the penalty is $+1.31$ (CI 0.68 to 2.12, 5 of 5 draws positive) at the 1,203-name deployment, $+1.91$ (0.13 to 3.84, 3 of 5) at the rare-half deployment and $-1.27$ ($-1.83$ to $-0.43$, 1 of 5) at the COCO-80 deployment. The pre-registered $+0.65$ therefore mixes deployments of opposite sign. Taking rare-A as the matched vocabulary of the rare-half deployment gives $+1.83$ (CI 0.97 to 2.70), above the 1.0 AP bar, so the verdict depends on that definition.

*Contrasts between calibration vocabularies.* At the 1,203-name deployment with min/max, calibrating on all 1,203 names beats COCO-80 calibration by $+3.09$ AP (CI 1.55 to 3.99, 5 of 5 draws) and is level with the rare-only vocabulary ($-0.15$). Against 80 random LVIS names the gap is $+1.00$ ($-0.18$ to $2.93$) and depends on the vocabulary draw. The earlier $+1.56$ for LVIS-80 minus COCO-80 is not reproduced ($+2.09$, CI $-0.01$ to 4.08). At the COCO-80 deployment, matching does not help: COCO-80 calibration is 1.1 AP below LVIS-1203 calibration ($-1.6$ to $-0.4$). The $+3.09$ is one of nine uncorrected cell contrasts in a study whose primary outcome is inconclusive, so we give no calibration advice from it. With MER, none of these contrasts is distinguishable from zero (for example $-0.03$, CI $-0.82$ to $0.77$, for LVIS-1203 minus COCO-80 at the 1,203-name deployment). MER minus min/max is largest where min/max is worst ($+4.93$ with COCO-80 calibration, CI 3.97 to 5.94), which is the estimator effect of Section 5.1 of the article again.

*Mechanism.* The text-input scale is fixed by the calibration vocabulary (0.003410 for COCO-80, 0.003797 for LVIS-1203, 11.4% apart). But at most $3.2\times10^{-4}$ of deployment embedding elements fall outside the calibrated range, so input clipping is unlikely to be the sole cause. The planned input-range test depended on the primary rule and was not run. This result does not conflict with the scaling study: more prompts at inference lowered FP32 AP on the same classes, whereas a broader calibration vocabulary did not lower INT8 AP.

## S11 Calibration contrasts in full

This section holds the detail behind Section 5.1 of the article and Section S6. The differences in Tables S13 to S15 are paired by calibration draw.

*Size study.* Table S12 gives AP by calibration-set size. The Spearman correlation between $\log_2 n$ and AP is $-0.69$ over the 40 runs with $n\ge8$. The earlier file calibrated on 200 images scores 22.64 AP with OPT kernels, 22.74 with the reference kernels and 28.61 after re-ranging with MER. The two bad draws go from 21.50 to 28.94 and from 22.88 to 28.87 (OPT kernels).

**Table S12.** Calibration-set size under min/max ranges, YOLO-World S, reference kernels: AP over 10 draws per size on the first 1,000 LVIS minival images (FP32 30.15), and the mean of 3 draws per size on 1,000 held-out images (FP32 29.02).

| AP | 1 | 2 | 4 | 8 | 16 | 32 | 128 |
|---|---|---|---|---|---|---|---|
| Mean | 27.94 | 27.84 | 27.85 | 28.37 | 27.35 | 27.43 | 25.83 |
| SD | 0.57 | 1.13 | 0.94 | 0.63 | 1.24 | 0.54 | 1.95 |
| Worst draw | 26.87 | 25.93 | 26.27 | 26.83 | 24.65 | 26.10 | 21.83 |
| Best draw | 28.56 | 29.43 | 28.88 | 29.14 | 28.81 | 27.94 | 27.21 |
| Held-out mean | – | – | – | 27.21 | – | 26.25 | 26.09 |

*Range widths.* We dumped scale and zero-point from 64 converted files. The 233 per-tensor activation ranges that vary across runs widen with $\log_2 n$ in all of them (median Spearman 0.78). Their geometric-mean width is 1.43 times larger at $n{=}128$ than at $n{=}1$. The run-level correlation between mean log-width and AP is $\rho=-0.40$, against a pre-registered bar of $-0.5$. No tensor explains the two worst draws. Their largest per-tensor deviations are 1.33 and 1.37 times the other draws.

*Estimators.* Table S13 lists the paired gains. At 128 images the 95% interval of the MER advantage is 0.30 to 1.42 AP over EMA and 0.66 to 1.12 over the 99.9th percentile. On M the MER results are 0.05 to 0.36 AP below FP32, the worst MER draw at 128 images loses 0.38 AP against min/max, and min/max at 8 minus 128 images is $+0.69$ AP (CI $-0.43$ to $1.81$).

**Table S13.** Paired AP gain over min/max ranges in the TFLite study, per calibration size $n$. OPT kernels and the first 1,000 (S) or 500 (M) LVIS minival images unless stated. Intervals are bootstraps over draws; with 3 draws (held-out images) they only show the range.

| Comparison | $n$ | Difference | 95% CI | Draws improved |
|---|---|---|---|---|
| S, MER | 8 | $-0.01$ | $-0.40$ to $+0.36$ | 4 of 10 |
| S, MER | 32 | $+0.82$ | $+0.12$ to $+1.50$ | 9 of 10 |
| S, MER | 128 | $+3.00$ | $+1.98$ to $+4.32$ | 10 of 10 |
| S, EMA | 8 | $+0.17$ | $-0.24$ to $+0.52$ | 7 of 10 |
| S, EMA | 32 | $+0.62$ | $+0.29$ to $+0.98$ | 9 of 10 |
| S, EMA | 128 | $+2.16$ | $+1.04$ to $+3.52$ | 9 of 10 |
| S, p99.9 | 8 | $-0.32$ | $-0.62$ to $-0.01$ | 3 of 10 |
| S, p99.9 | 32 | $+0.37$ | $+0.05$ to $+0.70$ | 9 of 10 |
| S, p99.9 | 128 | $+2.11$ | $+1.10$ to $+3.43$ | 10 of 10 |
| S, p99.99 | 8 | $-0.59$ | $-1.05$ to $-0.07$ | 2 of 10 |
| S, p99.99 | 32 | $+0.43$ | $+0.19$ to $+0.67$ | 9 of 10 |
| S, p99.99 | 128 | $+1.78$ | $+0.76$ to $+3.13$ | 10 of 10 |
| S, MER, seven unseen draws | 128 | $+3.37$ | $+1.91$ to $+5.08$ | 7 of 7 |
| S, MER, reference kernels | 128 | $+2.95$ | $+1.90$ to $+4.26$ | 10 of 10 |
| S, MER, held-out images | 8 | $+0.87$ | $+0.30$ to $+1.35$ | 3 of 3 |
| S, MER, held-out images | 32 | $+0.18$ | $-1.15$ to $+1.99$ | 1 of 3 |
| S, MER, held-out images | 128 | $+2.37$ | $+1.80$ to $+2.91$ | 3 of 3 |
| M, MER | 8 | $+0.63$ | $+0.19$ to $+1.23$ | 5 of 5 |
| M, MER | 32 | $+1.67$ | $+1.02$ to $+2.36$ | 5 of 5 |
| M, MER | 128 | $+1.15$ | $+0.27$ to $+2.10$ | 4 of 5 |

*Tail categories.* Per-run AP$_r$ ranges from 12.75 to 33.38 over the 10-draw study. The withdrawn statement was that INT8 costs rare categories 41% against 24% for frequent ones.

*Simulated INT8.* Tables S14 and S15 give the paired differences behind Section S6. On YOLO-World in draw 0, the median KL range is 36% of the min/max width, and 69% of the tensors are clipped below half of it. Learned rounding changes the rounding direction of 11% of the weights on YOLO-World.

**Table S14.** Paired AP differences in simulated W8A8, same draws and images as Table S5.

| Comparison | $n$ | Difference | 95% CI | Draws improved |
|---|---|---|---|---|
| YOLO-World S, MER minus min/max | 8 | $+0.30$ | $+0.13$ to $+0.47$ | 7 of 10 |
| YOLO-World S, MER minus min/max | 32 | $-0.13$ | $-0.32$ to $+0.04$ | 1 of 5 |
| YOLO-World S, MER minus min/max | 128 | $+0.21$ | $+0.04$ to $+0.35$ | 8 of 10 |
| YOLO-World S, MER minus MSE | 8 | $+0.10$ | $-0.02$ to $+0.21$ | 7 of 10 |
| YOLO-World S, MER minus MSE | 32 | $-0.24$ | $-0.36$ to $-0.10$ | 1 of 5 |
| YOLO-World S, MER minus MSE | 128 | $-0.03$ | $-0.19$ to $+0.15$ | 4 of 10 |
| YOLO-World S, MER minus EMA | 8 | $-0.08$ | $-0.22$ to $+0.07$ | 5 of 10 |
| YOLO-World S, MER minus EMA | 32 | $-0.07$ | $-0.27$ to $+0.13$ | 2 of 5 |
| YOLO-World S, MER minus EMA | 128 | $-0.05$ | $-0.18$ to $+0.10$ | 3 of 10 |
| YOLO-World S, MER minus p99.9 | 8 | $+1.77$ | $+1.58$ to $+1.95$ | 10 of 10 |
| YOLO-World S, MER minus p99.9 | 32 | $+1.38$ | $+1.24$ to $+1.51$ | 5 of 5 |
| YOLO-World S, MER minus p99.9 | 128 | $+1.46$ | $+1.34$ to $+1.60$ | 10 of 10 |
| OWLv2 B/16, MER minus min/max | 8 | $+0.49$ | $+0.23$ to $+0.77$ | 9 of 10 |
| OWLv2 B/16, MER minus min/max | 32 | $+1.02$ | $+0.72$ to $+1.33$ | 5 of 5 |
| OWLv2 B/16, MER minus min/max | 128 | $+1.21$ | $+0.94$ to $+1.46$ | 10 of 10 |
| OWLv2 B/16, MER minus MSE | 8 | $+4.34$ | $+3.81$ to $+4.92$ | 10 of 10 |
| OWLv2 B/16, MER minus MSE | 32 | $+4.64$ | $+3.94$ to $+5.21$ | 5 of 5 |
| OWLv2 B/16, MER minus MSE | 128 | $+4.21$ | $+3.78$ to $+4.68$ | 10 of 10 |
| OWLv2 B/16, MER minus KL | 8 | $+12.17$ | $+11.36$ to $+13.14$ | 10 of 10 |
| OWLv2 B/16, MER minus KL | 32 | $+11.14$ | $+10.44$ to $+11.89$ | 5 of 5 |
| OWLv2 B/16, MER minus KL | 128 | $+10.42$ | $+9.74$ to $+11.10$ | 10 of 10 |

**Table S15.** Paired AP differences for the stronger baselines, same draws and images as Table S16 (Ada: AdaRound-style rounding). Best earlier: EMA at 8 images and MSE at 128. On OWLv2 it is MER itself.

| Comparison | $n$ | Difference | Range over draws | Draws improved |
|---|---|---|---|---|
| YOLO-World S, p99.99 minus MER | 8 | $-0.19$ | $-0.82$ to $+0.21$ | 2 of 5 |
| YOLO-World S, p99.99 minus MER | 128 | $+0.02$ | $-0.21$ to $+0.24$ | 3 of 5 |
| YOLO-World S, p99.99 minus best earlier | 8 | $-0.39$ | $-1.04$ to $-0.04$ | 0 of 5 |
| YOLO-World S, p99.99 minus best earlier | 128 | $-0.09$ | $-0.41$ to $+0.15$ | 2 of 5 |
| YOLO-World S, Ada+min/max minus min/max | 8 | $-0.86$ | $-1.19$ to $-0.70$ | 0 of 5 |
| YOLO-World S, Ada+min/max minus min/max | 128 | $-0.80$ | $-0.97$ to $-0.55$ | 0 of 5 |
| YOLO-World S, Ada+MER minus MER | 8 | $-0.94$ | $-1.05$ to $-0.83$ | 0 of 5 |
| YOLO-World S, Ada+MER minus MER | 128 | $-0.80$ | $-1.08$ to $-0.38$ | 0 of 5 |
| YOLO-World S, Ada+MER minus Ada+min/max | 8 | $+0.26$ | $+0.10$ to $+0.41$ | 5 of 5 |
| YOLO-World S, Ada+MER minus Ada+min/max | 128 | $+0.22$ | $0.00$ to $+0.51$ | 4 of 5 |
| OWLv2 B/16, p99.99 minus MER | 8 | $-7.78$ | $-8.37$ to $-7.42$ | 0 of 3 |
| OWLv2 B/16, p99.99 minus MER | 128 | $-6.80$ | $-7.09$ to $-6.28$ | 0 of 3 |
| OWLv2 B/16, Ada+min/max minus min/max | 8 | $-0.31$ | $-0.97$ to $+0.61$ | 1 of 3 |
| OWLv2 B/16, Ada+min/max minus min/max | 128 | $-0.14$ | $-0.68$ to $+0.76$ | 1 of 3 |
| OWLv2 B/16, Ada+MER minus MER | 8 | $-0.31$ | $-0.99$ to $+0.39$ | 1 of 3 |
| OWLv2 B/16, Ada+MER minus MER | 128 | $+0.35$ | $-0.09$ to $+1.01$ | 2 of 3 |
| OWLv2 B/16, Ada+MER minus Ada+min/max | 8 | $+0.53$ | $+0.18$ to $+1.13$ | 3 of 3 |
| OWLv2 B/16, Ada+MER minus Ada+min/max | 128 | $+1.37$ | $+0.52$ to $+1.93$ | 3 of 3 |

*Stronger baselines: percentile ranges and learned weight rounding.* We added two baselines to the same draws and images (pre-registered before the runs). They use YOLO-World S on the first five draws and OWLv2 on the first three draws at 8 and 128 images, so the cells are not those of Table S5. The p99.99 ranges are the 0.01 and 99.99 percentiles of the pooled activations. The MSE ranges of Table S5 are already an optimal-clipping (OMSE-type) search. AdaRound-style rounding learns, for every wrapped layer, whether each weight rounds up or down by minimising the squared error of the layer output on 16,384 float input rows from the calibration draw (1,000 Adam steps, fixed before any run, no tuning). It is then evaluated with min/max or MER ranges. The min/max rerun reproduces the stored AP of all 10 YOLO-World draws exactly.

**Table S16.** Stronger baselines in the simulated W8A8 setting (Ada: AdaRound-style rounding): AP (mean, SD, worst single draw) over the first five (YOLO-World S) or three (OWLv2) calibration draws at each size, same evaluation images as Table S5. Min/max, MER and MSE values are the stored round-2 values for these draws.

| Detector, draws | $n$ | Statistic | min/max | MER | MSE | p99.99 | Ada+min/max | Ada+MER |
|---|---|---|---|---|---|---|---|---|
| YOLO-World S, 5 draws | 8 | mean | 30.79 | 31.14 | 31.04 | 30.94 | 29.94 | 30.20 |
|  |  | SD | 0.34 | 0.17 | 0.21 | 0.34 | 0.23 | 0.22 |
|  |  | worst | 30.38 | 30.89 | 30.74 | 30.46 | 29.64 | 29.94 |
|  | 128 | mean | 30.67 | 30.89 | 31.00 | 30.91 | 29.87 | 30.09 |
|  |  | SD | 0.24 | 0.13 | 0.27 | 0.12 | 0.23 | 0.31 |
|  |  | worst | 30.33 | 30.70 | 30.73 | 30.77 | 29.48 | 29.62 |
| OWLv2 B/16, 3 draws | 8 | mean | 48.51 | 49.05 | 44.45 | 41.27 | 48.20 | 48.74 |
|  |  | SD | 0.63 | 0.38 | 0.57 | 0.51 | 0.32 | 0.33 |
|  |  | worst | 47.92 | 48.63 | 43.86 | 40.78 | 47.88 | 48.38 |
|  | 128 | mean | 47.79 | 48.66 | 44.98 | 41.86 | 47.64 | 49.02 |
|  |  | SD | 0.19 | 0.45 | 0.28 | 0.21 | 0.94 | 0.20 |
|  |  | worst | 47.57 | 48.21 | 44.67 | 41.63 | 46.88 | 48.81 |

On YOLO-World S the tighter percentile is comparable with MER (p99.99 minus MER is $-0.19$ AP at 8 images and $0.02$ at 128, Table S15). Learned rounding lowers AP by 0.80 to 0.94 on average, and in every draw. MER still helps on top of it. No new configuration beats MER in any cell under the registered rule.

On OWLv2 B/16 the 99.99th-percentile ranges are far worse than MER (7.78 AP below at 8 images and 6.80 at 128), as the 99.9th percentile was in the pilot. Learned rounding is within draw noise of nearest rounding. Its best cell, with MER ranges at 128 images, scores 49.02 AP against 48.66 for MER alone. The pre-registered rule does not count this as a gain because one draw is below MER. Three draws allow only descriptive statements here.

*Order statistics (an explanatory model).* Write $M_i$ for the maximum of a tensor on calibration image $i$. The min/max range uses the largest of $n$ such values, whose expectation grows with $n$. The MER range uses their mean, whose SD falls as $\sigma/\sqrt n$. We fitted a lognormal law to the 80 per-image maxima of the ten 8-image draws and predicted the draws at 32 and 128 images. The median error of the predicted ranges is between 1.9% and 6.8% (Table S17). This agrees with the growth and spread of the min/max ranges and with a steadier mean. It says nothing about how range width maps to AP, so it does not explain the bad TFLite draws. The fit assumes independent per-image maxima and a stable tail. The draws come from a finite pool, and the tensors are not independent.

**Table S17.** Order-statistics fit. Error: median absolute relative error of the predicted mean global maximum at 32 and 128 images. Spearman: predicted against observed SD of the global maximum, over tensors. Last two columns, at 128 images: median SD of the global maximum over draws (observed) and of the MER range (predicted), as a share of the mean.

| Detector | Tensors | Error 32 (%) | Error 128 (%) | Spearman 32 | Spearman 128 | SD of max (%) | SD of MER (%) |
|---|---|---|---|---|---|---|---|
| YOLO-World S | 74 | 4.8 | 6.8 | 0.72 | 0.73 | 7.1 | 1.4 |
| OWLv2 B/16 | 73 | 1.9 | 2.5 | 0.64 | 0.69 | 1.4 | 0.5 |

*Range rules.* Tables S18 and S19 give the mean, spread and worst draw for all range rules of the TFLite study.

**Table S18.** Static-INT8 AP, mean over calibration draws, by range estimator (spread over draws in Table S19). S: 10 draws per cell, FP32 30.15 AP; M: 5 draws per cell on the first 500 of the same 1,000 images, FP32 38.94 AP. Calibration draws from LVIS train; OPT kernels. Estimators were not tuned.

| Model, eval | $n$ | min/max | MER | EMA | p99.9 | p99.99 |
|---|---|---|---|---|---|---|
| S, OPT, 1,000 LVIS | 8 | 28.28 | 28.26 | 28.45 | 27.96 | 27.69 |
|  | 32 | 27.36 | 28.18 | 27.99 | 27.73 | 27.79 |
|  | 128 | 25.84 | 28.84 | 27.99 | 27.95 | 27.62 |
| M, OPT, 500 LVIS | 8 | 38.12 | 38.75 | – | – | – |
|  | 32 | 37.22 | 38.89 | – | – | – |
|  | 128 | 37.44 | 38.58 | – | – | – |

**Table S19.** Spread of the static-INT8 AP in Table S18: standard deviation (SD) over calibration draws and the lowest single-draw AP (Worst), same rows and estimators.

| Model | $n$ | SD min/max | SD MER | SD EMA | SD p99.9 | SD p99.99 | Worst min/max | Worst MER | Worst EMA | Worst p99.9 | Worst p99.99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 8 | 0.59 | 0.78 | 0.84 | 0.31 | 0.45 | 26.82 | 26.96 | 26.85 | 27.28 | 27.12 |
|  | 32 | 0.42 | 0.97 | 0.46 | 0.32 | 0.27 | 26.64 | 26.46 | 27.20 | 27.09 | 27.24 |
|  | 128 | 1.98 | 0.26 | 0.94 | 0.17 | 0.37 | 21.50 | 28.49 | 26.69 | 27.58 | 27.28 |
| M | 8 | 0.97 | 0.50 | – | – | – | 36.56 | 38.27 | – | – | – |
|  | 32 | 0.87 | 0.32 | – | – | – | 36.36 | 38.56 | – | – | – |
|  | 128 | 1.05 | 0.40 | – | – | – | 35.77 | 38.10 | – | – | – |

## S12 Kernel matrix, saturation test and phone kernels

This section gives the detail behind Section S5.

*Kernel matrix.* We evaluated the same INT8 file (YOLO-World S v2, 1,203 prompts as a graph input, calibrated on COCO-80 images) on four full Kaggle pushes: three Xeon hosts and one EPYC host (all AVX2, none with AVX-512 or VNNI; ai-edge-litert 2.3.0). Each host ran 500 LVIS images, three XNNPACK and three reference-kernel runs, in fresh processes without TensorFlow. The FP32 control scored 37.37 AP on every push. XNNPACK scored 34.36 AP and reference kernels 34.18 on every host (repeats identical; difference $+0.18$ AP, "match" by the pre-registered rule). No host collapsed. No VNNI-capable host was obtained, so a VNNI association was not tested.

*Saturation emulation.* A preprint under review (read in full) attributes x86 INT8 divergence to PMADDUBSW-style kernels that can saturate 16-bit intermediates, with Raspberry Pi ARM CPU kernels unaffected, for classifiers only [7]. We emulated unsigned-by-signed pairwise int16 saturation on the file's 68 convolution and fully-connected layers (8 images; the assumptions were not checked against XNNPACK source): $1.3\times10^{-5}$ of pairs saturate, and 0.45% of outputs shift by one or more output steps. By the pre-registered rule this is weak and inconclusive, and no collapse accompanied it.

*Phone arm64.* The same file ran on the phone (one `benchmark_model` process per image, quantised graph on the phone, float tail on a Mac), on the same 500 images, with 0 failed images (Table S20). XNNPACK on the phone scored 34.43 AP, $+0.07$ over x86 XNNPACK ("match"), and the built-in NEON kernels without XNNPACK scored 34.37.

**Table S20.** Same static-INT8 file on x86 and on the phone's arm64 CPU. AP$_r$ is descriptive only (few rare categories in 500 images). The phone's no-XNNPACK arm is not the reference-kernel arm, which `benchmark_model` cannot select.

| Arm (500 LVIS images, same INT8 file) | AP | AP$_r$ | AP$_c$ | AP$_f$ |
|---|---|---|---|---|
| x86 FP32 (4 hosts) | 37.37 | – | – | – |
| x86 XNNPACK (4 hosts, 3 runs each) | 34.36 | – | – | – |
| x86 reference kernels (4 hosts, 3 runs each) | 34.18 | – | – | – |
| phone arm64, XNNPACK (1 run) | 34.43 | 34.64 | 34.63 | 34.37 |
| phone arm64, built-in NEON, no XNNPACK (1 run) | 34.37 | 34.41 | 34.03 | 34.46 |

The phone result is one run per arm, with no interval and no determinism re-run. Its output tensors differ numerically from the Mac arm64 XNNPACK outputs on the first 20 images (per-output minimum cosine 0.983 to 0.995, two box maps below the 0.99 bar). By our own rule that is "numerically different", even though AP agrees. Float and dynamic-range files were not affected in our runs.

## S13 Runs on three more phones

This section gives the detail behind Section 5.3 of the article.

The second phone is a Samsung Galaxy A07 (SM-A075F, MediaTek MT6789), reached through a remote test lab. The official TFLite benchmark app ran the static-INT8 YOLO-World S graphs with XNNPACK and 4 threads, one inference per launch, on the first 50 images of the 100-image LVIS subset, the same 50 for every build. AP was computed from the raw outputs. Draws 0, 7 and 9 are the min/max calibration draws of Section 5.1 of the article (7 and 9 are bad ones), and MER is the mean-of-extremes build on draw 7.

**Table S21.** Samsung Galaxy A07, YOLO-World S static INT8, first $n$ images of the 100-image LVIS subset: AP on the phone and on x86 for the same images, mean cold latency of one inference per launch, and the earlier x86 AP on all 100 images. Single runs, no interval.

| Build | $n$ | Phone AP | x86 AP | Phone latency (ms) | AP, 100 images (x86) |
|---|---|---|---|---|---|
| min/max, draw 0 (good) | 50 | 36.63 | 36.67 | 950 | 34.99 |
| min/max, draw 9 (bad) | 50 | 33.30 | 34.37 | 919 | 31.40 |
| min/max, draw 7 (bad) | 50 | 33.57 | 33.75 | 1,100 | 30.99 |
| MER, draw 7 | 50 | 40.53 | 39.56 | 1,131 | 36.96 |

On identical images the phone and the x86 reference differ by 0.0 to 1.1 AP (Table S21). On the common 50 images the two bad draws score 3.06 (draw 7) and 3.33 (draw 9) AP below the good draw, against 4.00 and 3.59 on the 100 images, and MER gains 6.96 AP over its min/max draw, against 5.97. MER lands 3.90 AP above the good draw here, against 1.97 on the 100 images. The 50-image subset is small, so the gaps between draws move by a few AP from one subset to another. Cold single-run latency has a mean of 919 to 1,131 ms per model, and we did not test whether these differences exceed run-to-run noise.

We then ran the same four builds on the first 10 images of that subset on two more Samsung phones, a Galaxy A36 (SM-A366, Snapdragon 6 Gen 3, SM6475) and a Galaxy A26 (SM-A266B, Exynos 1380). With the Galaxy A07 (MediaTek) these are three ARM SoCs from three vendors.

The raw output tensors of the A36 and of the A26 are byte-identical to those of the A07 on all 40 build-and-image pairs they share, and to each other, so the phone AP is the same on both (Table S22). On these 10 images the bad draws score 2.20 (draw 7) and 4.17 (draw 9) AP below the good draw and MER gains 2.87 AP over its min/max draw. Across all three phones the phone and x86 values differ by 0.0 to 1.1 AP. Only latency differs: the mean of one cold run per model is 540 to 954 ms on the A36 and 1,358 to 1,476 ms on the A26.

**Table S22.** Samsung Galaxy A36 (Snapdragon 6 Gen 3) and Galaxy A26 (Exynos 1380), YOLO-World S static INT8, first 10 images of the 100-image LVIS subset. The raw outputs of the two phones and of the Galaxy A07 are byte-identical on these images, so one AP column serves both phones. Mean cold latency of one inference per launch. Single runs, no interval.

| Build | Phone AP (A36, A26) | x86 AP | A36 latency (ms) | A26 latency (ms) |
|---|---|---|---|---|
| min/max, draw 0 (good) | 42.98 | 42.79 | 840 | 1,391 |
| min/max, draw 9 (bad) | 38.81 | 38.67 | 954 | 1,358 |
| min/max, draw 7 (bad) | 40.78 | 39.72 | 540 | 1,476 |
| MER, draw 7 | 43.65 | 44.78 | 937 | 1,409 |

## S14 Failed static-INT8 conversions of two more detectors

We tried to repeat the calibration study on two more detectors. The plan, written before the runs, allowed three recipes and required the INT8 file to keep at least half of the float AP. Both detectors convert to float TFLite without loss once GELU is replaced by its tanh form, and both fail the INT8 test (Table S23). Ranges are MER from the same 8 calibration images. Each file was scored on 200 validation images outside the calibration-study sets, so AP here is not comparable with the other tables. We do not know which operators cause the loss, and no further study was run.

**Table S23.** Static INT8 of OWL-ViT B/32 (LVIS AP) and RF-DETR S (COCO AP) on 200 images each.

| File | OWL-ViT B/32 | RF-DETR S |
|---|---|---|
| Float TFLite, tanh GELU | 36.9 | 58.5 |
| Static INT8 | 1.7 | 2.7 |
| + box head in float | 1.8 | 2.7 |
| + layer normalisation in float | 1.4 | 3.8 |

## S15 Reporting checklist and self-audit

We propose that a paper claiming an INT8 (or other quantised) edge detector report the items in Table S24. Each item is there because skipping it would have changed or obscured a conclusion in this study, and the last column audits this paper against the list. The list is a proposal from one study, not a validated or exhaustive standard.

**Table S24.** Proposed minimum-evidence checklist and a self-audit of this study.

| No. | Report | Why (evidence here) | This study |
|---|---|---|---|
| 1 | Several disjoint calibration draws per calibration size (enough to show the lower tail; 10 here), seeds and image IDs recorded; mean, SD and worst draw, not the best | Min/max INT8 AP at 128 images spans 21.8–27.2 over 10 draws; five draws had looked stable (range under 0.8) | Met for the calibration studies (10 draws per cell, IDs committed); not met for the recipe ladder (one draw per row) |
| 2 | Calibration and evaluation images disjoint; recipe or estimator not chosen on the evaluation images; a held-out replication | An early single-draw best size was read off the evaluation images; held-out FP32 is itself 1.1 AP lower (29.02 against 30.15) | Partly: calibration pool disjoint; held-out replication has 3 draws; MER chosen on the S evaluation images |
| 3 | Every static-INT8 file evaluated with at least two kernel paths; disagreement flagged | Early default-XNNPACK runs scored 0.1–3.0 AP where reference kernels gave sensible values; four x86 hosts later agreed (34.36 and 34.18) | Met (four x86 hosts, phone arm64); the earlier divergence remains unexplained |
| 4 | Evaluator host and process: CPU model and flags, runtime and library versions, whether TensorFlow was imported; a fixed canary file re-run each session | The collapsed runs cannot be diagnosed because flags and versions were not logged | Partly: recorded in the kernel matrix and later runs, not for the early runs |
| 5 | Accuracy on the target runtime, or an explicit statement that accuracy and latency come from different kernels | Phone arm64 XNNPACK 34.43 against x86 34.36, but phone outputs differ from the Mac's (cosine 0.983–0.995) | Partly: one file, one run, no determinism re-run; other rows use x86 kernels |
| 6 | Vocabulary size at evaluation, calibration and latency measurement; text baked in or a graph input | INT8 graph 327 to 375 ms and float class matmul 66 to 991 ms across 80–1,203 prompts | Met for calibration (1,203 baked in) and latency; calibration-vocabulary effect inconclusive (Section S10.1) |
| 7 | Per delegate: accepted and total nodes, partitions, fallback operator types, initialisation status and error text, including failures | 35/1,412 against 1,267/1,267 nodes; init failed after nodes were accepted; NNAPI `BAD_DATA` | Met for RF-DETR S; partitions not logged for the original export |
| 8 | Latency protocol: device card, threads, warm-up, runs, repeats, pauses, thermal state, and what is excluded (pre- and post-processing, off-device tails) | 339 ms excludes a float tail (20.2–26.8 ms per image on a Kaggle CPU); RF-DETR S rows come from different sessions | Partly: pauses not in result files; single runs or medians of 3 |
| 9 | Intervals for subgroup metrics, with category and instance counts; paired intervals for method contrasts | Rare group is 15 categories and 54 instances; every AP$_r$ difference between sizes has an interval spanning 0 | Partly: bootstrap intervals for AP contrasts; AP$_r$ descriptive only |

**Thresholds and red flags.** We read the table as follows. Report enough disjoint calibration draws per size to show the lower tail. Here 5 draws looked stable when 10 were not, so use at least 10, and more when the spread matters. Treat a spread that exceeds the gap between two recipes as a red flag, and do not rank recipes on one draw. Evaluate each static-INT8 file on at least 2 kernel paths and treat any disagreement as a failure to explain before publishing. State the runtime and kernel behind every accuracy number and, if latency comes from another runtime, say so. Name the detection cap and the vocabulary size next to every AP. These are suggested minimums from one study, not validated cut-offs.

**Adopting it in ten minutes.** The benchmark script of Section S1 writes a device card, per-delegate latency with logged failures and operator lists to one JSON file per run. Copy the nine rows of Table S24 into the paper's evaluation section, mark each as met, partly met or not met, and attach the JSON files. A row marked not met needs one sentence saying what that leaves open.

## S16 Further detail on Sections 4.2, 4.3, 5.4 and 6 to 8

The article gives these results in short form. Section and figure numbers here are those of the article.

**Prompts: the class matching step on its own (Section 4.2)**

The class matching step was also timed as a separate graph with random inputs.

| Prompts | 80 | 300 | 1,203 |
|---|---|---|---|
| Class matching alone, FP32 (ms) | 66 | 245 | 991 |
| Class matching alone, INT8 (ms) | 26 | 60 | 218 |

This would mislead a developer. In FP32 the step takes 991 ms with 1,203 prompts as a separate graph, yet the whole FP32 graph grows by only 160 ms from 80 to 1,203 prompts.

**Warm repeats (Section 4.3)**

Five repeats of the INT8 graph with 1,203 prompts lie between 371.8 and 377.5 ms, and the median on another day differed by 0.5%. The FP32 graph varied by 2.3% over three occasions, and dynamic INT8 by 12%. A margin of a few percent is thus enough for one build and too small for another.

**Cold launches (Section 4.3)**

Cold launches vary far more. An app that opens the model, reads one image and closes again pays for loading and first-run set-up every time. Over 200 such launches on the Galaxy A07 the median was 968 ms, the 95th percentile 1,413 ms and the maximum 4,266 ms (Figure 2b). Seven launches took more than 1.5 s. Seven finished in under 0.5 s. Six of these were consecutive launches of one build (180 to 200 ms), and the seventh came directly after two of the slowest launches of another build. That points to a passing state of the phone and not to the file, but we could not see what the state was: the phone was in a remote laboratory where we controlled neither temperature nor background load. All 200 launches are kept. Without the seven, the median is 976 ms and the 95th percentile 1,413 ms. These launches do not describe a continuous video loop. They show that a median hides the launches a user would notice, and that a deadline for a single-shot app has to be set on a high percentile.

**Engine releases on two other architectures (Section 5.4)**

The effect was milder on two other architectures. On OWL-ViT B/32, with only its heavy operations in INT8, the faulty releases scored 17.0 AP on 100 images against 26.4 for the corrected one. RF-DETR S, with its convolutions and matrix products in INT8, scored 48.3 AP on 100 COCO images with releases 2.1.1 and 2.1.2, against 57.9 with 2.1.3 and 59.5 with the built-in kernels. A control file of RF-DETR S without that matrix product in INT8 scored 60.7 with both 2.1.2 and 2.3.0. Both losses are clear, though both detectors stayed above half of the correct value, which we had fixed beforehand as the line for a collapse. The phone timing of Section 4 does not suffer from this fault, since the INT8 file scored on that phone gave normal accuracy (Section 3).

**Rewriting RF-DETR S for the graphics delegate (Section 6)**

The graphics processor gives the clearest example. RF-DETR S could at first not be converted to FP16 or INT8 at all, because the converter has no kernel for the `Erf` operator in its activation function. Replacing that function by its tanh approximation [8] solved the conversion and left AP unchanged (55.05 before, 55.09 after). The graphics delegate then accepted 35 of 1,412 nodes, and the partly delegated graph was slower than the CPU. We removed tensors of rank five and 64-bit integers, and replaced each matrix product that has a constant operand by a fully connected layer or a run-time value. The delegate rejects such products when it initialises. It then accepted all 1,267 nodes in one partition and ran 1.64 times faster than FP32 on the CPU. The rewritten file scores 55.09 AP on the server, as before the rewrite. On the phone's graphics processor every box it returns has zero size. Asking the delegate for full precision did not repair this in a test on one image. An earlier rewrite had 1,004 of 1,277 nodes accepted and failed to start, so counting accepted nodes told us neither whether a build runs nor whether it works.

**Which build fits which deadline (Section 7)**

For the main phone the outcome is as follows, with 24 ms for the work outside the network. Dynamic INT8 needs 479 + 24 = 503 ms and FP16 arithmetic on the FP32 file 505 ms, so both just miss a deadline of 500 ms and meet one of 600 ms. On another day dynamic INT8 took 537 ms, so some margin is needed. The combination of the two would be faster but returns no usable output (Section 6). For deadlines between about 350 and 500 ms only static INT8 fits, and it should be calibrated with MER, which cost 1.16 AP against FP32 in the COCO check of Section 4.1. Below about 347 ms no working build we tested is fast enough. The procedure is derived from this study and has not been tested on other pipelines. Online Resource 1, Section S15, gives a longer reporting checklist and marks which of its items this study meets.

**Limits of the accuracy results (Section 8)**

Accuracy and latency mostly come from different machines: servers for AP, the phone for time. One file agreed closely between the two. The calibration findings on converted files concern YOLO-World S and M only. We tried to add two more detectors, OWL-ViT B/32 and RF-DETR S. Both converted to float without loss, but their fully INT8 files kept only 1.7 of 36.9 AP and 2.7 of 58.5 AP on 200 images, and the two repairs we had allowed ourselves did not help (at most 3.8 AP). The files of these detectors in Section 5.4 leave all other operations in floating point and were calibrated once, on 8 images. Whether other detectors show the same calibration risk remains open.

**Restricted cores (Section 4.3)**

The detector also shares the processor with the camera and the interface. Restricting the INT8 graph with 1,203 prompts to the two fast cores raises latency from 376 to 691 ms. An app that reserves the slow cores for other work has 1.45 results per second to plan with instead of 2.66.

## S17 A check without labels

A changed build and its reference run on the same unlabelled images. Two boxes agree if they have the same class and an IoU of at least 0.5. Disagreement is one minus the F1 score of this matching, for boxes with a score of at least 0.25, pooled over images. Boxes that are not numbers or have zero size count as missing. The alarm limit is 10%. Limit and rule were written before any agreement was computed: an alarm on all four broken modes and on none of the three good ones, with 100 images and in at least 95% of 1,000 random draws of 20.

**Table S27.** Disagreement (%) with the plain CPU run on the phone, first 100 COCO images. For the two FP32 modes of RF-DETR S the reference is the dynamic INT8 file, because the plain FP32 file was not run on the phone.

| File and mode | Broken by AP | Cut-off 0.25 | Cut-off 0.1 | Cut-off 0.5 |
|---|---|---|---|---|
| YOLO-World S FP32, FP16 arithmetic | no | 2.18 | 3.46 | 2.31 |
| YOLO-World S FP32, GPU | no | 0.54 | 0.81 | 0.72 |
| RF-DETR S dynamic INT8, GPU | no | 1.31 | 2.62 | 0.91 |
| YOLO-World S dynamic INT8, FP16 arithmetic | yes | 99.99 | 99.99 | 99.99 |
| RF-DETR S dynamic INT8, FP16 arithmetic | yes | 77.93 | 82.24 | 86.27 |
| RF-DETR S FP32, FP16 arithmetic | yes | 100.0 | 100.0 | 100.0 |
| RF-DETR S FP32, GPU | yes | 100.0 | 100.0 | 100.0 |

The rule was met. With ten images every one of 1,000 draws judged all seven modes correctly, and with five images 99.8% did.

The same check on engine releases gave a mixed picture. For YOLO-World S it caught all 20 broken pairs and passed all 42 good ones with 100 images, but with 20 images at least one good pair raised a false alarm in 26% of the draws, so its rule was missed. For OWL-ViT B/32 it flagged both broken pairs (61.3%) and also both good ones (29.0%), because rounding differences between two correct releases already move that many boxes.

## S18 Prompt lists written by a language model

Section 4.2 leaves room for 57 prompts at a deadline of 350 ms. We asked two large language models (LLMs) to choose them once per scene, from the name of the scene and the list of 1,203 LVIS names. Names not on the list were dropped and nothing was corrected by hand. Lists and rules were fixed before the detector ran. The main LLM was gpt-oss-120b [9], a second one was Qwen3.8-27B [10] (qwen3.8-27b in the table), and the list it had to beat holds the 57 classes found in most of the 4,809 minival images, whatever the scene.

The test images are 2,824 from COCO train2017 in seven scenes: kitchen, bathroom, living room, street, beach, park and airport (an image can belong to two). An image belongs to a scene if the scene's name stands in at least two of its five captions. Bedroom, office and restaurant had fewer than 100 images and were dropped by the rule. YOLO-World S ran in FP32 on a GPU, once per list, with NMS at 0.7 and at most 300 boxes per image. AP follows the LVIS rules over all classes with an object in the scene's images, and a class that is not on the list scores zero.

**Table S28.** Prompt lists for one scene, YOLO-World S in FP32, mean over seven scenes.

| List | Names | Labelled objects covered (%) | AP, all classes | AP, classes of the main LLM list |
|---|---|---|---|---|
| All LVIS names (misses the deadline) | 1,203 | 100 | 24.31 | 27.75 |
| Most frequent in labelled photos of the scene | 36 to 57 | 73.5 | 7.92 | 18.94 |
| Most frequent in general labelled photos | 57 | 32.3 | 6.28 | 10.77 |
| Chosen by qwen3.8-27b | 57 | 40.7 | 6.13 | 16.54 |
| Chosen by gpt-oss-120b (main LLM) | 12 to 55 | 40.9 | 5.23 | 34.35 |
| Random | 57 | 4.1 | 1.30 | 1.18 |

**Table S29.** Differences in AP, paired bootstrap over images within each scene, 200 resamples. The first two rows were the planned tests and have 97.5% intervals. The others have 95% intervals.

| Difference | AP | Interval |
|---|---|---|
| Main LLM minus general frequency | -1.06 | -1.73 to -0.38 |
| Main LLM minus random | +3.92 | +3.40 to +4.45 |
| qwen3.8-27b minus general frequency | -0.16 | -0.89 to +0.57 |
| Scene labels minus main LLM | +2.69 | +2.09 to +3.29 |
| Main LLM minus all names, classes of its list | +6.60 | +5.64 to +7.57 |

We had predicted that the main LLM's list would beat the frequency list, and it lost. Much of the loss comes from the beach, where most proposed names were not LVIS names and only 12 were left. Over the other six scenes the difference is -0.20 AP, computed after seeing the result. A short list raises AP on the classes it contains and loses all others.

## S19 What a fixed score threshold shows, and choosing a draw without labels

The 60 static-INT8 files of YOLO-World S (ten draws of 8 and 128 images, three range rules) ran on an x86 server with the built-in kernels on LVIS val2017 images 1 to 1,000 and 1,001 to 2,000, in the order of their identifiers, with 1,203 prompts.

**Boxes at a fixed threshold (exploratory).** The first set gives the number of boxes with a score of at least 0.25, for all classes and without labels (FP32: 13.4 per image). Precision and recall come from the second set, at an IoU of 0.5, and count only classes that LVIS labels in the image, present or listed as absent. The matched threshold is the score at which a file returns as many boxes as FP32 does at 0.25 on the first set.

**Table S30.** YOLO-World S at a fixed and at a matched threshold, median (minimum to maximum) over ten draws. Boxes: ratio to FP32. P and R: precision and recall in percent. FP32 has P 83.4 and R 15.8 at 0.25.

| Images | Ranges | Boxes at 0.25 | P at 0.25 | R at 0.25 | Matched threshold | P, matched | R, matched |
|---|---|---|---|---|---|---|---|
| 8 | min/max | 1.11 (0.89 to 1.51) | 82.0 (79.7 to 83.5) | 14.8 (13.3 to 17.0) | 0.26 (0.24 to 0.31) | 83.2 (82.4 to 85.1) | 14.0 (13.2 to 14.4) |
| 8 | MER | 0.94 (0.54 to 1.22) | 84.0 (81.8 to 87.7) | 14.0 (9.8 to 15.8) | 0.24 (0.19 to 0.28) | 83.1 (81.4 to 83.5) | 14.3 (13.7 to 15.2) |
| 8 | 99.99th percentile | 0.59 (0.50 to 0.89) | 85.8 (83.6 to 87.2) | 11.2 (10.0 to 13.8) | 0.20 (0.18 to 0.24) | 81.1 (80.2 to 82.8) | 14.8 (14.7 to 15.0) |
| 128 | min/max | 4.49 (3.14 to 10.28) | 67.0 (52.5 to 71.8) | 20.1 (18.6 to 22.2) | 0.57 (0.47 to 0.86) | 82.7 (73.6 to 84.5) | 9.1 (4.1 to 9.9) |
| 128 | MER | 1.02 (0.72 to 1.37) | 83.1 (80.2 to 85.9) | 14.8 (12.6 to 16.8) | 0.25 (0.21 to 0.29) | 83.2 (82.6 to 83.6) | 14.5 (13.9 to 15.0) |
| 128 | 99.99th percentile | 0.57 (0.47 to 0.65) | 86.0 (85.2 to 87.2) | 10.8 (9.4 to 11.6) | 0.19 (0.18 to 0.21) | 81.3 (80.5 to 81.9) | 14.7 (14.6 to 14.9) |

The percentile files return too few boxes, and a matched threshold repairs most of that. The min/max files with 128 images return too many, and there the matched threshold restores precision at the cost of recall. The two draws with the lowest AP (7 and 9) need a threshold of 0.86 and then find 4.1 and 4.7% of the objects.

**Choosing a draw without labels.** Disagreement is defined as in Section S17, over all 1,203 classes on the first set. AP loss against FP32 comes from the second set. The rules were written before this disagreement was computed. The AP of all files was known by then, and so was a similar figure on the second set, which used the label file to choose the classes and had a rank correlation of 0.81 with AP loss.

| Rule | Needed | Found |
|---|---|---|
| Rank correlation (Spearman) with AP loss over 60 files | at least 0.7 | 0.66 |
| Draws 7 and 9 rank as the two worst min/max draws at 128 images, in random sets of 100 images | at least 95% of 1,000 repeats | 100% (also with 20 and 50 images) |
| AP lost against the best of ten draws when taking the draw that disagrees least, mean of six groups | at most half the loss of a random draw (0.41) | 0.42 (random draw: 0.82) |

Two of the three rules were missed by a little. Within the six groups the rank correlation runs from $-0.52$ to 0.73. The comparison finds draws that are clearly bad and is no substitute for labels when the remaining ones are ranked. The ratio of box counts alone also put draws 7 and 9 last in every repeat.

## References

[1] Isaac Robinson, Peter Robicheaux, Matvei Popov, Deva Ramanan, Neehar Peri. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. International Conference on Learning Representations (ICLR), 2026.

[2] Achal Dave, Piotr Dollár, Deva Ramanan, Alexander Kirillov, Ross Girshick. Evaluating Large-Vocabulary Object Detectors: The Devil is in the Details. arXiv preprint arXiv:2102.01066, 2021.

[3] Matthias Minderer, Alexey Gritsenko, Neil Houlsby. Scaling Open-Vocabulary Object Detection. Advances in Neural Information Processing Systems 36, 2023. doi:10.52202/075280-3191

[4] Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset et al. The Open Images Dataset V4. International Journal of Computer Vision, 2020. doi:10.1007/s11263-020-01316-z

[5] OpenVINO documentation, version 2023.3. Saturation (overflow) Issue Workaround. https://docs.openvino.ai/2023.3/pot_saturation_issue.html. Accessed 26 December 2026.

[6] OpenVINO project on GitHub. Issue 38972: quantised ONNX model returns no results in OpenVINO (title in Chinese), opened 19 October 2026. https://github.com/openvinotoolkit/openvino/issues/38972. Accessed 26 December 2026.

[7] Sebastián A. Cruz Romero, Shenied E. Maldonado Guerra. INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant. arXiv preprint arXiv:2607.23227, 2026.

[8] Dan Hendrycks, Kevin Gimpel. Gaussian Error Linear Units (GELUs). arXiv preprint arXiv:1606.08415, 2016.

[9] OpenAI. gpt-oss-120b & gpt-oss-20b Model Card. arXiv preprint arXiv:2508.10925, 2025.

[10] Qwen Team. Qwen3.8-27B, model card. Hugging Face, 2026. https://huggingface.co/Qwen/Qwen3.8-27B. Accessed 27 December 2026.
