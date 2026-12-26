# P1 extra phone measurements: rules (written 2026-12-26, before any run)

Phone: TECNO CE7j, USB, four threads, `benchmark_model` already on the phone. Script `experiments/p1_phone/extra_timing.py`.

1. **Prompt line.** The static INT8 graph at 80, 150, 300, 600 and 1,203 prompts, three interleaved rounds of 15 runs. The 150 and 600 files are the 80-prompt file with its 22 stored prompt counts changed; the same edit from 80 to 300 must reproduce the existing 300 file (apart from its 8-byte file identifier). A line fitted to 80, 300 and 1,203 of this session predicts 150 and 600. **Supported** if both medians are within 2% of the line; otherwise the paper says the line fails between its points.
2. **GPU.** YOLO-World S FP32 (one repeat so far) and RF-DETR S rewritten graph, on GPU, in the same three rounds, next to CPU FP16 arithmetic. The paper's order (CPU FP16 faster than GPU) **holds** if it is true in all three rounds for both models.
3. **Work outside the network.** Java program run on the phone, single thread: JPEG decoding, letterbox to 640 with float conversion, box decoding, class matching at 80 prompts, NMS. 20 COCO images (the first 20 of the 500 test images available locally), 5 passes after 2 warm-up passes; median and 95th percentile per part. Real network outputs feed the decoding and NMS. No pass mark: this is a measurement. If the parts exceed 21 ms in total, the sentence saying 479 ms leaves 21 ms for the rest must say that a 500 ms deadline is not met.
4. **Accuracy with FP16 arithmetic** (needs the 500 COCO test images): YOLO-World S FP32 and dynamic INT8, and RF-DETR S FP32 and dynamic INT8, all with forced FP16 arithmetic on the phone. **No loss** means within 0.5 AP of the stored AP of the same file without FP16 arithmetic. Same first 500 images and scoring as before.

Failures are listed, not dropped. Results from another day may differ in level (the same file gave 479 and 537 ms before), so only comparisons inside this session are read.

**Amendment 1 (before part 3 was run).** Class matching is timed in the engine (`head_n80_fp32_input.tflite`, three repeats) and not in Java, where a plain loop would be needlessly slow. Real network outputs come from the static INT8 file with float decoding (`yw_v4_r1_int8_full.tflite`), whose outputs already contain class scores. Decoding plus NMS is reported at two score thresholds: 0.001, as in our accuracy scoring, and 0.25, as an app would use. Boxes are decoded only for positions that pass the threshold.

**Amendment 2 (before part 4 was run).** A control is added: YOLO-World S FP32 without FP16 arithmetic on the phone, which must land within 0.3 AP of the stored 41.94, or the pipeline is wrong and the other rows are not used.

**Amendment 3 (2026-12-26, after a 10-image trial and raw outputs of image 139 were seen, before any 500-image AP).** Seen on that one image, all without an error message:
- RF-DETR S (rewritten graph) with FP16 arithmetic: every output is NaN. On the GPU, with and without reduced precision: every box value is 0.
- YOLO-World S dynamic INT8 with FP16 arithmetic: about 10,600 of 672,000 scores are NaN, and two runs differ.
- YOLO-World S FP32 with FP16 arithmetic, YOLO-World S on the GPU and RF-DETR S dynamic INT8 with FP16 arithmetic: finite, with differences from plain CPU of different sizes.

Rules added: a NaN score or box counts as no detection, and images with any NaN are counted. Five arms are added: YOLO-World S FP32 on the GPU, YOLO-World S dynamic INT8 plain, RF-DETR S FP32 on the GPU, RF-DETR S dynamic INT8 on the GPU, and RF-DETR S dynamic INT8 plain, which is the RF-DETR control (within 0.3 AP of the stored 54.94, or the RF-DETR rows are not used). An arm with AP below 1.0 on the first 100 images stops there and is reported as failed on 100 images. A build is called **broken** if its AP is below half of the stored AP. Latency of a broken build is not reported as an operating point.

## Results, first 100 images (2026-12-26)

| Arm | AP, 100 images | Images with NaN | Verdict |
|---|---|---|---|
| yw_fp32_plain | 47.86 | 0 | control |
| yw_fp32_fp16math | 47.76 | 0 | works |
| yw_fp32_gpu | 47.91 | 0 | works |
| yw_dyn_plain | 46.23 | 0 | control |
| yw_dyn_fp16math | 0.00 | 100 | broken |
| rf_fp32_fp16math | 0.00 | 100 | broken |
| rf_fp32_gpu | 0.00 | 0 | broken |
| rf_dyn_plain | 60.92 | 0 | control |
| rf_dyn_fp16math | 7.00 | 0 | broken |
| rf_dyn_gpu | 60.88 | 0 | works |

Four of seven faster modes are broken, none printed an error. rf_fp32_gpu returns only boxes of zero size. The working arms and controls continue to 500 images.

## Results, 500 images (2026-12-26)

| Arm | AP on the phone | x86, same file | Verdict |
|---|---|---|---|
| yw_fp32_plain | 41.94 | 41.94 | control, passes |
| yw_fp32_fp16math | 41.75 | 41.94 | works |
| yw_fp32_gpu | 41.95 | 41.94 | works |
| yw_dyn_plain | 40.85 | 40.65 | reference |
| rf_dyn_plain | 55.00 | 54.94 | control, passes |
| rf_dyn_fp16math | 7.26 | 54.94 | broken |
| rf_dyn_gpu | 54.97 | 54.94 | works |

No image failed and none held a NaN. The three arms at 0 AP were not continued. The verdicts on 100 images stand.
