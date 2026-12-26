# P8: time of the larger budget and of the second model

Written 2026-12-27, before the run. A measurement, no hypothesis and no pass/fail rule. Goes into the paper whatever it shows.

- One Tesla T4 (Kaggle), one image at a time, 200 confirm images (the first 200 stored positions whose file is in COCO train2017), 20 more images as warm-up. Images are decoded beforehand, so file reading is not timed. The GPU is synchronised before every clock reading.
- Detectors as in the paper: YOLO-World S v2 (FP32, 640 px, `ultralytics`), OWLv2 B/16 (FP16, 960 px, our pipeline).
- Stages: detector (preprocessing and forward pass); candidates above 0.001 (top 12,000), per-class NMS at IoU 0.7 and transfer to the CPU, with the 300 or 1,000 best boxes kept; second model on the K = 10, 100, 1,000 best boxes (crop, resize, forward pass, score on the CPU; CLIP ViT-B/32 and SigLIP B/16, FP32, batches of up to 256).
- Reported: median and 95th percentile per stage in ms; three passes over the images, median over all 600 values; spread of the three pass medians.

**Amendment, 2026-12-27, before any run.** The Kaggle job never started. The test moves to one L4 on Google Cloud Run, with a limit of 40 minutes (under $1). To fit: 100 images and 10 for warm-up, one pass, and K = 1,000 on every third image. In place of the three pass medians, the medians of the first and second half of the images are reported.
