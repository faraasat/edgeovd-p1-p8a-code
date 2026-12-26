# P8-null A: prompt and selection rows on the larger set (written 2026-12-26, before any of these runs)

Why: a reader's report asked for the cheap rows that were never repeated (A2, A3, B4, B5) on the second detector and the 13,000 images.

Known before this plan: all small-split results; on the 13,000 images the synonym mean (+0.61 AP) and "a photo of" (-0.86) for OWLv2 at budget 300, and every decoding contrast. Not known: definitions or templates on OWLv2, any prompt variant for YOLO-World outside the first 4,809 images, any selection rule on the larger set.

## Part 1. Selection (B4, B5). Stored detections, no model run
- Pools: per-class NMS 0.7, top 1,000 per image, both detectors.
- Rule as in the first study: key = logit(score) + b_group, b_frequent = 0, b_rare in {0, .5, 1, 1.5, 2, 3}, b_common in {0, .25, .5, 1, 1.5}; budgets 50, 100, 200, 300.
- Fit: highest AP on the 2,000 tune2 images, one fit per detector and budget; a tie goes to no offset.
- Read once on the 13,000 images. Image bootstrap, 200 resamples, normal 95% interval centred on the point.
- **Helps rare classes** at a budget only if dAP_r >= +1.0 with its interval above 0 and dAP >= -0.2 (the first study's rule). If the fit picks no offset, the row is a null by construction and is reported so.
- B5, exploratory as before: fixed b_rare 1 and 2 (b_common 0) at budgets 100 and 300, no verdict.

## Part 2. Prompts (A1 to A3). New inference on a free Kaggle GPU
- YOLO-World S v2: `name`, `photo`, `syn`, `def`, `namedef`, `tpl`. OWLv2 B/16: `name` (control), `def`, `namedef`, `tpl`. Texts exactly as in `p8-prompt-levers.md`. OWLv2 reads 16 tokens, so definitions are cut there; YOLO-World's text model reads 77.
- 13,000 confirm images; per-class NMS 0.7; pool 1,000. Primary budget 1,000 (the first study's), 300 also reported.
- Control: `name` must reproduce the stored AP of each detector within 0.05 AP, else the run is not used.
- Eight new contrasts (5 YOLO-World, 3 OWLv2). Interval: image bootstrap, 200 resamples, normal, centred on the point, at 95% and at the level adjusted for eight tests (z = 2.73).
- **Loses / gains** if the adjusted interval excludes 0; otherwise **no difference shown**. A row **repeats** if its verdict has the sign of the small-split result.
- Prediction: `def` and `namedef` lose on both detectors.

## Part 3. OWLv2 pipeline check
First 200 confirm images, `name` prompts: our pipeline (own padding and resizing, FP16) against the official Hugging Face processor in FP32. Reported: AP of each and the share of boxes with score >= 0.1 that have a same-class partner at IoU >= 0.9. Descriptive. If AP differs by more than 0.5, the paper says so next to the OWLv2 results.

Failures and stops are reported. No change of rule after results are seen.
