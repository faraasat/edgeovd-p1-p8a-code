# P1: does a check without labels catch the broken fast modes on the phone? (written 2026-12-26, before any agreement was computed)

Same check as "Agreement" in `p1-engine-gate.md`, applied to the seven faster modes of `p1-phone-extra-prereg.md`. Saved phone outputs only, no new inference.

- **Pairs.** Each mode against the plain CPU run of the same file on the phone. For the two RF-DETR S FP32 modes no plain phone run of that file exists, so the plain run of its dynamic INT8 file is the reference (another file of the same detector).
- **Disagreement** = 1 - F1 between the two sets of boxes: same class, IoU at least 0.5, greedy by score, one to one, score cut-off 0.25 for both detectors, pooled over images. Boxes with NaN or zero size count as absent.
- **Alarm** above 10%, the limit used before.
- **Rule.** The check works here if it alarms on all four broken modes and on none of the three good ones, with all 100 images and in at least 95% of 1,000 random draws of 20 images (seed 0).
- Reported without a rule: 5, 10 and 50 images; cut-offs 0.1 and 0.5; how AP follows disagreement.
- **Known before.** AP of every mode and the verdicts. On engine releases the check caught every broken pair, passed YOLO-World's good pairs, and raised false alarms on both good OWL-ViT pairs. No agreement between phone modes has been looked at.
- **Expected.** It passes. The faults are large, so this shows that a cheap check is enough for them, not that it finds small losses.

## Result (26 Dec 2026)

The rule is met. Disagreement is 77.9 to 100% for the four broken modes and 0.54 to 2.18% for the three good ones. Every one of 1,000 draws of 10 or more images judges all seven correctly, and 99.8% of the draws of five. The verdicts are the same at cut-offs 0.1 and 0.5. Numbers: `results/p1_phone/label_free.json`.
