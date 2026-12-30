# P8: which boxes should the second model check?

Rules written on 30 December 2026 before any result of this test. Known: with the ten highest-scoring boxes per image, SigLIP adds 0.25 AP (YOLO-World) and 0.28 (OWLv2) on the confirm set; with 100 it adds 2.18 and 1.01.

**Idea.** LVIS AP is a mean over classes, but the highest-scoring boxes of an image come from a few frequent classes. Spend the same number of checks evenly over class names instead.

**Rule for a box.** Each class name gets its own cut-off: the score of its m-th highest box on the 2,000 tune2 images, m = 2,000 K / 1,203, with no labels. On new images a box is checked if its score reaches the cut-off of its class. K is the average number of checks per image. All stored boxes count towards the cost, scored by LVIS or not. A class with fewer than m boxes on tune2 has all its boxes checked.

**Fusion.** As in `p8a-verifier-prereg.md`: one weight per detector and K, fitted on tune2.

**Main test.** SigLIP, K = 10, both detectors, confirm set, 200 image bootstrap samples, z = 2.73.
Pass if on both detectors (1) the real cost on the confirm set is at most 11 checks per image, (2) the gain is at least half of the gain from the 100 highest-scoring boxes, and (3) the adjusted interval of the difference to the ten highest-scoring boxes is above zero.

Secondary: CLIP; K = 5, 20, 50; AP of rare classes. Limit: the confirm set has been used for other tests of this paper, but never for this rule.

## Result (30 December 2026): FAIL by the rule
SigLIP at K = 10 (real cost 10.5): YOLO-World +0.61 AP, 28% of the gain of 100 checks, difference to the top ten +0.37 [+0.11, +0.63]. OWLv2 +0.47, 47%, +0.19 [-0.07, +0.46]. Cost rule met, half-gain rule missed on both. Secondary: at about 50 checks +2.04 and +1.19, against +2.18 and +1.01 for the 100 most confident boxes. CLIP on OWLv2 gains nothing (weight 0). Numbers: `results/p8a/class_balanced_{yw,owl}.json`.
