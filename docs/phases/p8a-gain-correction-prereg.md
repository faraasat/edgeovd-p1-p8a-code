# P8: can a gain measured on a small set be corrected to its full-set size?

Rules written on 30 December 2026 before any corrected value was computed. The uncorrected values and the full-set values of all contrasts were already known (`results/p8a/small_set_test.json`). They cannot influence the method, because it has no fitted setting, but the choice between its variants is made on other images only.

## Idea
AP on a small set is too high because a correct box is compared with few boxes from other images. For a correct box in a sample of n images, count the boxes of its class that score higher: a from its own image, b from the other n - 1 images. In a set of N images the expected number is a + b (N - 1) / (n - 1). Do this for correct and wrong boxes, form the precision at that box, and average over all labelled objects. No label outside the small set is used.

## Variants, chosen on the 4,000 images outside the confirm set (n = 500, N = 4,000, 40 random subsets)
- A: as above.
- B: as A, with precision made non-increasing along recall, as LVIS does.
- A0, B0: the same, with all counts scaled, own image included.
- The variant with the lowest median error over the nine contrasts is frozen.

## Rival
Halves: measure the gain on the sample and on ten random halves, and continue the straight line in log n up to N.

## Contrasts
Nine: P1 to P7 of `p8a-small-set-prereg.md` and the budget change from 300 to 1,000 on both detectors.

## Pass, on the confirm set (n = 1,000, N = 13,000, 40 subsets), read once
Error = |mean corrected gain / full-set gain - 1|.
1. Median error over the nine contrasts is at most 0.10.
2. The mean corrected gain is closer to the full-set gain than the uncorrected mean in at least 8 of 9.
3. The root mean square error over single subsets is lower than uncorrected in at least 7 of 9.
4. The median error is at most half that of Halves.

All four are needed for "the correction works". n = 500 and 2,000 are reported as secondary. If no variant has a median error of at most 0.15 on the 4,000 images, stop before the confirm set.

## Check
With N = n, the standard evaluator's value for each full set must be reproduced from stored files, and variant A must equal the plain average precision at each correct box.

## Tuning result and freeze (30 December 2026, before the confirm run)
Median error on the 4,000 images: uncorrected 0.263, Halves 0.126, A 0.108, B 0.123, A0 0.035, B0 0.061. **A0 is frozen.** I had expected A to win, because it treats the own image exactly; it did not. On the confirm set Halves is computed at n = 1,000 only, to limit the computing time.

## Result on the confirm set (30 December 2026): FAIL
Median error at n = 1,000: uncorrected 0.573, A0 0.348, Halves 0.221. Rules 1 and 4 missed; 2 (closer in 9 of 9) and 3 (lower single-subset error in 8 of 9) met. A0 has a lower single-subset error than Halves in 9 of 9. At n = 500: 0.718 to 0.470. At n = 2,000: 0.450 to 0.270. Numbers: `results/p8a/gain_correction_confirm.json`. The tuning success (0.035) did not carry over. A better version would need new images for its test, because this set has now been read.
