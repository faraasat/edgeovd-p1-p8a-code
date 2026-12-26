# P8: do strong prompt changes also look larger on small sets? (written 2026-12-26, before the script was run)

## Question
Section 6.3 of P8 says that decoding changes look larger on 1,000 images and prompt changes smaller. The prompt half rests on two mild changes on one detector (OWLv2, "a photo of" and synonyms). Is the size effect tied to the kind of change, or to how uniformly a change moves the classes?

## Known before this plan
- The seven first contrasts with their ratios and class directions (`results/p8a/small_set_test.json`, `effect_shape.json`). The idea below was formed on them.
- The full-set values of the seven new contrasts (`results/p8a/prompts_large.json`) and the values on the first small split, where the four YOLO-World contrasts are 1.2 to 1.5 times as large.
- Not seen: any subset value of the new contrasts, the class directions of any new contrast, anything on small sets for OWLv2 with definitions or templates.

## Data and contrasts
Same 13,000 images, same 200 subsets (40 per size, seed 0, `small_set_test.subsets`), same baseline (class names, per-class NMS 0.7), budget 300 as for the two earlier prompt contrasts. Budget 1,000 is reported and not counted.
YOLO-World: photo, def, namedef, tpl. OWLv2: def, namedef, tpl. All have a full-set size of at least 0.5 AP.

## Rules
- **Exaggerated**: ratio of the mean over the 40 subsets of 1,000 images to the full-set value at least 1.20, with its lower 95% limit above 1 (rule S1 of the first study).
- **One-way**: sum of absolute class changes over the absolute value of their sum, on the full set, at most 1.5.
- **Prediction**: one-way contrasts are exaggerated and the others are not. It holds if at least 6 of the 7 contrasts fall on the predicted side.
- If all seven are on one side of the one-way rule, the test cannot separate the two explanations by itself, and the paper says so.
- Reported, not counted: Spearman correlation of the gross/net value with the ratio over all 14 contrasts; the ratio after division by baseline AP.
- If any of the seven prompt contrasts is exaggerated, the sentence "prompt effects look smaller" is withdrawn as a general statement, whatever the prediction does.

## Check before reading
Full-set values must match `prompts_large.json` within 0.05 AP. New inference on a free Kaggle GPU. No rule changes after results are seen.

## Result (2026-12-26; `results/p8a/prompt_sizes.json`)
Check passed: full-set values equal `prompts_large.json` (largest difference 0.000).

| Contrast, budget 300 | Full set | 1,000 images | Ratio (lower) | Gross/net | On predicted side |
|---|---|---|---|---|---|
| YOLO-World photo | -2.80 | -3.76 | 1.34 (1.28) | 1.55 | no |
| YOLO-World def | -8.16 | -11.73 | 1.44 (1.41) | 1.23 | yes |
| YOLO-World namedef | -5.18 | -7.41 | 1.43 (1.39) | 1.36 | yes |
| YOLO-World tpl | -3.20 | -4.43 | 1.38 (1.33) | 1.47 | yes |
| OWLv2 def | -13.00 | -14.62 | 1.13 (1.11) | 1.18 | no |
| OWLv2 namedef | -6.04 | -6.25 | 1.03 (1.01) | 1.501 | yes |
| OWLv2 tpl | -0.77 | -0.37 | 0.49 (0.34) | 4.60 | yes |

- **Prediction fails**: 5 of 7, 6 were needed. The seven are not all on one side of the one-way rule (4 and 3), so the test could separate.
- Four prompt contrasts are exaggerated, so "prompt effects look smaller" is withdrawn from P8 as a general statement.
- Not counted: Spearman of gross/net with the ratio over 14 contrasts -0.91. Relative to AP, all nine prompt contrasts are below 1 (0.38 to 0.95), the five decoding contrasts 0.96 to 1.32. Seen after the run.
