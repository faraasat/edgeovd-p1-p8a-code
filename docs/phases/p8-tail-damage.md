# P8 tail-damage test: is INT8 damage concentrated on rare classes? (pre-registration)

Written 2026-10-30 BEFORE any analysis of per-group numbers (only file structure was inspected). Motivation: scouts `docs/research/scout/rs-underwater-industrial-medical.md` (idea B), `insects-agri-wildlife.md` (C2), `scholar-gap-ranking-2026-10-30.md` (N3). Descriptive H7 of `p1-full-minival-int8.md` already reports APr loss ~3x APf loss for mer; this note adds uncertainty, a kill rule and the mer-vs-minmax contrast. Existing artefacts only, Mac CPU, no new builds.

## What the committed files contain (inspected before registering)
- `results/ovd_int8_v7_full_minival_summary.json` / `..._reports/`: per run (FP32 x1, minmax x5, mer k0 x5, k5 x3, k10 x3) lvis-api AP, APr, APc, APf (Fixed AP, 4809 images) at max_det 1000 and 300, plus 200 image-bootstrap replicates of AP/APr/APc/APf (same resample index across files: seed 0, same image list).
- NOT in the files: per-category AP, per-detection dumps, object-size bins (APs/APm/APl exist only for FP32 in `results/kaggle/lvis_eval_v2.json`). Consequences: H2 (size bins) is NOT testable; the category bootstrap and category permutation null cannot be run. These are reported as not done, not substituted. Only image-resampling and draw-resampling uncertainty is available, so intervals are a LOWER bound on true uncertainty for rare classes (rare AP rests on 70 categories/255 boxes per the caller; 35 with AP 0; those counts are not in the committed files, v6 first-1000 subset has 15 rare cats/54 instances in `ovd_int8_v6_calvar_fp32ref_report.json`).
- v6 (first 1000 images, standard AP, BUILTIN_REF): per-group APr/APc/APf for FP32, minmax n=128 (10 draws) and mer n=128 (3 draws): used only as a secondary descriptive replication, no CI claim beyond draw spread.

## Statistic
Relative drop d_g = 1 - AP_g(INT8)/AP_g(FP32), g in {r, c, f, all}; INT8 value = mean over draws of the same configuration. Primary config: mer k0 (5 draws); also minmax (5 draws). Primary metric: max_det 1000 (300 as robustness).
- R_ro = d_r/d_all (kill-rule ratio); R_rf = d_r/d_f.
- Uncertainty: 4000 iterations; each picks one image-bootstrap replicate b in 1..200 (FP32 and every INT8 file use the same b: paired) and resamples the draws with replacement; percentile 95% CI. Ratios with d_all <= 0 in an iteration are dropped and counted.

## Hypotheses
- H1: R_ro > 1 (rare relative drop larger than overall); also R_rf > 1. Supported only if the CI excludes 1.
- H2: size bins small/medium/large relative drops: NOT TESTABLE with committed files (see above).
- H3: mer reduces rare damage more than frequent damage: compare reduction in relative drop from minmax to mer for rare vs frequent, delta_g = d_g(minmax) - d_g(mer); report delta_r, delta_f, and delta_r/delta_f ratio-of-reductions of drops (CI by the same scheme). Descriptive; "tail-targeted" is not claimed unless delta_r - delta_f > 0 with CI excluding 0.

## Kill rule
If R_ro (mer, max_det 1000) < 1.5 AND its 95% CI includes 1, the report is: NULL, damage not shown to concentrate on the tail. If the point is >= 1.5 but CI includes 1, report "suggestive, not established" (and flag that category sampling is not in the CI). Same rule applied to minmax as a second, non-primary reading.

## Prior art (checked 2026-10-30, OpenAlex abstracts; arXiv API rate-limited, scripts/gscholar.sh returned EMPTY)
- Hooker et al., 1911.05248 "What Do Compressed Deep Neural Networks Forget?": compression (pruning and quantization) conceals disproportionate damage on a small subset of classes/exemplars (classification).
- Hooker et al., 2010.03058 "Characterising Bias in Compressed Models": same, on classes and sensitive attributes.
- 2606.04920 (2026) long-tailed quantization method (recognition), 2603.05964 QATMA (quantization-aware training for OVD).
- No verified prior work found on tail/rare-class-specific PTQ damage of open-vocabulary DETECTORS on LVIS. Not a novelty claim; search was shallow (one OpenAlex pass). The finding, if any, extends a known classification result to a detector measurement.

## Results (2026-10-30; raw `results/levers/tail_damage_v7.json`; script `scripts/levers/tail_damage.py`; 4000 iterations, seed 0)
Relative drop vs FP32 (Fixed AP, max_det 1000), % [95% CI over image replicates x draws]. APr FP32 17.69, APc 22.15, APf 26.88, AP 24.05.
| config | rare | common | frequent | overall | R_ro = d_r/d_all |
|---|---|---|---|---|---|
| mer k0 (5 draws) | 12.5 [-2.4, 21.2] | 2.7 [0.5, 7.1] | 3.6 [2.0, 4.5] | 3.8 [2.2, 5.5] | 3.29 [-0.78, 5.41] |
| min/max (5 draws) | 20.7 [5.4, 32.6] | 15.1 [10.8, 17.8] | 9.2 [7.2, 10.6] | 12.3 [9.7, 13.4] | 1.68 [0.49, 2.69] |
- d_r/d_f: mer 3.51 [-0.83, 7.09]; min/max 2.24 [0.62, 3.65]. max_det 300: mer R_ro 4.06 [0.20, 7.11], min/max 1.99 [0.64, 3.03].
- Verdict H1/kill rule (mer, max_det 1000): point ratio 3.29 >= 1.5, but the CI includes 1 (85% of iterations > 1): SUGGESTIVE, NOT ESTABLISHED, and the CI omits category sampling, so it is optimistic. The kill rule (ratio < 1.5 with CI including 1) does not fire for mer (ratio >= 1.5) nor for min/max (1.68). Ordering of damage under min/max is monotone rare > common > frequent; under mer common (2.7%) is not above frequent (3.6%), so the effect is rare-only, resting on APr.
- H2: not testable (no per-size INT8 data).
- H3: reduction in relative drop, min/max minus mer (fraction of FP32 AP): rare 0.082 [-0.032, 0.218], common 0.124 [0.069, 0.147], frequent 0.057 [0.040, 0.073]. delta_r - delta_f = +0.025 [-0.087, 0.162]: no evidence that mer reduces tail damage more than head damage; in absolute terms mer helps common classes most.
- k5/k10 mixed precision: rare drops 10.6 / 9.0 vs 12.5 (CIs all include 0 or overlap); not a tail fix.
- v6 first-1000 replication (min/max n=128, 10 draws, standard AP, 15 rare cats/54 instances): relative drops rare 24.0, common 11.9, frequent 14.8, overall 14.3 (APr SD over draws 4.7 AP): rare/overall about 1.7, again compatible with the v7 min/max figure but common < frequent there. Draw spread of APr dominates.
- Not done (data absent): category bootstrap, category permutation null, effective rare-class counts from committed files.
