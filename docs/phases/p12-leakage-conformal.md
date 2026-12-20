# P12 pilot: data leakage and split-conformal coverage / set size on financial time series (Wave 3 G1)

Status: PRE-REGISTERED 2026-10-31 (sections 1-8 written and committed before any data was downloaded or any model was fit). Results appended below the line "RESULTS" only after the analysis script ran. Source: docs/research/gap-search/wave3-novelty-recheck-2026-10-31.md (Gap 3 / G1), docs/research/gap-search/wave3-finance-xai-data-2026-10-31.md. House style: docs/phases/p9-playwright-mutation.md.

## 1. Question
Do common leakage mistakes (overlapping forward-return labels under random splits, no purge/embargo, look-ahead scaling, a look-ahead feature, calibration rows copied from test) change the empirical coverage and set size of split-conformal prediction sets on financial time series, beyond the AUC-type point metrics studied in prior work? "Change" has two readings, both measured:
- A (reported): coverage and set size on the protocol's own test fold (what a leaky paper would report).
- B (deployed): coverage and set size when the same fitted model and calibration quantile are applied to a strictly later, purged final block (what the user would actually get).

## 2. Hypotheses
- H1: Some non-obvious leakage condition (C1 to C4 below) shifts reported (A) or deployed (B) coverage by at least 2 points, or set size by at least 0.10, relative to the clean protocol C0.
- H2 (informal expectation, not confirmatory): random splits with overlapping labels (C2) keep A coverage near 0.90 (exchangeable rows) but shrink set size, and the damage shows up in B (coverage below 0.90).
- H3: the positive control C5 (duplicate calibration rows) shifts coverage by the theory-expected sign (down on B, up on A). If C5 shows nothing, the pipeline is suspect.

## 3. Data (public only, licence verified on official pages before use)
- Source: Board of Governors of the Federal Reserve System, H.10 daily foreign-exchange rates (noon buying rates in New York) and H.15 10-year Treasury constant-maturity yield (DGS10), retrieved as CSV from FRED (fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES, no API key, no account). Series: all H.10 daily FX series that FRED serves with data from 1999 or earlier through 2026, plus DGS10. Final list and row counts recorded in results.
- Licence evidence (read 2026-10-31): federalreserve.gov/disclaimer.htm states that Board website content is in the public domain and may be copied and distributed without permission, with citation of the Board as source, excluding non-Board material. FRED series pages DEXUSEU and DGS10 are tagged "Public Domain: Citation Requested" with source "Board of Governors of the Federal Reserve System (US)", but also carry the generic sentence "Data in this graph are copyrighted. Please review the copyright information in the series notes"; the series notes do not address copyright further. This ambiguity is RECORDED: I treat the underlying Board data as public domain (Board policy) and cite Board plus FRED. Raw CSVs are NOT committed (data/ is gitignored); only derived summary statistics are committed. If any series page states a different owner, that series is dropped and listed.
- No employer data, no paid data, no scraping of terms-restricted vendors (Yahoo/Stooq/S&P series not used).

## 4. Tasks, features, models
- Per series, daily log return r_t (FX: log ratio of rate; DGS10: first difference in percentage points). Rows with missing values dropped (holidays).
- Features at t (causal): r_t, r_{t-1}, ..., r_{t-4}; 5-day and 20-day realised volatility (std of r); 20-day mean return.
- Task D (direction, near-null signal): y = 1[sum r_{t+1..t+5} > 0]. Task V (volatility regime, real signal): y = 1[sum |r_{t+1..t+5}| > trailing 250-day median of the same 5-day abs-sum, computed from past data only]. Both have h = 5 overlapping labels.
- Models: logistic regression (standardised features, C=1) and HistGradientBoostingClassifier (max_iter 100, max_depth 3, lr 0.1, early stopping off), fixed, no tuning. Fixed seed 20261031 for everything stochastic.
- Conformal: split-conformal LAC for binary labels, nonconformity 1 - p(y), finite-sample quantile ceil((n+1)(1-alpha))/n, alpha = 0.1. Set size in {0,1,2}.

## 5. Protocol and leakage conditions (fixed before runs)
Each series' rows are cut into a pool (first 80%) and a final block (last 20%). The final block is the deployed test (B) and is always separated from the pool by a purge of h = 5 rows. Within the pool, a condition decides how rows go to train (60%), calibration (20%) and protocol test (20%, reading A):
- C0 clean: chronological order, purge 5 rows between train/cal and cal/test.
- C1 no purge: chronological, no gap (overlapping labels straddle block edges).
- C2 random split: rows assigned uniformly at random (20 seeds), no purge.
- C3 look-ahead scaler: C0 but the feature standardiser (LR only; GBM is scale-invariant and so a built-in negative control) is fit on the whole series including the final block.
- C4 feature leakage: C0 plus an extra feature equal to r_{t+1} (a component of the label) in pool train/cal/test; at the final block the feature is unavailable and set to 0 (deployment of a model that learned to rely on it).
- C5 positive control: C0 but 10% of the protocol-test rows are copied into the calibration set.
Reading B: model and quantile from the condition applied unchanged to the final block.
Units: series x task x model, each condition. For random conditions the cell value is the mean over 20 seeds.

## 6. Metrics and statistics
- Primary: coverage gap = empirical coverage - 0.90, and mean set size, per condition and reading, plus paired differences vs C0 (same series, task, model).
- Uncertainty: two-level. Within a cell, moving-block bootstrap over calendar-time blocks of 60 rows of the evaluated fold (resampling indicator vectors by block) for within-series CIs; across cells, cluster bootstrap over series (10,000 resamples, fixed seed) with the block-bootstrap draw nested inside each resample, so intervals reflect time blocks and series. Percentile 95% CIs. Tasks and models averaged with equal weight inside a series; results also reported separately per task and per model.
- Pre-registered practical thresholds: coverage 2 percentage points; set size 0.10.
- Also reported (descriptive): empty-set rate, AUC of each model on A and B, per-series spread. No selection of series or conditions after seeing results.

## 7. Kill rule and meaning of a null
- K1 prior art: done below; no paper found that already maps leakage classes to conformal coverage and set size across multiple datasets. Not pre-empted (see section 8).
- K2 sanity: if C5 (positive control) shows no shift in coverage on A or B (|diff| < 1 point, CI includes 0), the pipeline is declared unfit and nothing else is interpreted.
- K3 null: if for every non-obvious condition (C1 to C4), both readings and both outcomes, the paired CI against C0 lies inside +/-2 points (coverage) and +/-0.10 (set size), report a NULL: on these data, those leakage classes do not move conformal coverage or size beyond the thresholds; no atlas paper, at most a short negative-result note. A null is not evidence for all financial data: only FX/rates daily series with 5-day labels, two small model families.
- K4 value: if the only conditions whose CI excludes the thresholds are theory-obvious (C5, and/or C2 on reading B alone), the idea is a workshop note, not a paper.
- K5 decomposition: if effects appear only on task V or only on LR, say so; do not pool away.
- No enlargement of N, retuning of models, or adding conditions after seeing results in this phase.

## 8. Prior-art check (2026-10-31)
- 2604.04199 (Roth, "Which Leakage Types Matter?", v2 2026-05-29): abstract re-read today: 28 counterfactual experiments, 2,047 i.i.d. tabular datasets plus a 129-dataset temporal boundary experiment; effects are expressed on performance metrics; no mention of conformal prediction, prediction-set coverage or finance. Does not pre-empt.
- Scholar snippet 1: Lamhour et al., "Interpolation Confounds Conformal Calibration in Agricultural Sensor Forecasting: A Leakage-Free Multi-Horizon Evaluation Protocol" (IEEE, 2026, ieeexplore document 11744072; abstract snippet read via Google Scholar, full text NOT read). Shows that uncapped interpolation onto a regular grid can manufacture apparent shift and collapsing conformal coverage across three agricultural datasets. Same family of question (a preprocessing leakage and conformal coverage) but a single leakage class, agricultural sensors, not finance, not a multi-class comparison, no look-ahead/overlap/random-split conditions. Adjacent; does not pre-empt the plan, but must be cited and the claim kept to "multi-class, financial".
- Scholar snippet 2: Inam et al., "Leakage-Free Spatiotemporal Count Forecasting: Benchmarking Sixteen ML Architectures with Conformal Uncertainty and Consensus Attribution" (VAWKUM Trans. Comput. Sci., 2026; snippet only). A leakage-free protocol paper with conformal intervals; applies a safeguard and does not measure leaky vs clean. Does not pre-empt.
- Other adjacent (from the recheck doc, not re-read): 2609.30721 (overlapping windows inflate Type-I error, not conformal), Zeng et al. ICML 2025 (tuning bias in conformal prediction).
- Not searched: OpenAlex and Semantic Scholar (rate limited earlier today per the recheck doc), so absence claims remain bounded. Not a systematic review.

## 9. Threats to validity
FX and a rate series only, daily, one label horizon; the direction task is near-random so conformal sets will be mostly size 2 (the V task carries the signal); the final block shares one regime per series so B is one realisation per series (block bootstrap does not create new regimes); series are cross-correlated (USD factor), so the effective number of independent clusters is below the series count and cluster CIs may be optimistic; C4/C5 are constructed leaks; models are untuned; FRED licence text is ambiguous (section 3).

## 10. If it survives
A 6 to 8 page measurement paper, "Which leakages break conformal prediction on financial time series?", target TMLR or a workshop (free venues preferred per the repo's fee rule), with the code and the small json summaries; claims limited to the classes and data actually run. If only C5/C2-on-B survive: no paper.

## 11. Reproduce
`python scripts/leakage_conformal/run.py` (downloads FRED CSVs to a gitignored cache, writes results/leakage_conformal/summary.json). Needs numpy, pandas, scikit-learn.

RESULTS

Source for every number: results/leakage_conformal/summary.json (script scripts/leakage_conformal/run.py, seed 20261031, 383 s on CPU; per-series values in per_series_cov_size_empty.json, series row counts in series_meta.json). No data had been downloaded and no model fit when the pre-registration was committed (ea99ee3). Environment: numpy/pandas/scikit-learn 1.9.1 in a throwaway uv venv.

### Setup as run
20 series (19 H.10 FX series + DGS10), 6,718 to 13,745 usable daily rows each, all through 2026-10-23; 2 tasks x 2 models x 6 conditions, 20 seeds for C2. Pool = first 80%, deployed block B = last 20% (about 1,300 to 2,700 rows). Series are strongly cross-correlated (USD factor), so 20 clusters overstate independence. Implementation note: for reading A the bootstrap resamples 60-row blocks over the whole pool for every condition (chronological protocols only have data in the last quarter), a coarse but common scheme.

### Results (all 4 cells pooled; coverage nominal 0.90; paired diff vs C0 with 95% CI)
| Cond | A coverage | A size | A d-cov vs C0 | A d-size | B coverage | B size | B d-cov | B d-size |
|---|---|---|---|---|---|---|---|---|
| C0 clean | 0.865 | 1.689 | ref | ref | 0.888 | 1.748 | ref | ref |
| C1 no purge | 0.866 | 1.690 | +0.001 [-0.001,+0.003] | +0.002 | 0.889 | 1.749 | +0.001 [-0.001,+0.002] | +0.001 |
| C2 random split | 0.900 | 1.708 | +0.035 [+0.015,+0.057] | +0.019 [-0.028,+0.066] | 0.901 | 1.773 | +0.013 [+0.001,+0.031] | +0.025 [0.000,+0.060] |
| C3 look-ahead scaler | 0.865 | 1.689 | 0.000 | 0.000 | 0.888 | 1.748 | 0.000 | 0.000 |
| C4 look-ahead feature | 0.869 | 1.578 | +0.004 [-0.003,+0.011] | -0.110 [-0.124,-0.093] | 0.908 | 1.785 | +0.020 [+0.002,+0.036] | +0.037 [+0.002,+0.070] |
| C5 duplicated cal rows | 0.870 | 1.699 | +0.005 [+0.001,+0.012] | +0.011 [+0.002,+0.024] | 0.893 | 1.759 | +0.005 [+0.001,+0.012] | +0.011 |

Mean AUC (A / B): C0 0.555 / 0.543; C2 0.601 / 0.545; C4 0.671 / 0.541. Clean chronological coverage is itself below 0.90 (A gap -3.5 points, CI -5.7 to -1.5; B gap -1.2 points, CI -3.1 to +0.3) because calibration and test blocks are not exchangeable.

By task (paired d vs C0), where the pooled numbers hide structure:
- C4 on B: task D (direction, AUC about 0.50) coverage +7.4 points [+3.9,+9.7], size +0.146 [+0.075,+0.190]; task V (volatility) coverage -3.5 points [-6.0,-0.8], size -0.072 [-0.123,-0.019]. Sign flips by task; pooled effect is a mixture. By model, C4 on B is LR +3.7 points [+1.8,+5.1] but HGB +0.3 points [-2.3,+3.0].
- C4 on A, task D: size -0.176 [-0.198,-0.150] (sets look much sharper) with coverage unchanged.
- C2 on A: about +3.5 points in both tasks and both models (+3.7 LR, +3.3 HGB).

### Verdict against the pre-registered rule
- K2 (positive control): C5 coverage shift is small (+0.5 points on A and B, CIs exclude 0, below 1 point). The control is not "no shift", so the pipeline is not declared unfit, but B moved up while H3 expected down; H3 is only half supported (A direction right, B direction wrong, both tiny). The control is weak at a 10% copy rate.
- K3 (null): NOT met as a whole. C1 (no purge) and C3 (look-ahead scaler) are clean nulls: all CIs inside +/-0.3 points and +/-0.01 size, hence benign on these data (C3 is a built-in null for HGB). But C2 and C4 are not inside the thresholds.
- Beyond-threshold effects (point estimate >= 2 points or >= 0.10 size, CI excluding zero, but several CIs straddle the threshold itself): C2 reading A coverage +3.5 points (CI includes 2); C4 reading A size -0.110 (CI upper end -0.093 touches -0.10); C4 task D reading B coverage +7.4 / size +0.146 (CI excludes thresholds on size only at its lower end).
- K4 (value): the surviving effects are (i) random splits report exactly nominal coverage (0.900) while clean chronological splits report 0.865, i.e. a random split hides temporal non-exchangeability by 3.5 points, mostly an exchangeability effect that theory predicts; reading B shows the damage is small (+1.3 points, CI [0.1,3.1]); (ii) a look-ahead feature shrinks reported set size by about 0.11 (0.18 on the direction task) and then breaks deployed coverage with task-dependent sign. (ii) is a constructed label-component leak and its direction on B depends on how the missing feature is imputed (set to 0 here). Net: this is a workshop-note level result, not an atlas-paper result. The pilot does NOT show that benign classes (no purge, look-ahead scaler) matter, and does not show a large deployed-coverage failure under the realistic leak (random split).
- K5: effects are task- and model-dependent (C4 B: sign flips by task; LR vs HGB), so pooled numbers must not be quoted alone.
- Recommendation: do not invest in the full G1 atlas on this evidence; if pursued, the narrow, honest claim is "temporally clean conformal on daily FX/rates is near-valid (B gap -1.2 points); random-split evaluation overstates validity by about 3.5 points and look-ahead features overstate sharpness". Not run: tabular OpenML arm, other leakage classes (grouped rows, calibrator selection on test).
- Licence: all series Board of Governors H.10/H.15 via FRED; see section 3 for the ambiguity recorded. No raw CSVs committed.
