# P11: low-FPR resolution audit of LLM watermark / AI-text detector evaluations

Status: PRE-REGISTERED 2026-10-31. Sections 0-9 are committed BEFORE any data download, generation, scoring or paper coding. Results are appended below the line "RESULTS" only after the analysis script ran. Source: `docs/research/gap-search/wave3-novelty-recheck-2026-10-31.md` (Gap 1), `docs/research/gap-search/wave3-out-of-box-2026-10-31.md` (Gap 1).

## 0. Question
(A) How many human-text negatives are needed before a claimed TPR at 1% / 0.1% / 0.01% FPR is resolved? (B) What negative-set sizes do published watermark / detector papers report next to such numbers, and what intervals would an honest analysis give? (C) How often does the ranking of schemes change when the negative set is the size typically used?

## 1. Pre-emption check (done before registration)
- The 2026 ScienceDirect systematic review ("Are LLM watermarks reliable in practice?", 172 studies per snippet): ScienceDirect returned 403 earlier (recheck doc); a search today could not locate it elsewhere. NOT READ; no bypass attempted. Status: unresolved risk, stated in the results. Rule K3 below handles it.
- Adjacent 2026 survey read via alphaxiv text: arXiv 2607.10103 "A Survey on LLM Watermarking: Theory and Deployment". It calls itself a systematization, not an exhaustive systematic review; it does not tabulate negative-set sizes, gives no confidence intervals, no rank-stability analysis (its text only asks for reporting FPR at realistic operating points and notes TPR-at-FPR is common). It does not pre-empt this plan.
- Prior art kept from the recheck: Three Bricks 2308.00113 (empirical FPR needs more than 1k negatives; calibrates test statistic, no ranking analysis), RAID 2405.07940 (reports FPR, no CI), 2412.05139, MIA analogue 2605.25819. Not novel: binomial arithmetic.

## 2. Licences (verified from official pages 2026-10-31, before use)
| asset | licence | source checked |
|---|---|---|
| allenai/c4 (English validation shards) | ODC-By 1.0; also bound by Common Crawl terms of use for the content | HF dataset card README (raw) and HF API tag, fetched today |
| Qwen/Qwen2.5-0.5B (generator, base model) | Apache-2.0 | HF model card README (license: apache-2.0, license_link to repo LICENSE) and HF API, fetched today |
| Watermark algorithms | reimplemented from the papers (KGW 2301.10226, Unigram 2306.17439); no third-party code or weights used | n/a |
| RAID | NOT used (per-source text licences inside it not verified) | n/a |
Only derived scalar scores (z-scores) are stored in the repo, no C4 text. No employer data. No credentials in repo.

## 3. Data and compute
- Negatives: human C4-en validation text, shards 00000 and 00001 of 8 (`en/c4-validation.0000{0,1}-of-00008.json.gz`, 40 MB each), keep documents with at least 250 tokens under the Qwen2.5 tokenizer, truncate to T = 100 tokens (first 100). Fixed split by document order (seeded shuffle, seed 20261031): pool A (resampling source, 6,000 docs) and pool B (reference/holdout, all remaining, expected about 10,000 or more).
- Prompts for positives: shard 00002, first 2,000 docs with at least 250 tokens, first 50 tokens as prompt; disjoint from negatives.
- Schemes (6 configs, same generator, T = 100 new tokens, multinomial sampling temperature 1.0, 2,000 prompts each; same prompts across configs, so paired by prompt index): KGW(gamma .25, delta 2.0), KGW(.25, 1.75), KGW(.25, 1.5), KGW(.25, 1.0), KGW(.5, 2.0) (all one-token-context hash, key fixed), Unigram(gamma .25, delta 2.0). Detection statistic: z-score of green-token count over the 100 scored tokens (T tokens exactly; generations ending early are padded by suppressing EOS).
- Variants of one scheme at close strengths are chosen deliberately so that true differences are small and ranking is a stress test; this is a limitation (not a survey of real schemes) and is stated.
- Negatives are scored with each of the 6 detectors (CPU; no model forward needed beyond tokenisation).
- GPU: generation only, free Kaggle T4, budget at most 3 GPU h (expected under 1 h; 12,000 generations x 100 tokens x 0.5B). No paid compute. Kaggle CLI uses the owner's existing local credentials, none printed.

## 4. Metrics and estimands
Operating rule (what a paper does): given n negatives and alpha, sort negative scores descending, k = floor(alpha n), threshold t = the (k+1)-th largest; call a text watermarked if score > t; TPR is the fraction of positives above t. If k = 0 (n < 1/alpha) the threshold is the maximum negative and the claimed FPR "alpha" is not observable.
1. Required n: analytic (Clopper-Pearson / rule of three: n for upper bound alpha at 95% with zero exceedances is about 3/alpha; n for relative half-width 50% on a rate alpha is about 16/alpha); tabulated for alpha in {1e-2, 1e-3, 1e-4}.
2. Resolution experiment (alpha in {1e-2, 1e-3}; 1e-4 is NOT resolvable with pool B and is reported as such): for n in {100, 200, 500, 1k, 2k, 5k} and R = 2,000 resamples (n negatives drawn without replacement from pool A; positives resampled by bootstrap over prompt index, paired across configs):
   a. honest interval for TPR@alpha: joint percentile bootstrap over negatives and positives with threshold re-estimated, 95%. Compared with the naive interval (Clopper-Pearson over positives at a fixed threshold). Report median half-widths per config.
   b. realised true FPR of the chosen threshold, evaluated on pool B; fraction of resamples where true FPR exceeds alpha; median true FPR.
   c. ranking stability: reference ordering of the 6 configs = ordering of TPR at the pool-B threshold (threshold from all of pool B, full positives); per resample, ordering by TPR@alpha from the n-negative threshold; metrics: Kendall tau-b to reference (ties average), P(top-1 equal), P(complete order of top 4 preserved), pairwise: fraction of 15 config pairs whose ordering differs from reference.
   d. paired difference test: for adjacent pairs in the reference ordering, paired bootstrap (same negatives, same prompt indices) 95% CI of TPR difference; fraction of resamples whose CI excludes 0.
3. Literature audit (B): at least 40 papers (target 40, 2023-01 to 2026-10, arXiv ids resolved to titles), watermark detection or AI-generated-text detection papers that report a TPR at a stated FPR or an FPR (or an AUROC-only paper is excluded). Coded fields from the paper's own readable text: n_neg (number of human/unwatermarked texts used for the FPR/threshold), operating points reported (1%, 0.1%, 0.01% or other), whether any interval/bootstrap/error bar over the test set is reported, whether n_neg is stated, whether the lowest claimed FPR is below 1/n_neg ("unresolved claim": alpha < 3/n_neg by the rule of three), and whether a ranking claim (best method) is made at that FPR. `not_stated` is mandatory; no inference. Double coding: a different subagent blind-recodes a random 25% (seed `Random(20261031)`); percent agreement and kappa on n_neg-stated and unresolved-claim fields. Calculation from papers' stated n_neg of Clopper-Pearson 95% intervals for the claimed FPR (k=0 observed) is done by script from the coded values. Candidate sources: arXiv API keyword queries (3 to 6), citations lists of Three Bricks, RAID, WaterPark 2411.13425, MarkLLM-style benchmarks; stop at 40 or when two consecutive queries add no eligible paper. Not searched is stated.

## 5. Hypotheses
- H1: at n_neg = 200 the TPR@1% ordering of the 6 configs is NOT preserved in at least 95% of resamples, and/or the honest median half-width of TPR@1% exceeds 5 points.
- H2: at alpha = 0.1% the same holds at n_neg = 1,000.
- H3: a majority of coded papers that claim TPR at FPR <= 0.1% state n_neg < 3/alpha, or do not state n_neg.

## 6. Kill rules (pre-registered)
- K1 (effect null): at n_neg = 200 and alpha = 1%, the ordering of the top 4 configs is preserved in at least 95% of resamples AND the median honest 95% CI half-width of TPR@1% is at most 5 points (over configs). Then: no resolution problem at typical sizes; write a null note only; H2 is then evaluated separately and reported but does not rescue a paper.
- K2 (audit too thin): fewer than 15 coded papers state n_neg in readable text: drop the literature-audit claim; remaining deliverable is the experiment note only.
- K3 (prior art): the unread ScienceDirect review (if it becomes readable) or any paper found on re-search that tabulates n_neg or rank stability: KILLED. If the review stays unreadable, the status is "not pre-empted as far as checkable; risk open", not clear.
- Not a kill: reference ordering with ties (reported as is).

## 7. What a null means
If K1 fires: with realistic configs at T = 100 tokens, 200 negatives are enough to rank watermark variants at 1% FPR; the field's small test sets are not the weak point at 1%, the concern is confined to 0.1% and below. Report plainly; P11 becomes a short note citing the arithmetic; no paper. If K2 fires alone, the experiment may still stand as a note.

## 8. If it survives: the paper
A 6-8 page measurement note (TMLR / evaluation workshop target): (1) table of required n_neg per alpha; (2) the audit counts (how many papers state n_neg, how many claim unresolved low-FPR numbers); (3) rank-flip probabilities and honest CIs from the reference experiment; (4) a reporting checklist (state n_neg, report Clopper-Pearson / bootstrap CI over both classes, do not claim alpha < 3/n_neg). Not claimed: novelty of binomial arithmetic; generality beyond the tested configs, generator, domain (C4), length (100 tokens); applicability to neural AI-text detectors (not run; only literature-audited).

## 9. Threats to validity
Single generator (0.5B), single domain, T = 100; configs are variants of two scheme families (KGW, Unigram), not Gumbel/SynthID schemes or neural detectors; human negatives from C4 only; pool B holds about 10k negatives so alpha = 0.1% reference is noisy (about 10 exceedances) and 0.01% is out of reach; literature coding by language-model coders sharing one family; convenience sample of papers; ScienceDirect review unread. Deviations will be listed as dated amendments, never edited above.

## 10. Reproduce
`scripts/watermark_lowfpr/` (to be written after this commit): `prep_negatives.py`, `gen_kaggle.py` (Kaggle notebook generating positives and scores), `analyze.py`; small outputs to `results/watermark_lowfpr/*.json`.

RESULTS

### Results (2026-10-31; sources: `results/watermark_lowfpr/{resolution,lit_audit,lit_recode_agreement,run_meta}.json`)

**Verdict in one paragraph.** Literal K1 (an AND of two conditions) does NOT fire, but the experiment is only weakly informative and is not a clean confirmation of H1/H2. Top-4 ordering at n_neg = 200, 1% FPR is preserved in 20.5% of resamples (needs 95% to count as a null), while the honest TPR half-width is 0.3 points (below 5). The ordering failures are among configs whose true TPRs differ by under 0.6 points (saturation at T = 100, see below). K2 does not fire (30 of 48 papers state n_neg). K3: not checkable for the ScienceDirect review (unreadable, risk open); no other prior art found. No paper claim is made on this evidence alone; the status is "survives narrowly, design caveat", i.e. a short measurement note at most.

**Setup as run.** 45,433 C4 negatives (pool A = first 6,000 after seeded shuffle, pool B = 39,433), 2,000 positives per config, T = 100, mean z of positives 8.5 / 7.3 / 6.2 / 4.0 / 6.4 / 8.9 (KGW d2.0 / d1.75 / d1.5 / d1.0 / g.5 d2.0 / Unigram). GPU: about 0.25 h free Kaggle T4 (v1 crashed on a code bug after about 2 min; no other GPU use). Deviation: the "naive" interval was implemented as a positives-only bootstrap at fixed threshold, not Clopper-Pearson (they are close); the honest interval uses 100 inner bootstrap draws on the first 300 resamples per n.

**R1. Required n (arithmetic, not new).** Zero exceedances with 95% upper bound <= alpha needs 299 / 2,995 / 29,956 negatives for alpha = 1e-2 / 1e-3 / 1e-4; 50% relative half-width on the rate needs roughly 1,600 / 16,000 / 160,000. Pool B (39,433) resolves 1% and roughly 0.1% (39 exceedances) but 0.01% would need about 30,000 for zero exceedances only; it was not evaluated.

**R2. Reference TPR (pool-B threshold).** At 1% FPR: KGW d2.0 0.998, Unigram 0.998, d1.75 0.997, g.5 0.9945, d1.5 0.9935, d1.0 0.8085. At 0.1%: 0.997 / 0.9915 (g.5) / 0.991 (Unigram) / 0.987 / 0.946 / 0.485. Five of six configs are within 0.5 points at 1%: the stress test is saturated.

**R3. Ranking stability (R = 2,000, 500 at n = 5,000; Kendall tau-b to reference, top-4 order preserved).**
| alpha | n_neg | tau | P(top-4 order kept) | P(top-1 same) | adjacent pairs CI excludes 0 | frac. resamples true FPR > alpha |
|---|---|---|---|---|---|---|
| 1% | 100 | 0.80 | 0.19 | 0.51 | 4 of 5 pairs almost never; only d1.5 vs d1.0 always | 0.61 |
| 1% | 200 | 0.82 | 0.21 | 0.53 | same | 0.52 |
| 1% | 1000 | 0.84 | 0.19 | 0.44 | same | 0.21 |
| 1% | 5000 | 0.84 | 0.14 | 0.35 | same | 0.00 |
| 0.1% | 200 | 0.69 | 0.03 | 0.56 | 0.50 / 0.20 / 0.03 / 0.94 / 1.0 | 0.88 |
| 0.1% | 1000 | 0.77 | 0.07 | 0.70 | 0.57 / 0.07 / 0.03 / 1.0 / 1.0 | 0.87 |
| 0.1% | 5000 | 0.82 | 0.15 | 0.92 | 0.80 / 0.00 / 0.00 / 1.0 / 1.0 | 1.00 |
Reading: ranking agreement with the pool-B ordering does not improve with n_neg at 1% (tau 0.80 to 0.84, top-1 agreement falls) because the reference order is itself a noisy ordering of near-tied configs; it is mostly a ties problem, not a negative-count problem. The informative result is the paired test: the only pair separated at 1% is d1.5 vs d1.0; the 4 near-tied pairs are almost never resolved at any n_neg up to 5,000 (CI excludes 0 in at most 9% at n = 100 and 0-2% at n >= 1000 at 1%), which is the honest statement that those schemes are indistinguishable at this test size.

**R4. Threshold calibration.** The empirical-quantile threshold fails to deliver the nominal FPR in many resamples at 0.1% (true FPR on pool B exceeded 0.1% in 88% of resamples at n = 200, 87% at n = 1000, 100% at n = 5000; median 0.31%, 0.20%, 0.13%). At 1% it exceeded 1% in 52% of resamples at n = 200, 21% at n = 1000, 0% at 5000 (median 1.3% at n = 200, 0.8% at larger n; z-scores of 100 tokens are discrete, so ties push the realised FPR below the nominal at large n). Caveat: part of the 0.1% violation at large n is the discrete-tie / (k+1)-th-order-statistic convention, not only sampling noise.

**R5. Honest vs naive width.** Honest half-width 0.3 to 0.7 points vs naive 0.2 to 0.4 points; both tiny because TPR is near 1. K1's 5-point criterion is therefore trivially met and is uninformative here. Not claimed: that honest intervals are wide at moderate TPR (the tested configs mostly do not have moderate TPR). A d1.0-like regime (TPR 0.5 to 0.8) is the relevant one and only one config sits there.

**R6. Literature audit (48 papers coded by language-model coders, convenience sample; not exhaustive).** 30 state a readable n_neg (62%); median stated n_neg 1,000; 14 of 30 use at most 500 and 18 at most 1,000. 37 report a lowest FPR at or below 1%; of those, 13 do not state n_neg. 11 report 0.1% or lower; of those 4 state n_neg below the rule-of-three floor (claimed alpha < 3/n_neg) and 4 do not state n_neg. Overall 6 of 27 papers with n_neg and alpha stated make an unresolved claim. Only 6 of 48 report any test-set interval; 37 make a ranking claim at the reported low-FPR operating point; 10 verified FPR empirically on a large set. Blind recode of 12: agreement 10/12 (n_neg stated), 11/12 (interval), 9/12 (lowest FPR), 8/12 (ranking claim); the ranking-claim field is low-reliability and the 37 should be read as an upper bound. Not searched: Scholar, OpenReview, ACL anthology, 2023 and earlier workshop papers; slices were chosen by the coders' arXiv queries.

**R7. H1-H3 and what a paper would be.** H1 not supported as pre-registered on ranking (the failure is real but driven by near-ties, a design artefact). H2: at 0.1% the realised FPR violation and unresolved adjacent pairs support it, with the same near-tie caveat. H3: 4 of 11 papers claiming <= 0.1% state an n_neg below the rule-of-three floor and 4 more do not state n_neg, so about 8 of 11 are unresolved or unverifiable; no majority claim for those that state n_neg (4 of 7). A defensible output is a short reporting note (n_neg tables, audit counts, threshold-overshoot demonstration); a full paper would need a redone experiment with harder operating regimes (T = 25 to 50, more heterogeneous schemes, neural detectors) before claiming rank flips. Unchecked risks: the unread ScienceDirect review, one generator, one domain, discrete z.
