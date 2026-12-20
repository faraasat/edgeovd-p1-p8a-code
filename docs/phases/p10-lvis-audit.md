# P10: protocol audit of reported LVIS open-vocabulary detection numbers

Status: PRE-REGISTRATION written 2026-10-31 BEFORE any candidate paper was read for coding. Results sections are appended below the line "RESULTS" only after coding is frozen. Source idea: `docs/research/scout/evaluation-audit.md` (C1, plus C2/C3 as measured sections).

## 0. Question
How comparable are published zero-shot LVIS box-AP numbers of open-vocabulary detectors, and how much do protocol choices move AP? Two parts: (A) a coded audit of what each paper states; (B) measured sensitivity on our own detector, used to estimate (not prove) how much of the reported inter-paper gaps protocol differences could explain.

## 1. Disclosure of prior reading (limits blinding)
Before this registration the owner's earlier sessions read (text) 1908.03195, 2102.01066, 2306.09683, 2411.14347 (scout), and YOLO-World 2401.17270, YOLOE 2503.07465, OVLW-DETR 2407.10655, OV-DEIM 2603.07022 (fair-comparison doc). Their fields are re-coded from the text fresh and flagged `previously_read: true`. Our measured numbers (section 5) already exist and are not re-derived.

## 2. Inclusion criteria
Include a paper if ALL hold:
1. Has an arXiv id (or the publisher page) that resolves to the matching title/authors (verified by fetching the abs page).
2. First public version dated 2021-01 to 2026-10.
3. Proposes or evaluates an open-vocabulary / text-prompted / grounding detector AND reports a zero-shot (no LVIS training images) LVIS box AP number in its own text or tables (minival or val; a number copied from another paper counts if it appears in a main table).
4. Full text readable (arXiv HTML or PDF text) without bypassing blocks.
Exclude: OV-LVIS base/novel protocol papers (Detic, RegionCLIP, F-VLM, etc.; different task, noted only); LVIS-trained or fine-tuned results; segmentation-only (mask AP only) papers; surveys.
Papers meeting 1,2,4 but whose LVIS result is only in a figure are recorded as `excluded_not_readable` with reason and counted in the kill rule as not readable.

Candidate list sources (all searched; counts reported):
S1. Comparison tables of YOLO-World, YOLOE, OWLv2, Grounding DINO 1.5, LLMDet, DINO-X, OVLW-DETR (rows = candidates).
S2. arXiv id resolution of known OVD names (GLIP, GLIPv2, OWL-ViT, Grounding DINO, MM-Grounding-DINO, DetCLIP v1-v3, OmDet-Turbo, T-Rex2, APE, OV-DINO, Open-Det, YOLO-UniOW, etc.).
S3. WebSearch queries (about 6-10) and `scripts/gscholar.sh "query" 5` (at most 5 gentle calls; stop on EMPTY; no retries or bypass).
Stopping rule: stop adding when two consecutive search queries yield no new eligible paper, or at 40 papers. Not searched is stated in the results.

## 3. Coding scheme (per paper; value `not_stated` is mandatory when the text does not say; never infer, never copy a protocol from the paper's cited baseline)
Fields, with controlled values (free text only in `evidence`):
| field | values |
|---|---|
| ap_variant | `standard` (LVIS API, default 300 dets/img, LVISEval) / `fixed` (Dave et al. Fixed AP) / `ap_pool` (AP-pool, Zhou et al. style or "pool") / `other:<x>` / `not_stated` |
| split | `minival` / `val` / `both` / `subset:<n>` / `not_stated` |
| det_cap | integer per image (100/300/1000/10000/other) / `not_stated` |
| prompts | `all_1203_at_once` / `chunked:<n>` / `per_image_gt_or_negatives` / `not_stated`; plus `synonyms_used`: yes/no/not_stated |
| box_or_mask | `box` / `mask` / `both` / `not_stated` (for the headline LVIS number) |
| nms | `multi_label` / `class_agnostic` / `per_class_single_label` / `not_stated` |
| freq_groups | which of AP, APr, APc, APf are reported |
| aprclaimed | `yes` if the text claims zero-shot rare-category ability from APr, else `no` |
| train_data | list from {LVIS, COCO, O365, GoldG, Flickr30k, VG, CC3M/CC12M, SA-1B, pseudo-labelled web, other:<x>, not_stated}; `lvis_images_in_training`: yes/no/not_stated; `dedup_stated`: yes/no |
| model_size | params or backbone string as stated, or `not_stated` |
| number_source | `own_eval` / `copied` / `mixed` / `not_stated` for the main LVIS table |
| headline | the reported AP/APr/APc/APf numbers as printed (for the best/first model in the main LVIS table) |
| mixes_protocols_in_table | yes/no/not_assessable: does the main LVIS comparison table place numbers in one column that the paper itself labels with different AP type, split, or cap (e.g. Fixed vs standard, minival vs val), or footnotes mixed provenance? |
| evidence | per field one paraphrase (no quotes beyond 15 words), with section/table pointer |
| source_url, retrieval_date, text_format (arxiv_html / pdf_text), previously_read |

"Readable" for the kill rule = the field has a value other than `not_stated` and `other` unresolved, found in the paper's own text (main text, appendix, caption, footnote). Evidence only in a code repo or only by pointing to another paper ("following X") counts as `not_stated` for the primary analysis; a secondary column `stated_via_reference` records it.

## 4. Double coding and agreement
- Coder 1: a coding pass in batches, each coding a disjoint batch with the scheme above (instructions embed this scheme).
- Coder 2: a second pass, blind to coder 1 output, codes a random 30% (round(0.3 N), at least 8 papers), sample drawn with `random.Random(20261031).sample` from the sorted list of coded arXiv ids, from the same URLs.
- Agreement: Cohen's kappa per categorical field (ap_variant, split, det_cap, prompts, box_or_mask, nms, number_source, mixes_protocols_in_table) and the pooled stated/not_stated agreement; report percent agreement as well because kappa is unstable with few papers and skewed categories. Disagreements are adjudicated by re-reading the cited section (me, not a coder), the adjudicated value is the final one, and the pre-adjudication kappa is what is reported.

## 5. Sensitivity (measured by us; one detector family)
Sources (committed files only): detection cap 50/100/200/300 (full 4809 minival, `docs/research/scout/eval_audit_feasibility.json`); cap 300 vs 1000 on full minival (about 1.8 AP, `docs/phases/p1-full-minival-int8.md`, H6) and on a 1000-image split (+3.45 [3.08, 4.32], `results/levers/decode_h1.json`); standard vs Fixed AP at 1000 dets (`results/kaggle/lvis_eval_v2.json`); 1000-image subset vs full (`eval_audit_feasibility.json` subset block); image bootstrap and class bootstrap (`eval_audit_boot.json`); prompt variants (`results/levers/prompt_summary.json`); vocabulary size (`vocab_scaling_summary.json`); minival vs val: only from a published paper (DINO-X), labelled model-specific. NMS mode: `decode_*` class-agnostic result.
Estimate rule (pre-registered): for every pair of published numbers in the audit where the two entries are the same model (or same family) reported under different stated protocols, compute the protocol gap predicted by our table and compare with the published gap; report as estimate with the CI of the measured effect where one exists; effects are NOT assumed additive or transferable across detectors; the summed range is only an illustrative envelope.

## 6. Kill rule (from the scout)
Stop the audit-paper plan (report a null) if EITHER:
(K1) fewer than 15 papers have AP variant, detection cap and split all readable from their own text;
(K2) more than 80% are consistent. Pre-registered definition: among all coded papers, the share whose (ap_variant, split, det_cap) tuple is fully stated AND equals the single most frequent fully-stated tuple. Reported also with fully-stated papers as denominator, and the share with mixes_protocols_in_table = no.
If K1 or K2 fires, the deliverable is reported as null plainly, and the write-up reverts to a short note.

## 7. Other pre-registered commitments
- Retrieval dates and URLs recorded per paper; `not_stated` honestly; no inference.
- Every number in results comes from `results/lvis_audit/coded_papers.json` or a committed result file.
- Prior-art check at the end (what audits of LVIS/OVD protocols already exist), bounded search, stated limits.
- Deviations will be listed as amendments with date, never edited into this section.

---
## RESULTS (2026-10-31; revised after independent verification `docs/research/p10-audit-verification-2026-10-31.md`; counts from `results/lvis_audit/coded_papers.json`)

**Status in one paragraph.** The pre-registered plan (an audit paper) is a NULL: kill rule K1 fired (see R2), so there is no audit paper. Only K1 and K2 were pre-registered outcomes. Every percentage below (R1) is POST HOC and EXPLORATORY, from a convenience sample of 27 eligible papers (34 + 1 candidates found from known names and a few queries, not an exhaustive search), coded by language-model coders. The descriptive observation may be cited in P1 only in that form (exploratory, bounded sample, not a precise prevalence estimate); it does not support an audit paper.

### R0. Process, deviations, amendments
- Candidate list: 35 arXiv ids resolved by the arXiv API (titles matched). VL-SAM-v3 (2605.03456) was added after verification found it missed (abs page resolves: "VL-SAM-v3: Memory-Guided Visual Priors for Open-World Object Detection", 2026-05-05; coded eligible). Two guessed ids were replaced after resolution (APE is 2312.02153; LAE-DINO dropped: remote sensing). Sources: known names and comparison tables, 3 arXiv-API keyword queries, 3 WebSearch queries. No `gscholar.sh` call. The stopping rule was not formally met and the sample is a convenience sample; verification showed one eligible paper was missed, so recall is below 100% by an unknown amount. Not searched: Google Scholar, OpenReview, publisher pages, papers before 2021.
- Coder 1: 4 coding passes; coder 2 (blind, 10 papers, `Random(20261031)`, k = round(0.3 x 34) = 10, drawn before VL-SAM-v3 was added); coder 3 (re-coded GLIP, GLIPv2, OWL-ViT, MM-Grounding-DINO, GenerateU, SAM 3, which the verifier could not re-check). All full texts read as PDF text, none blocked. A single coding process with no independent second coder was used; inter-coder agreement was not measured, so independence is limited.
- Amendment 1: `other:<resolved>` values count as readable in K1 if resolved from the paper's own text.
- Amendment 2: eligibility per section 2; 8 of 35 excluded: OV-LVIS base/novel (2410.08645, 2602.00531, 2605.03642); LVIS in training or exemplars (APE 2312.02153, GLEE 2312.09158, MQ-Det 2305.18980, SAM 3 2511.16719 whose own data table lists LVIS, although its text calls the results zero-shot); YOLOE-26 2602.00168 (LVIS only in segmentation tables, box AP not confirmable; a weak exclusion, K1 unaffected).
- Amendment 3 (after verification, 2026-10-31): (a) `det_cap` now means a per-image cap stated as applying to the AP number; other caps are recorded in `det_cap_other_unit` (DetCLIPv3: top 300 per chunk of 40 classes, 31 chunks, for Fixed AP; OWLv2: top 10,000 per class over the split for Fixed AP). Two caps that are inferences are separated: OVLW-DETR ("300 evaluation queries", ambiguous) and OV-DEIM's standard-AP 300 (from decoder queries). K1 is reported in a strict and a lenient reading. (b) YOLO-UniOW ap_variant recoded not_stated (text says "standard AP metrics, similar to YOLO-World", which itself uses Fixed AP; ambiguous). (c) DINO-X box_or_mask recoded box (text names a box AP column). (d) `mixes_protocols_in_table` = yes now includes silent mixes visible in the paper's own text: T-Rex2 puts GLIP-L 37.3 (GLIP's full 1203-category minival number) in a column labelled minival-804, an 804-category subset, without flagging it. The earlier statement that no coded paper mixes silently is withdrawn. (e) SAM 3 recoded ineligible. (f) Coder 3 values adopted where they follow the no-inference rule (GLIP and OWL-ViT number_source, GLIPv2 box_or_mask, GenerateU prompts: not_stated). Coder 1 vs coder 3 agree on 48 of 54 cells (6 papers x 9 fields).

### R1. Stated protocol fields, 27 eligible papers (POST HOC, EXPLORATORY; convenience sample)
| field | stated in own text | share |
|---|---|---|
| split (minival / val / both) | 27 | 100% |
| AP variant | 17 (Fixed 13, standard 2, both reported 2) | 63% |
| per-image detection cap, strict | 4 | 15% |
| any kind of cap incl. per-chunk, per-class and ambiguous "300 queries" | 7 | 26% |
| prompts / vocabulary handling | 7 | 26% |
| box vs mask named for the headline LVIS number | 4 | 15% |
| NMS mode | 1 | 4% |
| LVIS images not in training stated | 9 | 33% |
All 27 print AP, APr, APc, APf. Silent-mix or self-labelled mix in the main LVIS table: 2 papers (OWLv2 labels it, T-Rex2 does not); 23 no, 2 not assessable. OV-DEIM and VL-DINO print copied baseline rows in their Fixed column without a provenance footnote (observation, not recoded). 18 of 27 claim rare-category ability from APr. With the sample this small and non-random, treat the shares as indicative only.

### R2. Kill rule (pre-registered)
- K1: papers with AP variant, cap and split all readable: strict 4 (YOLO-World, Mamba-YOLO-World, OV-DEIM, VL-DINO); lenient (counting per-chunk, per-class and ambiguous caps) 7 (adds OWLv2, DetCLIPv3, OVLW-DETR). Both below 15, so **K1 FIRES**. It would still fire if every one of the 8 ineligible papers had all three fields (7 + 8 = 15 is not below 15, so that is not claimed; with the strict reading 4 + 8 = 12 < 15).
- K2 (prereg denominator: all coded papers): the most frequent fully stated tuple (Fixed AP, minival, 1000) = 2 of 35 coded = 6% (2 of 27 eligible = 7%; 2 of 4 strict = 50%). K2 does not fire; 3 distinct tuples among 4 strict papers, 6 among 7 lenient.
- Verdict: the plan is a null. The cause is that the per-image cap is rarely stated, not that protocols agree.

### R3. Inter-coder agreement (10 double-coded papers; pre-adjudication; one of the 10, 2605.03642, was ineligible and coder 2 left its fields empty, which counts as disagreement in every field and depresses all kappas)
| field | % agree | kappa |
|---|---|---|
| eligible | 100 | 1.00 |
| ap_variant | 80 | 0.68 |
| split | 90 | 0.86 |
| det_cap | 90 | 0.76 |
| prompts | 70 | 0.57 |
| box_or_mask | 50 | 0.18 |
| nms | 90 | 0.00 (nearly all not_stated; unstable) |
| number_source | 60 | 0.13 |
| mixes_protocols_in_table | 90 | 0.79 |
Pooled stated vs not_stated over six fields (8 papers eligible for both coders x 6 fields = 48 cells): 91.7% agree, kappa 0.83. The kappas were computed before amendment 3 and are not recomputed: they measure coder 1 vs coder 2 as originally coded, and amendment 3 changes only the adjudicated final values (verifier recomputation matches these figures). Main disagreements: whether a detection model with no mask result counts as box AP (the scheme forbids inference; coder 1 sometimes inferred), and number_source. Kill-rule fields (ap_variant, split, det_cap) have kappa 0.68-0.86; box_or_mask and number_source are low-reliability and not used for K1.

### R4. Sensitivity from our own measurements (YOLO-World S v2 FP32, one detector; estimates only)
| factor | measured effect | file |
|---|---|---|
| cap 50 / 100 / 200 / 300 (full 4809, Fixed AP) | AP 16.02 / 18.82 / 21.22 / 22.11 (APr 8.94 / 10.62 / 14.61 / 16.67) | `docs/research/scout/eval_audit_feasibility.json` |
| cap 300 vs 1000 (full minival, Fixed) | 22.11 vs 24.06 = +1.95 AP; NOTE the two numbers come from two different runs (cascade run vs multi-label run); `docs/phases/p1-full-minival-int8.md` H6 gives 22.21 vs 24.05 (about 1.8), so run-to-run difference is about 0.1 and the contrast is not a single-run paired difference, no CI | feasibility json; `results/kaggle/lvis_eval_v2.json` |
| cap 1000 minus 300 (1000-image test split, same detections, paired) | +3.45 AP [3.08, 4.32]; APr +3.39 [-1.67, 12.42] | `results/levers/decode_h1.json` |
| AP type at 1000 dets: Fixed vs standard (full) | 24.06 vs 22.17 = +1.89 AP; APr 17.55 vs 16.09 (+1.46); no CI | `results/kaggle/lvis_eval_v2.json` |
| 1000 random images vs full (cap 300) | AP 28.70 (SD 0.97) vs 22.11 = +6.6; this is a small-image-set artefact of our evaluation, not a protocol difference between papers | feasibility json |
| image bootstrap of full-set AP | CI [23.22, 25.30] excludes the point 22.11 (resampling shrinks the effective set; absolute bootstrap CIs are biased) | `eval_audit_boot.json` |
| APr concentration | 70 rare classes, 255 boxes; class-bootstrap 95% CI for APr [10.4, 23.0] | `eval_audit_boot.json` |
| class-agnostic NMS vs per-class (1000-image split, cap 1000) | AP 14.6 vs 32.4 | `docs/phases/p8-decode-levers.md` (H2) |
| minival vs val | not measured by us; published single-model gaps: DINO-X Pro AP 59.8 vs 52.4 (7.4); OWLv2 OWL-ST G/14 37.8 vs 33.7 (4.1) | coded_papers.json (headline) |
Standard AP at cap 300 was not measured.

### R5. How much of a published gap could protocol explain (estimate, one pair)
- YOLO-World v2-S FP32: YOLOE prints Fixed AP 24.4; OVLW-DETR prints standard AP with 300 queries 22.7 (`docs/research/fair-comparison-2026-10-30.md`, K1-K3): published gap 1.7 AP. The two numbers differ in AP type, so the cap alone cannot bridge them. If both used the same cap, our measured Fixed-minus-standard effect would predict at least about +1.9 (measured at cap 1000, one run, no CI), against a published gap of 1.7; so the AP type difference alone is of the right size, but this is a consistency check, not an explanation: whether the OVLW-DETR row used cap 300 is unknown, and OVLW-DETR's 22.7 (standard, 300) lies above our own standard AP at 1000 detections (22.17), so the two evaluations are not the same model run. Effects are not assumed additive.
- Within-paper pairs, same model: OV-DEIM-L 33.7 standard (300) vs 35.9 Fixed (1000) = +2.2; VL-DINO-L 38.1 vs 40.2 = +2.1; VL-DINO-T 36.3 vs 38.7 = +2.4 (headline field). Same order as our +1.89 (different detectors; observation, not calibration; each pair mixes AP type and cap and the 300 is an inference for OV-DEIM).
- Splits: 4.1 to 7.4 AP between minival and val for two published models; larger than any single protocol effect we measured except our subset effect. We have no coded paper that mixes minival and val in one column; the one silent mix found is T-Rex2's 804-category subset column.
- No fraction of inter-paper gaps explained is estimated: only one same-model pair with stated protocols on both sides exists in the sample.

### R6. Prior-art note (bounded)
Dave et al. 2102.01066 (Fixed AP, cap dependence) and Minderer 2306.09683 (admits mixing AP versions) document the phenomenon; DINO-X shows the split effect for one model; OVDEval 2308.13177 audits a different problem. DetRefiner 2605.10190 (opened by the verifier) reproduces ten detectors under one protocol and is a refinement method, not a protocol audit; it mentions no detection cap in the text the verifier read. The verifier's OpenAlex (4 queries) and WebSearch found no coded audit of LVIS zero-shot protocol reporting, as did ours (2 queries). This is "not found" in a bounded search, no forward-citation hop on Dave et al. was done.

### R7. Limits
Both passes come from one coding process; kappa on 10 papers is unstable and one ineligible row depresses it; candidate list is a convenience sample and one eligible paper was missed by the first pass; "not_stated" means not stated in the paper's own text as extracted (code repos and supplementary material not consulted by design); headline row only; eligibility judgments for DINO-X, YOLOE-26, QATMA (quantised YOLO-World re-report, not independent) are debatable but do not change K1; our sensitivities are one detector with one run per setting.
