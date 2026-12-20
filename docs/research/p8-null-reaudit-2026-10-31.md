# Independent re-audit: P8-null after ledger extension to 21 rows (8cd170b, dffa505), 2026-10-31

Scope: rows G3, H1, I1, J1 and the counts they feed. Items already clean in docs/research/p8-papers-audit-2026-10-31.md are not repeated. Paper not edited. Scratch scripts were run from the session scratchpad. `papers/P8-null/trace_check.py` run: 535 of 535 traced values match, 0 mismatch, 46 DOC-ONLY/derived items; working tree for papers/P8-null unchanged afterwards. The trace only proves paper = trace = JSON; my own checks below read the JSON directly.

## Failures (no number mismatches found; all findings are framing, provenance or counts)

| # | Sev | Finding | Evidence |
|---|---|---|---|
| R1 | Medium | I1 is counted among the "ten studies with a protocol dated before the run", and the 16-model set is called "pre-registered". The latency medians were recorded 2026-10-24..28, before the protocol commit (23da612, 2026-10-29 23:10:09). The planned fresh sweep failed (phone dropped after 3 models). The fit that the paper reports used already-recorded medians, assembled under Amendment 1 (same day, after the interruption, "exploratory and weaker than the pre-registered protocol"). Only the decision rule predates the data; the data and the 16-model set do not. This is the same category as E1 (data known before protocol) but is counted with the clean ten. The trace admits the session-1 file is stamped the same minute as the protocol. The ledger cell says "fit run retrospectively", the abstract, setup and Lesson 3 counts do not. | docs/phases/p7-latency-predictor.md Amendment 1 and Results; git log 23da612 / e1b759d; p7_retro_latency.json |
| R2 | Medium | "Pre-registered kill rules stopped seven lines early" (abstract, Lesson) counts G3, whose protocol shares a commit with its results (a41b5ab, 2026-10-31 14:05:34; nothing in git shows order). It also counts J1, where the audit was fully coded before K1 was evaluated, and G3 where the "stop" is a report-null rule, not the <30 mutants stop (not triggered; 96 non-equivalent). Verifiably pre-registered stops are at most six (C1, D1, G1, G2, H1, J1). Further, H1's own phase doc says that failing V3 makes the group question "inconclusive (not evidence against the idea)", while the paper's ledger status is "Null (KR2 fired)" and it is tallied as a stopped line. | docs/phases/p9-playwright-mutation.md section 4; p2-reduced-gpu.md section 4 (V3); number-trace X.killstops |
| R3 | Medium | H1 test result "dAP_r exactly 0, CI [0, 0] for all three" is a degenerate measurement not flagged as such. In `reduced_run2_test.json` APr is bit-identical 17.721 for A3, A4, A6, A7 in every seed (9 of 9 arm-seeds), while frozen A0 is 24.104, A5 varies (18.125 / 23.75), and AP and APc/APf vary normally. Rare AP on 1000 images (16 classes, 29 boxes by the paper's own Lesson 3) appears insensitive to the arms, so the test dAP_r null carries almost no information and is partly a property of the metric, not evidence about group weighting. The paper presents the zero as a result next to a +0.34 AP contrast. | results/p2/reduced_run2_test.json arms.*.APr, contrasts.*.APr |
| R4 | Low-Med | Intro states "Each lever was run under a protocol file written before the run" (main.tex line 22). The paper's own ledger contradicts this for B5, F2, F3 (not pre-registered), E1, F4, G3. | main.tex lines 22 vs 26, 42, 45 |
| R5 | Low-Med | TIDE (2008.08115) is still uncited, and the stated reason is wrong. trace_check.py X.tide: "the abstract does not mention LVIS ignored labels, so it is NOT cited". Full text (pdftotext of arXiv PDF, lines 686-696) says LVIS is "biased toward false negatives even though ... most of the false positives are being ignored in AP calculations due to how LVIS is evaluated, meaning that on LVIS, you aren't penalized nearly as much for false positives." That is a qualitative precursor of the 71.1% unscored-share finding and of Lesson 4; the paper's related work says nothing on it. Decision was made from the abstract only. Carries over from N5 of the prior audit. | arXiv 2008.08115 PDF |
| R6 | Low | G3 flake wording: rule "all flake rates below 2%" is met only by the point rate (0 of 84, 0 of 88). Wilson upper bounds are 4.4% and 4.2%, so the data cannot show flake below 2%. Per-app contrasts have opposite signs and are not in the ledger: todo spec 0.865 vs explore 0.910 (-0.045), checkout spec 0.977 vs explore 0.915 (+0.062); the pooled +0.0086 hides this. | analysis.json flake, per_app |
| R7 | Low | J1: "eight of the candidate papers had been read in earlier sessions". coded_papers.json has previously_read true for 6 of the 35 (OWLv2, YOLO-World, OVLW-DETR, DINO-X, YOLOE, OV-DEIM); the phase doc lists 8 ids but two (1908.03195 LVIS, 2102.01066 Dave) are not coded candidates. Also, the K1 count originally recorded under the pre-registered cap definition was 6 (commit d195c77 message), now reported only as strict 4 / lenient 7; the paper does not state that Amendment 3 changed the coding rule after verification moved the counts, though Limitations says the cap definition was split post hoc. | coded_papers.json; p10-lvis-audit.md line 9; git log d195c77 |
| R8 | Low | I1 ledger cell: "Spearman -0.04 to 0.51" and "MAPE 628 to 731% for the three linear models" are correct, but the post hoc 11-detector row (MAPE 11.1%, Spearman 0.891) is within the pre-registered "marginal" band only by 0.9 points on MAPE and is a set chosen after the data (4 near-duplicate groups). Paper says "not a pass", which is fair. DOC-ONLY flags themselves are honest (J.k2 said "tuple grouping not recomputed"; I recomputed it, see below). |  |

## Pre-registration timing (git, author-time)

| Row | Protocol commit | Result commit | Gap | Verdict |
|---|---|---|---|---|
| G3 | a41b5ab 14:05:34 (same) | a41b5ab | 0 | Same commit; paper discloses it. Counted as a kill stop (R2). |
| H1 | 3518b28 13:42:04 | run 1 + Amendment 1 eb3347b 15:21:50; tune verdict b6735cb 16:05:14; test d74b91c 16:07:22 | 1 h 40 m to 2 h 25 m | Protocol precedes run 1. Amendment 1 and run-2 kernel are in the same commit as run-1 results (eb3347b); run 2 results follow. "Verdict two minutes before test" is correct (2 m 8 s). |
| I1 | 23da612 23:10:09 | e1b759d 23:23:55 | 13 m | Protocol precedes, but data pre-exist (R1). |
| J1 | 09e77af 16:21:44 | d195c77 16:37:58; corrections d52a338 17:06:32 | 16 m | Precedes; post hoc Amendments 2 and 3 are labelled. |

## Kill-rule wording against phase docs
- G3: matches p9-playwright-mutation.md section 4 (fewer than 30 non-equivalent stop; CI includes 0 and flake <2% null).
- H1: KR2 and V3 wording matches p2-reduced-gpu.md section 4 (0.3 AP bar, CI includes 0, every group arm). Status wording differs on V3 (R2).
- I1: matches p7 decision rule (MAPE <= max(10%, 2N), Spearman >= 0.9; marginal 10-20% / 0.8-0.9; bad above 20% or below 0.8).
- J1: K1 (fewer than 15 with all three readable) and K2 (most frequent fully stated tuple over 80% of all coded) match p10-lvis-audit.md section 6; ledger shortens K1 to "eligible papers state all three".

## Counts recomputed from the ledger
- Ledger rows in main.tex table: 21 (A1-3, B1-5, C1, D1, E1, F1-4, G1-3, H1, I1, J1). Verified.
- Studies: A, B, C, D, E, F1, F4, G1, G2, G3, H1, I1, J1 = 13. Verified (F2, F3, B5 are non-pre-registered rows outside the 13).
- Protocol-before-run studies: A, B, C, D, F1, G1, G2, H1, I1, J1 = 10 as claimed, but I1 is contested (R1), so 9 by a strict standard (data predate protocol for I1).
- Rows belonging to the ten: 3 + 4 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 = 15. Verified.
- Kill stops: C1, D1, G1, G2, G3, H1, J1 = 7 as listed, but see R2 (G3 not verifiably pre-registered; H1 V3 inconclusive).
- 13 = 10 + E1 + F4 + G3 matches the abstract's decomposition.

## J1 recomputed from results/lvis_audit/coded_papers.json (own script)
- 35 coded, 27 eligible, 8 excluded. Verified.
- K1 strict (AP variant and split stated, per-image cap `det_cap` stated): 4 (YOLO-World, Mamba-YOLO-World, OV-DEIM, VL-DINO). Verified.
- K1 lenient (adds papers with a per-chunk, per-class or ambiguous cap in det_cap_other_unit): 7 (+ OWLv2, DetCLIPv3, OVLW-DETR). Verified.
- K2: tuple (fixed, minival, 1000) = YOLO-World, Mamba-YOLO-World = 2 of 35 = 5.7%. Verified (the trace's DOC-ONLY flag is honest; my recomputation agrees).
- Exploratory shares of 27: split stated 27 (100%); AP variant stated 17 (63%); strict cap 4 (14.8% -> 15%); any cap 7 (25.9% -> 26%); prompts 7 (26%); box vs mask 4 (15%); NMS 1 (3.7% -> 4%). All verified.

## Other numbers re-derived by me from JSON
- G3 (analysis.json): 100 / 97 / 96, todo 37 + checkout 59, kill spec 0.9211 / explore 0.9126 / smoke 0.1134, delta +0.00855 [-0.0382, 0.0508], spec CI [0.858, 0.973], explore [0.851, 0.966], flake 0 of 84 (Wilson 0.0437) and 0 of 88 (0.0418), per-app means, and the app-weighted spec mean (0.8649 + 0.9774)/2 = 0.921. All verified.
- H1: run 2 tune a3-a0 -3.31 [-4.289, -2.451], run 1 -10.552 [-11.921, -9.34]; KR2 detail dAPr -0.175 [-1.0, 0], -0.382 [-3.0, 0.306], -0.881 [-3.411, 1.523], dAP 0.009 / 0.116 / 0.077; V3 false, KR2 true; test a3-a0 -3.13 [-4.122, -2.471]; a7-a3 +0.342 [0.201, 0.543]; test A7 29.73 vs A0 32.52. Verified.
- I1 (p7_retro_fit.json): M1/M2/M3/M4 MAPE 730.7 / 628.4 / 641.5 / 66.0, Spearman 0.447 / 0.088 / -0.038 / 0.509 (n = 16); A16W8 25380.3 ms measured vs 826.8 predicted (M1, -96.7%); post hoc 11-detector M3 11.1% / 0.891; noise 2.3 / 12.0 / 0.5. Verified.

## Counts of this audit
Checked about 85 values and claims (G3 about 20, H1 about 25, I1 about 15, J1 about 15, timing 8, counts 6). Verified: all numbers. Failed: 0 numeric; 8 findings (3 Medium, 2 Low-Med, 3 Low; none High). Unchecked: the 12 agent suites and mutants themselves (suite files not re-run), whether the H1 Kaggle runs used the stated kernels (logs not committed), the per-paper LVIS codings against the PDFs (I re-derived counts from the coded fields, not from the source papers), whether the LLM coders were right, forward-citation search for the audit-novelty claim and for P7-style latency-predictor prior art, bibliographic entries for any new refs (refs_p8.bib has no new keys for G3/H1/I1/J1, which is itself a gap: none of these four rows cites related work).

## Passed list
Numbers: all G3, H1, I1, J1 values listed above; J1 counts and shares; ledger row count 21; study count 13; ten-study row count 15; 13 = 10 + 3 decomposition; H1 two-minute gap; kill-rule texts for G3, H1, I1, J1; DOC-ONLY flags on J.k2 and G3.prereg are accurate. trace_check.py 535/535.
