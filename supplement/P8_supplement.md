# Supplement to Small Test Sets Can Inflate Gains in Open-Vocabulary Detection

**Keywords:** open-vocabulary object detection; LVIS; study protocols; language-model prompts; box verification; replication

Section, table and figure numbers without an S refer to the paper. The reference list at the end belongs to this supplement.

## A. Protocol status of each row

**Table S1.** Protocol status of the 21 rows of the series. P, D and V rows are the twelve tests of this paper, and C rows are the companion rows of Supplement C. File label: the name used in the protocol and result files. Dates are the git author dates (UTC+5) of the first commit of the protocol and of the first result file. A date alone does not show the order within a day. Amend.: amendments recorded in the protocol. A dash marks something that does not exist or that we could not establish.

| Row | File label | Protocol file | Protocol | First run | Amend. | Class |
|---|---|---|---|---|---|---|
| P1 | A1 | p8-prompt-levers.md | 2026-10-29 | 2026-10-30 | 0 | Protocol-first |
| P2 | A2 | p8-prompt-levers.md | 2026-10-29 | 2026-10-30 | 0 | Protocol-first, descriptive |
| P3 | A3 | p8-prompt-levers.md | 2026-10-29 | 2026-10-30 | 0 | Protocol-first |
| D1 | B1 | p8-decode-levers.md | 2026-10-29 | 2026-10-30 | 1 | Protocol-first |
| D2 | B2 | p8-decode-levers.md | 2026-10-29 | 2026-10-30 | 1 | Protocol-first |
| D3 | B3 | p8-decode-levers.md | 2026-10-29 | 2026-10-30 | 1 | Protocol-first, descriptive |
| D4 | B4 | p8-decode-levers.md | 2026-10-29 | 2026-10-30 | 1 | Protocol-first |
| D5 | B5 | — | — | — | — | Exploratory |
| D6 | C1 | p8-background-gate.md | 2026-10-30 | 2026-10-30 | 0 | Protocol-first |
| V1 | F1 | p5-budget.md | 2026-10-28 | 2026-10-28 | — | Protocol-first |
| V2 | F2 | — | — | 2026-10-28 | — | Exploratory |
| V3 | F3 | — | — | 2026-10-27 | — | Exploratory |
| C1 | F4 | llmcv-feature-pilot.md | 2026-10-28 | 2026-10-28 | — | Partly retrospective |
| C2 | L1 | llmcv-frozen-head.md | 2026-10-31 | 2026-10-31 | — | Protocol-first |
| C3 | H1 | p2-reduced-gpu.md | 2026-10-31 | 2026-10-31 | 1 | Protocol-first, gate failed |
| C4 | H2 | p2-absorb-gpu.md | 2026-10-31 | 2026-10-31 | — | Protocol-first |
| C5 | E1 | p8-tail-damage.md | 2026-10-30 | 2026-10-30 | — | Partly retrospective |
| C6 | O14 | p18-tail-int8-audit.md | 2026-10-31 | 2026-11-03 | — | Protocol-first, gate failed |
| C7 | D1 | p8-unscored-audit.md | 2026-10-31 | 2026-10-31 | 2 | Protocol-first, gate failed |
| C8 | I1 | p7-latency-predictor.md | 2026-10-29 | 2026-10-29 | 1 | Partly retrospective |
| C9 | J1 | p10-lvis-audit.md | 2026-10-31 | 2026-10-31 | 3 | Protocol-first |

Three rows are partly retrospective. The protocol of C5 cites a ratio already visible in the committed files and was written 55 seconds before the results commit. For C1 the protocol and the results are one commit. For C8 the decision rule predates the analysis, but the latency medians it used had been recorded earlier.

The repeats on the larger set have their own protocols. The plan of Section 5 is described there. The prompt repeats of Section 5.3 follow p8a-remaining-rows-prereg.md, and the second round of Section 6.3 follows p8a-prompt-size-prereg.md, both of 26 December 2026 and committed before their runs. The four added detectors (Section 5.5) follow p8a-more-detectors-prereg.md, and the tuning test (Section 6.4) follows p8a-automatic-tuning-prereg.md, both of 31 December 2026 and committed before their runs. The check by a second model (Section 5.4) follows p8a-verifier-prereg.md, and the prompts written by a language model (Table 8) follow p8a-llm-prompts-prereg.md, of the same day. That protocol discards a run if the plain-name AP is more than 0.05 from the stored value. A first run on one L4 GPU missed this for OWLv2 by 0.003 (28.583 against 28.636) and passed for YOLO-World. We kept the limit and repeated the whole test on two T4 GPUs, the hardware of the stored values. There both controls matched exactly, and Table 8 reports that run. No AP difference between the two runs' contrasts exceeds 0.07, and all verdicts agree.

**Instructions to the language model (Section 5.3).** Qwen2.5-7B-Instruct answered one request per class and kind of text, with greedy decoding. The braces stand for the class name.

- Synonyms: "List 5 other common English names for the object "{}". Each must mean the same object and have at most 3 words. Answer with a JSON array of strings only."
- Descriptions: "List 5 visual features that help to recognise the object "{}" in a photo. Each feature must have at most 6 words and must not name the object. Answer with a JSON array of strings only."

Fixed rules removed empty answers, repeats, synonyms of more than 5 words, features of more than 8 words, and synonyms that are the name of another LVIS class (481 of them). Of the 1,203 classes, 1,198 kept at least one synonym and all kept at least one feature. Each feature enters the prompt as "name, feature". OWLv2 reads 16 tokens, start and end marks included. No synonym is longer, and 19 of the 6,011 descriptions, 23 of the swapped ones and 35 of the random ones are.

**The controls against the plain name (secondary, no verdict).** dAP at budget 1,000 with the interval adjusted for eight tests. Swapped: $-1.23$ [$-1.77$, $-0.68$] on YOLO-World and $-5.34$ [$-5.99$, $-4.69$] on OWLv2. Random words: $-0.54$ [$-1.05$, $-0.02$] and $-4.21$ [$-4.81$, $-3.62$].

**Weights of the second model (Section 5.4).** The weight was chosen from 0, 0.25, 0.5, 1, 1.5, 2, 3 and 4 by the highest AP on the 2,000 images of tune2. The mean and SD used to standardise the second score come from the checked tune2 boxes.

| Detector | Second model | $K=10$ | $K=100$ | $K=1{,}000$ |
|---|---|---|---|---|
| YOLO-World | CLIP | 0.25 | 0.5 | 0.5 |
| YOLO-World | SigLIP | 0.25 | 1.0 | 1.5 |
| OWLv2 | CLIP | 0.25 | 0.25 | 0.25 |
| OWLv2 | SigLIP | 0.25 | 0.25 | 0.25 |

**Spreading the checks over the classes (Section 5.4).** The plan (p8a-class-balanced-checks-prereg.md) was written on 30 December 2026, after all other results of the paper. The cut-off of a class is the score of its $m$-th highest box on the 2,000 images of tune2, with $m = 2{,}000K/1{,}203$. All boxes count towards the cost, whether LVIS scores them or not. At $K=10$ the gain over the ten most confident boxes is $+0.37$ [$+0.11$, $+0.63$] AP on YOLO-World and $+0.19$ [$-0.07$, $+0.46$] on OWLv2. The rule needed an interval above zero and half of the gain of 100 checks on both detectors.

**Table S5.** Spread checks against the most confident boxes, confirm set, budget 1,000. Checks: real mean number per image. Intervals adjusted as in Table 9.

| Detector | Second model and choice | $K$ | Checks | Weight | dAP | dAP$_r$ |
|---|---|---|---|---|---|---|
| YOLO-World | SigLIP, most confident | 10 | 10.0 | 0.25 | $+0.25$ [$+0.09$, $+0.40$] | $+0.11$ [$-0.96$, $+1.19$] |
| YOLO-World | SigLIP, most confident | 100 | 100.0 | 1 | $+2.18$ [$+1.75$, $+2.61$] | $+3.87$ [$+1.23$, $+6.50$] |
| YOLO-World | SigLIP, spread | 5 | 4.9 | 1 | $+0.35$ [$+0.10$, $+0.61$] | $+0.64$ [$-0.52$, $+1.81$] |
| YOLO-World | SigLIP, spread | 10 | 10.5 | 0.5 | $+0.61$ [$+0.35$, $+0.87$] | $+1.06$ [$-0.30$, $+2.42$] |
| YOLO-World | SigLIP, spread | 20 | 20.4 | 0.5 | $+0.99$ [$+0.70$, $+1.27$] | $+1.18$ [$-0.45$, $+2.80$] |
| YOLO-World | SigLIP, spread | 50 | 51.4 | 0.5 | $+2.04$ [$+1.62$, $+2.46$] | $+3.17$ [$+0.82$, $+5.52$] |
| YOLO-World | CLIP, most confident | 10 | 10.0 | 0.25 | $+0.17$ [$+0.02$, $+0.32$] | $0.00$ [$-0.95$, $+0.94$] |
| YOLO-World | CLIP, most confident | 100 | 100.0 | 0.5 | $+1.12$ [$+0.80$, $+1.44$] | $+1.39$ [$-0.35$, $+3.12$] |
| YOLO-World | CLIP, spread | 10 | 10.5 | 0.5 | $+0.43$ [$+0.22$, $+0.65$] | $+0.70$ [$-0.29$, $+1.69$] |
| OWLv2 | SigLIP, most confident | 10 | 10.0 | 0.25 | $+0.28$ [$+0.04$, $+0.52$] | $+0.71$ [$-0.35$, $+1.77$] |
| OWLv2 | SigLIP, most confident | 100 | 100.0 | 0.25 | $+1.01$ [$+0.67$, $+1.34$] | $+2.12$ [$+0.17$, $+4.07$] |
| OWLv2 | SigLIP, spread | 5 | 5.0 | 0.25 | $+0.30$ [$+0.07$, $+0.54$] | $+0.59$ [$-0.42$, $+1.59$] |
| OWLv2 | SigLIP, spread | 10 | 10.5 | 0.25 | $+0.47$ [$+0.19$, $+0.75$] | $+0.65$ [$-0.75$, $+2.06$] |
| OWLv2 | SigLIP, spread | 20 | 20.2 | 0.25 | $+0.79$ [$+0.46$, $+1.12$] | $+1.91$ [$+0.18$, $+3.64$] |
| OWLv2 | SigLIP, spread | 50 | 50.8 | 0.25 | $+1.19$ [$+0.84$, $+1.54$] | $+2.58$ [$+0.56$, $+4.61$] |
| OWLv2 | CLIP, most confident | 10 | 10.0 | 0.25 | $+0.03$ [$-0.16$, $+0.23$] | $+0.47$ [$-0.18$, $+1.12$] |
| OWLv2 | CLIP, most confident | 100 | 100.0 | 0.25 | $+0.42$ [$+0.11$, $+0.73$] | $+1.53$ [$+0.15$, $+2.90$] |
| OWLv2 | CLIP, spread | 10 | 10.5 | 0 | $0.00$ [$0.00$, $0.00$] | $0.00$ [$0.00$, $0.00$] |

**Image processing of OWLv2 (Section 5).** On the first 200 confirm images we also ran the library's own image processor in FP32. It scores 43.55 AP against 42.89 for our pipeline, and 82% of its boxes with a score of at least 0.1 have a partner of the same class at IoU 0.9 in ours. This gap of 0.66 AP is above the 0.5 we had set as the level to report.

**Time of the two winning changes (Section 5.4).** One NVIDIA L4, one image at a time, 100 confirm images after 10 for warm-up, images already in memory, median in ms with the 95th percentile in brackets. The check of 1,000 boxes ran on every third image (33 images). YOLO-World runs in FP32, OWLv2 in FP16 and the second models in FP32, with crops prepared one by one on the GPU and scored in batches of up to 256. The plan (p8a-timing-plan.md) was written before the run. It was first meant for a Tesla T4 with 200 images and three passes, and was moved and reduced before any run.

| Stage | YOLO-World | OWLv2 |
|---|---|---|
| Detector: preprocessing and forward pass | 13.2 (66.7) | 34.3 (35.5) |
| Candidates, NMS, transfer; 300 kept | 19.1 (25.5) | 27.7 (33.5) |
| Candidates, NMS, transfer; 1,000 kept | 19.1 (25.9) | 27.2 (33.4) |
| CLIP check of 10 boxes | 21.0 (22.9) | 21.0 (23.0) |
| CLIP check of 100 boxes | 141.1 (145.5) | 139.4 (140.8) |
| CLIP check of 1,000 boxes | 1,517.0 (1,546.7) | 1,517.6 (1,547.5) |
| SigLIP check of 10 boxes | 53.2 (55.3) | 53.9 (55.3) |
| SigLIP check of 100 boxes | 548.3 (566.2) | 548.2 (566.4) |
| SigLIP check of 1,000 boxes | 5,647.9 (5,801.1) | 5,649.7 (5,810.4) |

## B. Why the budget and the IoU matter

Only the two changes that beat their baseline can be studied from the detections themselves, so we looked at what the extra detections and the lower IoU change. The numbers come from the confirm set. The analysis is exploratory, and the explanations are untested.

**Budget: the candidate list is not exhausted at 300.** Figure S1 shows the share of ground-truth boxes that a correctly labelled detection finds within the first $k$ detections of an image. For YOLO-World the rare-class share is 0.076 at $k=100$, 0.136 at 300 and 0.238 at 1,000, and the curves for common and frequent classes are still rising at 1,000. Per class, 73.3% of the 975 classes with ground truth gain AP from the larger budget, 6.2% lose and 20.5% are unchanged. The top tenth of classes carry 46.7% of the positive gain. A class's gain tracks its number of images (Spearman 0.41) more than its boxes per image (0.23). The extra correct boxes are mostly frequent-class boxes (13,746 of 14,754 for YOLO-World, 86 rare), which agrees with the small and unstable rare-class gains. For OWLv2, 72.1% of classes gain (Spearman correlation of gain with boxes per image 0.34).

![Share of ground-truth boxes found by a correct-class detection within the first k detections of an image, by LVIS frequency group; left panel YOLO-World, right panel OWLv2.](https://raw.githubusercontent.com/faraasat/edgeovd-p1-p8a-code/v1.0.3/supplement/figures/recall_by_rank.png)

**Figure S1.** Share of ground-truth boxes found by a correct-class detection (IoU 0.5, LVIS eligibility rules) within the first $k$ detections of an image, by LVIS frequency group, confirm set; left panel YOLO-World, right panel OWLv2. Line styles distinguish the three groups, as in the legend.

**NMS IoU: a few duplicates.** Figure S2 follows each kept detection at budget 300. Lowering the IoU from 0.7 to 0.5 removes most duplicates, meaning false positives that overlap an already matched ground-truth box at IoU 0.5 or more. The count falls from 15,348 to 1,945 for YOLO-World. The correct detections kept rise slightly, from 55,719 to 56,061, probably because a suppressed duplicate frees a slot for another hypothesis. An IoU of 0.8 adds duplicates and loses AP. OWLv2 shows the same pattern (13,351 duplicates at IoU 0.7 against 2,604 at 0.5) and yet its tuned IoU gives no AP gain.

![Fate of the kept detections per image at budget 300 by per-class NMS IoU, confirm set.](https://raw.githubusercontent.com/faraasat/edgeovd-p1-p8a-code/v1.0.3/supplement/figures/fate_by_iou.png)

**Figure S2.** Fate of the kept detections per image at budget 300 by per-class NMS IoU, confirm set. True positive: matched to a ground-truth box of the right class. Duplicate: a labelled false positive that overlaps a matched box at IoU 0.5 or more. Other scored false positives are scored pairs that match nothing. Detections in pairs that LVIS does not score (the large majority) are not shown.

## C. Companion rows of the series

Nine rows of the same series do not test a training-free change to the detector. C1 and C2 train small heads on frozen features, C3 and C4 distil into a student detector, C5 and C6 concern 8-bit integer (INT8) quantisation, C7 audits unscored detections with a verifier, C8 predicts phone latency and C9 audits reporting in the literature. We list them so that the series is complete (Tables S2 and S3).

**Table S2.** Companion rows with a result. KD: knowledge distillation. LOO MAPE: leave-one-out mean absolute percentage error. R: ratio of the rare-class loss to the overall loss.

| Row | Question | Rule | Result [95% CI] | Verdict |
|---|---|---|---|---|
| C1 | Can heads on the detector's own features rank rare detections? | AUROC difference to the detector above 0 | Logistic head $-0.025$ [$-0.108$, $+0.057$] against the detector; $-0.207$ [$-0.319$, $-0.111$] against the SigLIP crop | Failed |
| C2 | Does a head on frozen SigLIP crop features beat zero-shot SigLIP? | AUROC gain $\ge+0.02$ and CI above 0 | $+0.004$ [$-0.010$, $+0.021$] (0.966 against 0.962) | Weak null |
| C4 | Does group-aware distillation help rare classes? | Best group arm dAP$_r$ above 0 on tuning | Plain KD over the frozen student $+0.87$ [$+0.16$, $+1.90$] AP; best group arm dAP$_r$ $-1.66$ [$-5.53$, $+2.36$] | Null on tuning |
| C5 | Does INT8 hurt rare classes more? | Null if $R<1.5$ and CI includes 1 | Mean-of-extremes ranges $R=3.29$ [$-0.78$, $5.41$]; min/max $R=1.68$ [$0.49$, $2.69$] | Suggestive, not established |
| C8 | Can graph quantities predict phone latency? | LOO MAPE $\le\max(10\%,2N)$ and Spearman $\ge0.9$ | 16 models: MAPE 628 to 731% (linear), 66.0% (log-log); Spearman $-0.04$ to $0.51$ | Not good enough |
| C9 | Do LVIS papers state AP variant, cap and split? | Stop if fewer than 15 eligible papers state all three | 27 eligible of 35; 4 state all three (7 under a lenient cap) | Stopped |

In C1 a transformer head tried afterwards reaches $+0.055$ [$-0.002$, $+0.124$] AUROC over the detector, and distilled heads reach at most 0.723 against 0.962 for the teacher. A block of geometry and score features alone reached 0.798. The training set held 959 rare detections. In C4 the test result is exploratory by protocol. There the best group arm shows dAP$_r$ $+4.05$ [$+1.02$, $+6.83$] over plain distillation, but plain distillation itself is at $-4.61$ [$-18.51$, $+3.53$] against the frozen student, the opposite sign to tuning, and we make no claim in either direction. In C8 a set of 11 full detectors chosen afterwards gives MAPE 11.1% and Spearman 0.891. In C9 the papers were coded once, without an independent second coder. Of the 27 papers, all state the split, 63% the AP variant, 15% the cap in a strict sense and 4% the NMS settings.

**Table S3.** Companion rows that support no claim, because a gate failed before their question was read.

| Row | Question | Gate and outcome | What survives |
|---|---|---|---|
| C3 | Does group-aware distillation into a frozen-box student transfer more rare-class AP than plain distillation? | Plain distillation must beat the frozen student by $\ge+0.3$ AP on tuning. It was $-3.31$ [$-4.29$, $-2.45$] after a second attempt ($-10.55$ [$-11.92$, $-9.34$] in the first). | No claim about group weighting. The second attempt was designed after the first tuning result. |
| C6 | Is INT8 damage per category concentrated in rare categories beyond instance count, box size and FP32 AP? | New kernels must reproduce the committed AP values at two decimals. One cell gave 22.94 AP against 22.95. | No category claim. A platform difference is the likely cause and was not tested. |
| C7 | How many confident detections that LVIS does not score are correct? | AUROC of the verifier on true positives against labelled false positives must be $\ge0.85$; it was 0.707 [0.652, 0.760]. Disagreement between verifiers on 60 crops must be $\le30\%$; it was 21 of 60. | Nothing about the share correct. The count of unscored detections is a separate measurement (Table 11). |

Against the 22 verified-negative false positives alone, the verifier of C7 scores AUROC 0.930 [0.882, 0.970]. The rule used all labelled false positives, so the gate stands. Some of those labelled false positives may be correct objects that LVIS never labelled. In C3 and C6 the threshold was fixed without trying the gate on a small slice first, which would have shown the problem earlier.

## D. Class and image parts of the set-size effect

A smaller set differs in two ways: fewer classes have ground truth in it, and each class is scored on fewer images. Table S4 separates the two. The class part is the full-set gain averaged over the classes present in the subset, minus the full-set gain over all classes. The image part is what remains, the change in gain for those same classes.

**Table S4.** The extra budget gain of a smaller set over the 13,000 images, split into two parts (AP, mean over the 40 subsets of Table 13). Class: different classes have ground truth. Image: the same classes are scored on fewer images. Parts may not add up exactly because of rounding.

| Images | YOLO-World, extra | Class | Image | Image, % | OWLv2, extra | Class | Image | Image, % |
|---|---|---|---|---|---|---|---|---|
| 500 | 1.45 | 0.24 | 1.21 | 84 | 1.70 | 0.29 | 1.41 | 83 |
| 1,000 | 1.33 | 0.19 | 1.14 | 86 | 1.29 | 0.23 | 1.06 | 82 |
| 2,000 | 1.06 | 0.17 | 0.89 | 84 | 0.91 | 0.18 | 0.73 | 80 |
| 4,000 | 0.64 | 0.10 | 0.54 | 84 | 0.52 | 0.10 | 0.42 | 81 |
| 8,000 | 0.21 | 0.04 | 0.18 | 82 | 0.17 | 0.02 | 0.15 | 86 |

The change is largest for classes with few labelled images. At 1,000 images the rare classes present gain 4.87 AP for YOLO-World, against 1.25 for the same classes on all 13,000. Common classes gain 4.25 against 1.73, and frequent classes 2.30 against 1.80. OWLv2 shows the same order (4.37 against 1.29, 3.86 against 1.75, and 2.79 against 2.21). One likely reason is that AP counts a class only when the set has a box for it. A seldom-seen class then enters a small set with more positive images, relative to its negative ones, than it has in the full set. How much of the effect this explains is an open question.

The 2,000 images of tune2 are not among the 13,000. They give $+2.85$ AP for YOLO-World and $+2.88$ for OWLv2, inside the range of the subsets of that size. Averaging only over classes with at least 10 images in the subset brought the bias down to the limits we had set, but it keeps 155 of 534 classes and no rare or common ones, so we do not recommend it for LVIS.

**A correction for set size (Section 6.2).** The plan (p8a-gain-correction-prereg.md) was written on 30 December 2026. Take a correct box in a sample of $n$ images, with $t$ correct and $f$ wrong boxes of its class ranked above it. In a set of $N$ images we expect $t(N-1)/(n-1)$ and $f(N-1)/(n-1)$. The precision at the box is computed from these numbers and averaged over all labelled boxes of the class. Of four variants this one had the lowest error on 40 subsets of 500 from the 4,000 images outside the confirm set (3.5% against 26.3% without correction), and it was fixed before the confirm set was read. For comparison, Halves measures the gain on the sample and on ten random halves of it and continues the line in $\log n$.

**Table S6.** Correcting the gain of 1,000 images to 13,000: mean over 40 subsets, with the root mean square error of a single subset in brackets. Prompt rows at budget 300.

| Change | Full set | Uncorrected | Corrected | Halves |
|---|---|---|---|---|
| Budget 100 to 300, YOLO-World | $+2.40$ | $+4.15$ (1.82) | $+3.44$ (1.14) | $+3.24$ (1.42) |
| Budget 100 to 300, OWLv2 | $+2.84$ | $+4.46$ (1.66) | $+3.72$ (0.94) | $+3.29$ (0.95) |
| Class-agnostic NMS, YOLO-World | $-11.66$ | $-17.21$ (5.61) | $-15.10$ (3.55) | $-15.52$ (4.39) |
| Class-agnostic NMS, OWLv2 | $-11.45$ | $-15.73$ (4.34) | $-13.78$ (2.43) | $-14.01$ (3.17) |
| Threshold 0.05, YOLO-World | $-1.85$ | $-3.46$ (1.64) | $-2.65$ (0.85) | $-2.28$ (0.94) |
| "a photo of", OWLv2 | $-0.86$ | $-0.40$ (0.59) | $-0.56$ (0.56) | $-0.67$ (1.01) |
| Synonym mean, OWLv2 | $+0.61$ | $+0.34$ (0.41) | $+0.39$ (0.42) | $+0.50$ (0.86) |
| Budget 300 to 1,000, YOLO-World | $+1.57$ | $+2.82$ (1.28) | $+2.10$ (0.60) | $+1.86$ (0.86) |
| Budget 300 to 1,000, OWLv2 | $+1.83$ | $+3.12$ (1.34) | $+2.51$ (0.76) | $+2.01$ (0.89) |

The median error is 57% uncorrected, 35% corrected and 22% for Halves, which is closer on average but has the larger error for a single sample in all nine rows. With 500 images the correction takes the median error from 72% to 47%, and with 2,000 from 45% to 27%. A likely reason for what remains is that a small set often holds no wrong box above a correct one, and scaling zero gives zero. We have not tested this.

## E. Further detail on Sections 4.1, 6.2 and 6.3

The paper gives these results in short form.

**NMS, selection, gating and verification on the small split (Section 4.1)**

**NMS, selection and gating.** Class-agnostic NMS drops AP from 32.4 to 14.6 and AP$_r$ to 0. A tuned IoU of 0.6 meets its rule at budget 100 and shrinks to $+0.15$ [$-0.01$, $+0.31$] at budget 200. In the tuning grids, frequency-aware selection only trades one group for another. At budget 50 a rare offset of 1 moves AP$_r$ from 5.3 to 11.6 and AP from 19.8 to 17.6. The best fit for AP was therefore to do nothing. A boost of 2 at budget 100 gives dAP $-6.93$ [$-7.85$, $-6.01$] and dAP$_r$ $+11.3$ [0.0, $+24.1$]. The background gate moved the share of an image's top-10 detections that belong to classes absent from the image from 84.40% to 83.86% without raising AP. LVIS does not score most of the detections concerned (Section 6.1).

**Verification.** Checking all 87.5 candidate detections per image with CLIP raises AP$_r$ by $+2.69$ and AP by $+0.94$ over 6 random splits. Only 15 of 70 rare classes improve, 7 worsen and 48 are unchanged, and the top 5 classes carry 96% of the gain. Under a limit of 10 calls the gain mostly vanishes. An oracle that uses test labels recovers the gain of verifying everything with about 2.2 to 2.6 calls per image. A handful of detections carry the value, and no feature available before verification picked them out. The SigLIP crop separates correct from wrong rare detections far better than the detector score (V3). Small heads trained to copy that signal failed (Supplement C).

**Set size (Section 6.2)**

Set size accounts for about 70% of the gap between $+3.45$ on the first split and $+1.57$ on the confirm set. The remaining difference is within the spread of 1,000-image subsets (1.82 to 3.49). Sampling noise alone does not explain the gap. Taking $+1.57$ as the true gain, the first split was about six standard errors too high. For the IoU it does: if $+0.12$ is the true gain, the small split had about 14% power, and a significant result there would be expected to overstate the gain about 2.8 times [1], which is what we saw ($+0.33$). An interval from resampling images cannot show the effect of set size, because it describes sets of the same size only.

**Why some effects grow (Section 6.3)**

The last three columns suggested a reason. A decoding change moves nearly every affected class in the same direction, so its overall effect is close to the sum of the class effects. Within the classes that move that way, the mean effect grows on 1,000-image subsets. For the budget it goes from $+3.00$ to $+4.57$ AP on YOLO-World. A prompt change helps some classes and hurts others. The absolute class changes add up to three to four times the net effect, and those class-level changes barely depend on set size (for the photo prompt $-3.33$ and $-2.99$ AP for the classes that lose, $+2.83$ and $+2.82$ for those that gain).

The second round also corrects what the first one seemed to show. All four prompt losses on YOLO-World are exaggerated, by a factor of 1.34 to 1.44, and none of the three second-round losses on OWLv2 is. A prompt effect can therefore look larger or smaller on a small set, and two mild changes on one detector were too few to tell. We read two regularities from Table 14 after the runs and offer them as hypotheses only. The ratio falls as gross/net rises (Spearman correlation $-0.91$ over the 14 contrasts, which share images and baselines). And relative to AP, all nine prompt effects are smaller on small sets (0.38 to 0.95), while four of the five decoding effects are larger (0.96 to 1.32). The YOLO-World prompt losses thus grow, but a little less than AP itself does.

Picking the best setting on 1,000 images gave a different choice from the full set in 25% of subsets for YOLO-World and 2.5% for OWLv2, at a mean cost of about 0.02 AP, so the wrong choices were between near-ties.

## F. Set size and what a small split can detect

**Table S7.** Observed difference and the smallest difference the 1,000-image split would detect with about 80% power (Section 4.2). The power value uses the width of the measured interval and not the observed effect.

| Contrast | Observed | Detectable |
|---|---|---|
| Budget 300 to 1,000, dAP (D1) | $+3.45$ | 0.89 |
| Budget 300 to 1,000, dAP$_r$ (D1) | $+3.39$ | 10.07 |
| NMS IoU 0.6, budget 100, dAP (D2) | $+0.33$ | 0.38 |
| NMS IoU 0.6, budget 300, dAP (D2) | $+0.07$ | 0.20 |
| Synonym prompts, dAP (P1) | $+0.07$ | 0.52 |
| Synonym prompts, dAP$_r$ (P1) | $+1.56$ | 3.52 |
| Softmax gate, budget 300, dAP (D6) | $-0.02$ | 0.31 |

**Table S8.** AP of YOLO-World at budget 300 by set size: 40 random subsets of minival per size, without replacement. Mean and SD over subsets (Section 6.2).

| Images | AP (SD) | AP$_r$ (SD) | Rare classes (mean, min) | Rare boxes (mean, min) |
|---|---|---|---|---|
| 250 | 34.37 (1.81) | 26.10 (15.23) | 4.85, 2 | 14.8, 2 |
| 500 | 31.48 (1.35) | 24.92 (8.86) | 9.7, 5 | 27.1, 5 |
| 1,000 | 28.70 (0.97) | 20.99 (7.33) | 17.0, 8 | 54.1, 17 |
| 2,000 | 26.22 (0.66) | 20.70 (4.54) | 32.2, 23 | 112.1, 66 |
| 4,809 (full) | 22.11 | 16.67 | 70 | 255 |

**Table S9.** Direction and size of a change on random subsets of the 13,000 images (Section 6.3): mean over 40 subsets divided by the full-set value, and the share of subsets with the wrong sign. Written after the runs. The ratio is left out where the full-set value is below 0.3 AP. Budget rows and prompts as in Table 14, the other rows at budget 1,000.

| Change | Full set | Ratio, 1,000 | Ratio, 4,000 | Ratio, 8,000 | Wrong sign (%), 500 | Wrong sign (%), 1,000 | Wrong sign (%), 4,000 |
|---|---|---|---|---|---|---|---|
| Budget 100 to 300, YOLO-World | $+2.40$ | 1.69 | 1.37 | 1.14 | 0 | 0 | 0 |
| Budget 100 to 300, OWLv2 | $+2.84$ | 1.60 | 1.29 | 1.12 | 0 | 0 | 0 |
| Budget 300 to 1,000, YOLO-World | $+1.57$ | 1.84 | 1.41 | 1.14 | 0 | 0 | 0 |
| Budget 300 to 1,000, OWLv2 | $+1.83$ | 1.71 | 1.28 | 1.09 | 0 | 0 | 0 |
| Class-agnostic NMS, YOLO-World | $-11.66$ | 1.47 | 1.25 | 1.10 | 0 | 0 | 0 |
| Class-agnostic NMS, OWLv2 | $-11.45$ | 1.38 | 1.22 | 1.09 | 0 | 0 | 0 |
| Threshold 0.05, YOLO-World | $-1.85$ | 1.87 | 1.41 | 1.13 | 0 | 0 | 0 |
| "a photo of", OWLv2 | $-0.86$ | 0.65 | 0.86 | 1.02 | 27.5 | 7.5 | 0 |
| Synonym mean, OWLv2 | $+0.61$ | 0.54 | 0.65 | 0.82 | 12.5 | 12.5 | 5 |
| NMS IoU 0.8, YOLO-World | $-0.40$ | 1.18 | 1.22 | 1.07 | 0 | 0 | 0 |
| NMS IoU 0.5, OWLv2 | $-0.20$ | - | - | - | 12.5 | 2.5 | 0 |
| NMS IoU 0.6, YOLO-World | $+0.11$ | - | - | - | 10 | 5 | 0 |
| NMS IoU 0.8, OWLv2 | $-0.08$ | - | - | - | 50 | 32.5 | 5 |
| NMS IoU 0.5, YOLO-World | $+0.06$ | - | - | - | 37.5 | 25 | 7.5 |
| NMS IoU 0.6, OWLv2 | $-0.02$ | - | - | - | 27.5 | 17.5 | 25 |

The subsets of 8,000 images share many images with each other and with the full set, and the full set of 13,000 is itself finite, so the ratios are lower bounds if the effect keeps shrinking.

**Minival against the confirm set (Section 6.2).** The plan (p8a-minival-gap-plan.md) was written on 30 December 2026. It asked for two things of YOLO-World at budget 300: that the subsets explain at least two thirds of the gap (87% found), and that the minival AP lies inside their range (22.11 in 20.72 to 22.70). Minival images come from COCO val2017 and the confirm images from COCO train2017, so a small difference in content may remain.

**Table S10.** Published zero-shot AP on LVIS minival and on the full validation set (Section 6.2), sorted by minival AP. Most sources state that they report Fixed AP.

| Detector | Minival | Full validation | Gap | Source of both values |
|---|---|---|---|---|
| DINO-X Pro | 59.8 | 52.4 | 7.4 | arXiv:2411.14347 |
| Grounding DINO 1.6 Pro | 57.7 | 51.1 | 6.6 | DINO-X-API page (GitHub) |
| Grounding DINO 1.5 Pro | 55.7 | 47.6 | 8.1 | arXiv:2405.10300 |
| T-Rex2-L text | 54.9 | 45.8 | 9.1 | arXiv:2411.14347 |
| LLMDet-L | 51.1 | 42.0 | 9.1 | LLMDet CVPR 2025 Table 2 |
| DetCLIPv3-L | 48.8 | 41.4 | 7.4 | doi:10.1109/CVPR52733.2024.02586 |
| LLMDet-B | 48.3 | 38.5 | 9.8 | LLMDet CVPR 2025 Table 2 |
| DINO-X Edge | 48.3 | 42.0 | 6.3 | arXiv:2411.14347 |
| DetCLIPv3-T | 47.0 | 38.9 | 8.1 | doi:10.1109/CVPR52733.2024.02586 |
| DetCLIPv2-L | 44.7 | 36.6 | 8.1 | arXiv:2304.04514 |
| LLMDet-T | 44.7 | 34.9 | 9.8 | LLMDet CVPR 2025 Table 2 |
| MM-Grounding-DINO-B | 44.5 | 34.9 | 9.6 | LLMDet CVPR 2025 Table 2 |
| T-Rex2-T text | 42.8 | 34.8 | 8.0 | arXiv:2403.14610 |
| MM-Grounding-DINO-T | 41.4 | 31.9 | 9.5 | MM-Grounding-DINO page of mmdetection (GitHub) |
| OWL-ST L/14 | 40.9 | 35.2 | 5.7 | arXiv:2306.09683 |
| DetCLIPv2-T | 40.4 | 32.8 | 7.6 | arXiv:2304.04514 |
| OV-DINO-T | 40.1 | 32.9 | 7.2 | arXiv:2407.07844 |
| Grounding DINO 1.6 Edge | 40.1 | 33.3 | 6.8 | arXiv:2411.14347 |
| DetCLIP-L | 38.6 | 31.2 | 7.4 | arXiv:2304.04514 |
| GLIP-L | 37.3 | 26.9 | 10.4 | arXiv:2112.03857 |
| MM-Grounding-DINO-L | 36.8 | 29.1 | 7.7 | LLMDet CVPR 2025 Table 2 |
| Grounding DINO 1.5 Edge | 36.2 | 29.3 | 6.9 | arXiv:2411.14347 |
| Dynamic-DINO | 36.2 | 29.6 | 6.6 | ICCV 2025 Table 1 |
| DetCLIP-T | 35.9 | 28.4 | 7.5 | arXiv:2304.04514 |
| DesCo-GLIP-T | 34.6 | 26.2 | 8.4 | LLMDet CVPR 2025 Table 2 |
| OWL-ST B/16 | 34.4 | 28.6 | 5.8 | arXiv:2306.09683 |
| YOLO-World v2-L | 32.9 | 26.1 | 6.8 | arXiv:2405.10300 |
| Grounding DINO-T | 28.8 | 20.1 | 8.7 | MM-Grounding-DINO page of mmdetection (GitHub) |
| GLIP-T | 26.0 | 17.2 | 8.8 | arXiv:2112.03857 |
| YOLO-World v2-S | 22.7 | 17.3 | 5.4 | arXiv:2405.10300 |

We took detectors that are prompted with class names, were not trained on LVIS or COCO boxes as far as their tables say, and have both values in one source. There is one row per released model, with the variant trained on the most data and the largest input. Visual prompts, ablations, reproductions and methods that wrap another detector of the list are left out. Visual prompts behave differently: T-Rex2 with a Swin-L backbone and visual prompts has 47.6 AP on minival and 45.3 on the full set, a gap of only 2.3. The rule was written after most of the values had been seen. We used the numbers of a detector's own authors where we found them. The rows for DesCo-GLIP-T, MM-Grounding-DINO-B and MM-Grounding-DINO-L come from the LLMDet paper, and those for Grounding DINO-T and YOLO-World from groups that ran the released code. Several later tables print 28.4 AP on the full set for DetCLIP-L, the value of DetCLIP-T. The DetCLIPv2 paper gives 31.2, which we use. With 28.4 the largest gap would still be GLIP-L's. The list, the script and the result are published_pairs.csv, published_pairs.py and published_pairs.json.

## G. Six detectors and the tuning test

**What was run (Section 5.5).** For the four added detectors we kept the 12,000 best pairs of box and class name per image, without a score threshold, and applied NMS ourselves. On 200 images of the old tuning split each pipeline came within 0.5 AP of the official code with the same settings. Standard NMS replaces the soft NMS of RegionCLIP, which scored 0.57 to 0.63 AP higher there. The score threshold was not repeated, because the scores of the detectors are on different scales. The two checks by a second model were not run on the added detectors. The background gate could not be run on them, because it needs the best score of every class in an image and we had stored only the boxes that LVIS scores.

**Table S11.** AP and set size on six detectors. AP$_r$, AP$_c$, AP$_f$: at budget 300. Budget gain: 300 to 1,000, on all images and as the mean of 40 random sets of 1,000 images (OV-DINO 500). Gap: AP on 40 random sets of 4,809 images minus AP on all images, by budget. OV-DINO: 2,000 images.

| Detector | AP | AP$_r$ | AP$_c$ | AP$_f$ | AP at 1,000 | Gain, all | Gain, small sets | Gap at 100 | Gap at 300 | Gap at 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO-World S v2 | 18.05 | 11.13 | 16.21 | 22.31 | 19.63 | 1.57 | 2.90 | 2.77 | 3.52 | 4.04 |
| OWLv2 B/16 | 26.80 | 28.99 | 27.45 | 25.39 | 28.63 | 1.83 | 3.15 | 2.74 | 3.38 | 3.78 |
| OmDet-Turbo-T | 21.97 | 16.97 | 19.27 | 26.51 | 24.20 | 2.24 | 3.57 | 2.98 | 3.60 | 4.19 |
| OV-DINO-T | 33.21 | 31.63 | 32.49 | 33.79 | 36.07 | 2.86 | 3.48 | – | – | – |
| Detic R50 | 35.26 | 23.95 | 34.79 | 39.46 | 36.19 | 0.93 | 2.01 | 3.57 | 4.08 | 4.39 |
| RegionCLIP R50 | 20.58 | 7.87 | 18.79 | 26.67 | 24.35 | 3.77 | 4.74 | 2.75 | 3.52 | 4.35 |

**Table S12.** Prompt changes at budget 300. A change helps if it gains at least 0.3 AP with an interval above 0, and hurts if it loses at least 0.3 AP with an interval below 0. The plan decided by the percentile interval. YOLO-World and OV-DINO were not part of this test.

| Change | Detector | dAP | Percentile interval | Normal interval | Verdict |
|---|---|---|---|---|---|
| "a photo of" | OWLv2 B/16 | $-0.86$ | [$-1.19$, $-0.52$] | [$-1.19$, $-0.53$] | hurts |
| "a photo of" | OmDet-Turbo-T | $-12.91$ | [$-14.47$, $-12.97$] | [$-13.64$, $-12.18$] | hurts |
| "a photo of" | Detic R50 | $+0.41$ | [$-0.03$, $+0.66$] | [$+0.07$, $+0.76$] | no clear effect (normal interval: helps) |
| "a photo of" | RegionCLIP R50 | $+1.82$ | [$+1.47$, $+2.43$] | [$+1.31$, $+2.32$] | helps |
| Synonym mean | OWLv2 B/16 | $+0.61$ | [$+0.25$, $+0.80$] | [$+0.34$, $+0.90$] | helps |
| Synonym mean | OmDet-Turbo-T | $-0.38$ | [$-0.64$, $+0.03$] | [$-0.71$, $-0.05$] | no clear effect (normal interval: hurts) |
| Synonym mean | Detic R50 | $-1.22$ | [$-1.57$, $-1.00$] | [$-1.53$, $-0.91$] | hurts |
| Synonym mean | RegionCLIP R50 | $+0.03$ | [$-0.37$, $+0.40$] | [$-0.33$, $+0.39$] | no clear effect |

Two verdicts depend on the interval, the synonyms on OmDet-Turbo and the photo prompt on Detic. We keep the planned verdicts and count both as borderline.

**The background gate on the larger set (Section 5.1).** The forms, the grids and the way of choosing are those of D6. A form is used only if some setting keeps AP$_r$ at least at the baseline's level on the tuning images. The plan counted the null as repeated if the best form gained less than 0.3 AP or its interval included 0, at both budgets. That is the case on both detectors.

**Table S13.** The background gate, fitted on 2,000 tuning images and read on the 13,000 confirm images. Percentile intervals from 200 resamples of images.

| Detector | Form | Budget | dAP | dAP$_r$ |
|---|---|---|---|---|
| YOLO-World S v2 | Rank gate | none qualified | – | – |
| YOLO-World S v2 | Softmax gate | none qualified | – | – |
| YOLO-World S v2 | Guarded rare boost | 300 | $-0.01$ [$-0.03$, $+0.02$] | $+0.02$ [$-0.13$, $+0.25$] |
| YOLO-World S v2 | Guarded rare boost | 1,000 | $-0.00$ [$-0.02$, $+0.02$] | $-0.01$ [$-0.18$, $+0.15$] |
| OWLv2 B/16 | Rank gate | none qualified | – | – |
| OWLv2 B/16 | Softmax gate | 300 | $-0.05$ [$-0.19$, $+0.07$] | $-0.03$ [$-0.62$, $+0.39$] |
| OWLv2 B/16 | Softmax gate | 1,000 | $-0.19$ [$-0.31$, $-0.07$] | $-0.09$ [$-0.64$, $+0.37$] |
| OWLv2 B/16 | Guarded rare boost | 300 | $-0.06$ [$-0.18$, $-0.02$] | $+0.50$ [$-0.44$, $+0.92$] |
| OWLv2 B/16 | Guarded rare boost | 1,000 | $+0.03$ [$-0.07$, $+0.06$] | $+0.23$ [$-0.68$, $+0.57$] |

**The learned choice of checks on the larger set (Section 5.4).** The functions, features and settings are those of V1. Two things differ. The candidates are the 100 most confident boxes of an image, because the two detectors use different score scales, and the model is fitted on the 2,000 tuning images and read once on the confirm images. The primary test was CLIP, AP$_r$ and ten checks. The plan counted the first result as repeated unless the learned choice beat all three simple ones with every interval above 0. It does not do so on either detector. With normal intervals the verdict is the same.

Overall AP was reported beside the primary test. On YOLO-World the learned choice beats all three simple ones with both second models, at ten and at five checks. With SigLIP this costs rare classes, where it is worse than checking rare classes first. On OWLv2 no comparison on overall AP has an interval above 0. The scores are combined as in V1, so the gains differ a little from those of Section 5.4 for the same number of checks.

**Table S14.** Gain over the detector alone when a second model checks at most ten boxes per image. Confirm set, budget 1,000. Checks: mean per image. Percentile intervals from 200 resamples of images. They are biased for AP (Section 3), so a point can lie near or outside its interval.

| Detector | Second model | Choice | Checks | dAP | dAP$_r$ |
|---|---|---|---|---|---|
| YOLO-World S v2 | CLIP | Most confident first | 10.0 | $+0.24$ [$+0.11$, $+0.33$] | $+0.18$ [$-0.23$, $+1.01$] |
| YOLO-World S v2 | CLIP | Rare classes first | 10.0 | $+0.10$ [$-0.02$, $+0.22$] | $+0.67$ [$-0.17$, $+2.01$] |
| YOLO-World S v2 | CLIP | Group gate | 9.8 | $+0.19$ [$+0.08$, $+0.31$] | $+0.48$ [$-0.07$, $+1.06$] |
| YOLO-World S v2 | CLIP | Learned | 10.0 | $+0.51$ [$+0.30$, $+0.66$] | $+0.50$ [$-0.26$, $+1.16$] |
| YOLO-World S v2 | CLIP | Knows the labels | 3.2 | $+2.09$ [$+1.61$, $+2.16$] | $+3.45$ [$+1.84$, $+5.02$] |
| YOLO-World S v2 | CLIP | All 100 boxes | 100.0 | $+1.19$ [$+0.89$, $+1.37$] | $+1.99$ [$+0.70$, $+3.55$] |
| YOLO-World S v2 | SigLIP | Most confident first | 10.0 | $+0.44$ [$+0.27$, $+0.52$] | $+0.41$ [$-0.11$, $+1.23$] |
| YOLO-World S v2 | SigLIP | Rare classes first | 10.0 | $+0.24$ [$+0.06$, $+0.34$] | $+1.73$ [$+0.52$, $+3.11$] |
| YOLO-World S v2 | SigLIP | Group gate | 9.8 | $+0.39$ [$+0.17$, $+0.50$] | $+1.09$ [$+0.18$, $+1.94$] |
| YOLO-World S v2 | SigLIP | Learned | 10.0 | $+0.77$ [$+0.54$, $+0.92$] | $+0.16$ [$+0.01$, $+0.79$] |
| YOLO-World S v2 | SigLIP | Knows the labels | 3.6 | $+3.16$ [$+2.58$, $+3.17$] | $+5.34$ [$+3.03$, $+6.82$] |
| YOLO-World S v2 | SigLIP | All 100 boxes | 100.0 | $+2.24$ [$+1.71$, $+2.35$] | $+4.29$ [$+1.92$, $+6.22$] |
| OWLv2 B/16 | CLIP | Most confident first | 10.0 | $+0.06$ [$-0.08$, $+0.15$] | $+0.38$ [$-0.05$, $+0.78$] |
| OWLv2 B/16 | CLIP | Rare classes first | 10.0 | $+0.18$ [$+0.01$, $+0.22$] | $+1.23$ [$+0.00$, $+1.88$] |
| OWLv2 B/16 | CLIP | Group gate | 9.7 | $+0.05$ [$-0.06$, $+0.10$] | $+0.11$ [$-0.32$, $+0.47$] |
| OWLv2 B/16 | CLIP | Learned | 10.0 | $+0.17$ [$-0.02$, $+0.22$] | $+0.96$ [$-0.17$, $+1.58$] |
| OWLv2 B/16 | CLIP | Knows the labels | 4.4 | $+1.35$ [$+0.99$, $+1.35$] | $+2.65$ [$+1.48$, $+3.64$] |
| OWLv2 B/16 | CLIP | All 100 boxes | 100.0 | $+0.45$ [$+0.16$, $+0.53$] | $+1.35$ [$+0.13$, $+2.32$] |
| OWLv2 B/16 | SigLIP | Most confident first | 10.0 | $+0.33$ [$+0.08$, $+0.40$] | $+0.73$ [$-0.14$, $+1.40$] |
| OWLv2 B/16 | SigLIP | Rare classes first | 10.0 | $+0.23$ [$+0.00$, $+0.33$] | $+1.63$ [$-0.04$, $+3.00$] |
| OWLv2 B/16 | SigLIP | Group gate | 9.7 | $+0.06$ [$-0.05$, $+0.16$] | $-0.07$ [$-0.48$, $+0.58$] |
| OWLv2 B/16 | SigLIP | Learned | 10.0 | $+0.24$ [$-0.04$, $+0.29$] | $+0.76$ [$-0.41$, $+1.82$] |
| OWLv2 B/16 | SigLIP | Knows the labels | 4.5 | $+2.31$ [$+1.74$, $+2.26$] | $+4.27$ [$+2.30$, $+5.43$] |
| OWLv2 B/16 | SigLIP | All 100 boxes | 100.0 | $+1.08$ [$+0.66$, $+1.16$] | $+2.45$ [$+0.73$, $+4.09$] |

**Table S15.** Learned choice minus each simple choice, in the same runs.

| Detector | Second model | Compared with | dAP, 10 checks | dAP$_r$, 10 checks | dAP, 5 checks | dAP$_r$, 5 checks |
|---|---|---|---|---|---|---|
| YOLO-World S v2 | CLIP | Most confident first | $+0.26$ [$+0.08$, $+0.41$] | $+0.32$ [$-0.68$, $+0.98$] | $+0.17$ [$+0.04$, $+0.29$] | $-0.08$ [$-0.41$, $+0.08$] |
| YOLO-World S v2 | CLIP | Rare classes first | $+0.41$ [$+0.20$, $+0.57$] | $-0.17$ [$-1.71$, $+0.67$] | $+0.25$ [$+0.05$, $+0.38$] | $-0.35$ [$-1.49$, $+0.27$] |
| YOLO-World S v2 | CLIP | Group gate | $+0.32$ [$+0.11$, $+0.49$] | $+0.02$ [$-0.95$, $+0.66$] | $+0.18$ [$+0.02$, $+0.32$] | $-0.39$ [$-1.18$, $+0.21$] |
| YOLO-World S v2 | SigLIP | Most confident first | $+0.34$ [$+0.17$, $+0.51$] | $-0.25$ [$-0.96$, $+0.19$] | $+0.26$ [$+0.07$, $+0.36$] | $-0.04$ [$-0.50$, $+0.21$] |
| YOLO-World S v2 | SigLIP | Rare classes first | $+0.53$ [$+0.33$, $+0.76$] | $-1.57$ [$-2.83$, $-0.40$] | $+0.31$ [$+0.10$, $+0.50$] | $-1.10$ [$-2.31$, $-0.17$] |
| YOLO-World S v2 | SigLIP | Group gate | $+0.39$ [$+0.21$, $+0.63$] | $-0.93$ [$-1.66$, $-0.07$] | $+0.23$ [$+0.05$, $+0.41$] | $-0.93$ [$-1.97$, $-0.10$] |
| OWLv2 B/16 | CLIP | Most confident first | $+0.11$ [$-0.08$, $+0.19$] | $+0.57$ [$-0.30$, $+1.14$] | $+0.05$ [$-0.10$, $+0.13$] | $+0.43$ [$-0.35$, $+1.01$] |
| OWLv2 B/16 | CLIP | Rare classes first | $-0.01$ [$-0.13$, $+0.07$] | $-0.27$ [$-0.84$, $+0.19$] | $-0.10$ [$-0.17$, $+0.00$] | $-0.69$ [$-1.15$, $-0.02$] |
| OWLv2 B/16 | CLIP | Group gate | $+0.12$ [$-0.05$, $+0.20$] | $+0.85$ [$-0.39$, $+1.51$] | $+0.10$ [$-0.07$, $+0.15$] | $+0.85$ [$-0.12$, $+1.40$] |
| OWLv2 B/16 | SigLIP | Most confident first | $-0.09$ [$-0.26$, $+0.02$] | $+0.02$ [$-0.78$, $+0.85$] | $+0.07$ [$-0.15$, $+0.15$] | $+1.02$ [$-0.15$, $+1.80$] |
| OWLv2 B/16 | SigLIP | Rare classes first | $+0.01$ [$-0.20$, $+0.12$] | $-0.87$ [$-1.89$, $+0.04$] | $-0.00$ [$-0.18$, $+0.08$] | $-0.20$ [$-1.03$, $+0.30$] |
| OWLv2 B/16 | SigLIP | Group gate | $+0.18$ [$-0.10$, $+0.25$] | $+0.82$ [$-0.56$, $+1.84$] | $+0.18$ [$-0.10$, $+0.20$] | $+1.33$ [$+0.07$, $+1.98$] |

**The tuning test (Section 6.4).** In each of 40 draws we took 1,000 random confirm images for tuning, another 1,000 as fresh images, and all others. The settings were an NMS IoU of 0.5, 0.6, 0.7 or 0.8 with plain names, and, except on YOLO-World, "a photo of" and the synonym mean at IoU 0.7. Plain names at 0.7 are the baseline. A class without ground truth in the tuning images keeps the baseline. Luck is the gain on the tuning images minus the gain on the fresh ones, and set size is the gain on the fresh images minus that on all others. For YOLO-World and OWLv2 the boxes were merged and cut to 1,000 per image after the choice. For the other three, each class takes its AP from the run with its own setting. On the first two detectors the two ways differ by at most 0.19 AP in the gain on the tuning images and 0.05 in the real gain.

The bandit uses Thompson sampling. Each class tries one setting per batch of 100 images, and the reward is the AP of the class on that batch minus the baseline's. The equal split takes the settings in turn. We required the bandit to beat it by 0.1 AP, and it did so on no detector.

**Table S16.** Other tuners: gain in AP on all images not used for tuning, 1,000 tuning images, mean over 40 draws with the 2.5 and 97.5 percentiles. The last two columns give the full search per class with 4,000 tuning images.

| Detector | Bandit | Equal split | One setting for all classes | 4,000 images, tuning images | 4,000 images, all others |
|---|---|---|---|---|---|
| YOLO-World S v2 | $+0.00$ [$-0.01$, $+0.02$] | $+0.00$ [$-0.01$, $+0.02$] | $+0.07$ [$+0.00$, $+0.09$] | 0.45 | 0.06 |
| OWLv2 B/16 | $+0.16$ [$+0.07$, $+0.26$] | $+0.17$ [$+0.09$, $+0.28$] | $+0.20$ [$-0.05$, $+0.32$] | 2.63 | 0.84 |
| OmDet-Turbo-T | $-0.06$ [$-0.19$, $+0.05$] | $-0.11$ [$-0.23$, $+0.01$] | $-0.01$ [$-0.11$, $+0.10$] | 2.00 | 0.10 |
| Detic R50 | $+0.01$ [$-0.06$, $+0.09$] | $+0.01$ [$-0.06$, $+0.06$] | $+0.14$ [$-0.03$, $+0.40$] | 2.19 | 0.30 |
| RegionCLIP R50 | $+0.37$ [$+0.28$, $+0.45$] | $+0.39$ [$+0.29$, $+0.51$] | $+0.99$ [$+0.74$, $+1.13$] | 5.24 | 1.67 |

## References

[1] Andrew Gelman, John Carlin. Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors. Perspectives on Psychological Science 9(6):641–651, 2014. doi:10.1177/1745691614551642
