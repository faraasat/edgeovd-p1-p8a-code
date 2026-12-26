# P8-null A: prompts written by a language model (written 2026-12-26, before any text was generated or any run)

Question: do prompts written by a large language model (LLM) help two open-vocabulary detectors, and if so, is it their meaning or only the averaging of several texts?

Prior work. Kaul et al. (ICML 2023) report +1.6 AP_r from LLM descriptions with a trained detector. Choi and Greer (arXiv 2505.09139) use LLM prompts with OWLv2 on two small datasets. For image classification, Roth et al. (ICCV 2023, WaffleCLIP) match LLM descriptors with random words, and Ma et al. (AAAI 2025) ask the same question. LexiDet-OVD (arXiv 2611.29851, WACV 2027) measures wording on 30 classes. In a search on 2026-12-26 we found no test of LLM text against a meaningless control on an open-vocabulary detector with all 1,203 LVIS classes. This is a bounded search, not proof of absence.

Known before this plan: all results of `p8a-remaining-rows-prereg.md` (human synonyms: no difference on YOLO-World, +0.66 on OWLv2; templates and definitions lose on both).

## Texts
- Model: Qwen/Qwen2.5-7B-Instruct, greedy decoding, FP16, one request per class, class name only (no definition, no image, no score). Texts are generated once and committed before the detector run. They are not edited by hand.
- Synonyms: up to 5 other names. Dropped by rule: empty, longer than 5 words, a repeat, or equal to the name of another LVIS class.
- Descriptions: up to 5 visual features of at most 6 words. Dropped by rule: empty, longer than 8 words, a repeat.
- A class left with nothing keeps its plain name.

## Arms (each class embedding is the unit mean of the unit text features, the plain name always included)
- `name`: plain name (control). `syn`: the human synonyms of LVIS (repeat).
- `lsyn`: name + LLM synonyms.
- `ldesc`: name + "{name}, {feature}" for each feature.
- `lswap`: as `ldesc`, with the features of another class (one fixed random derangement, seed 0).
- `lrand`: as `ldesc`, each feature replaced by as many words drawn at random (seed 0) from all feature words.

## Run and reading
- YOLO-World S v2 and OWLv2 B/16, the same 13,000 images, code, NMS and pool as before. Primary budget 1,000; 300 also reported.
- Control: `name` within 0.05 AP of the stored values (19.635 and 28.636), else the run is not used.
- Eight primary contrasts, dAP, four per detector: `lsyn` - `name`, `ldesc` - `name`, `ldesc` - `lswap`, `ldesc` - `lrand`. Paired image bootstrap, 200 resamples, normal interval, adjusted for eight tests (z = 2.73).
- **Gains / loses** against `name` if the adjusted interval excludes 0, else **no difference shown**.
- **Meaning matters** for a detector only if `ldesc` beats both `lswap` and `lrand` with adjusted intervals above 0. If `ldesc` gains over `name` but does not beat both, the gain is not credited to the descriptions.
- Secondary, no verdict: `lswap` and `lrand` against `name`, `lsyn` against `syn`, AP_r, budget 300.
- Predictions: `lsyn` gains on OWLv2 and shows no difference on YOLO-World; `ldesc` loses on YOLO-World.
- Limits known now: one language model, one instruction, one derangement; OWLv2 reads 16 tokens.

All arms are reported whatever the result. No change of rule after results are seen.

## Texts, frozen before the detector run (26 Dec 2026)

Qwen2.5-7B-Instruct wrote the answers in 9 minutes on one L4. After the rules above, 1,198 of 1,203 classes have at least one synonym (534 have five) and all have at least one feature (1,202 have five); 481 synonyms were dropped because they name another LVIS class. Nothing was edited by hand, including odd answers such as "favo" for bookmark. The detector run uses one L4 on Google Cloud instead of two T4s; code, images and control rule are the same.

Raw answers: `notebooks/kaggle/p8a_llm/llm_raw.json.gz` (sha256 of the unpacked file `b7ba49969d6baae7eaec1034a9e41893ef8d37ae494f192b9726610ba5b01ec8`). `clean.py` turns them into `llm_texts.json` (sha256 `bcbcb56ed1a763df7cb1a11020d0f85315dcce06208d1e5ddf3b982e504e05e6`), the file the detector run reads. This note was committed a few minutes after the run was launched and before it gave any result.

## Run 1, one L4 on Google Cloud (26 Dec 2026)

**Control.** YOLO-World 19.626 against 19.635: passes. OWLv2 28.583 against 28.636: off by 0.053, limit 0.05. By the rule the OWLv2 part is not used. The limit is not changed. The whole test is repeated with the same files on two T4s (free Kaggle), the hardware of the stored values. If the control passes there, run 2 is the result, and run 1 is reported next to it.

dAP at budget 1,000, interval adjusted for eight tests:

| Contrast | YOLO-World | OWLv2 (control missed) |
|---|---|---|
| lsyn - name | -0.40 [-1.07, 0.26] | -2.06 [-2.68, -1.44] |
| ldesc - name | +0.01 [-0.49, 0.51] | -4.57 [-5.15, -3.98] |
| ldesc - lswap | +1.23 [0.73, 1.74] | +0.72 [0.12, 1.32] |
| ldesc - lrand | +0.53 [-0.01, 1.08] | -0.41 [-1.02, 0.21] |

Both predictions failed on this run: LLM synonyms do not gain on OWLv2 (they lose), and descriptions do not lose on YOLO-World (no difference shown).

## Run 2, two T4s on Kaggle (26 Dec 2026): the result

**Control.** YOLO-World 19.635 and OWLv2 28.636, both equal to the stored values. Both pass, so run 2 is the result. Every AP contrast between arms is within 0.07 of run 1, and every verdict is the same.

dAP at budget 1,000, interval adjusted for eight tests:

| Contrast | YOLO-World | OWLv2 |
|---|---|---|
| lsyn - name | -0.41 [-1.07, 0.25], no difference shown | -2.10 [-2.73, -1.47], loses |
| ldesc - name | -0.04 [-0.52, 0.45], no difference shown | -4.62 [-5.21, -4.03], loses |
| ldesc - lswap | +1.19 [0.69, 1.69] | +0.72 [0.12, 1.33] |
| ldesc - lrand | +0.50 [-0.05, 1.05] | -0.41 [-1.00, 0.19] |

**Meaning matters** is not met for either detector: descriptions beat another class's description, but not random words. Both predictions failed.
