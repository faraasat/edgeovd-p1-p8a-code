# P1: can a language model write the prompt list for a scene under a deadline? (written 2026-12-26, before any list was generated or any run)

**Question.** Section 4.2 of the short paper: 350 ms leaves room for 57 prompts once the work around the network is counted. Which 57? A language model (LLM) that is told only the scene can choose them once, before the app ships, without pictures or labels.

**Prior work.** VocAda (Test-time Vocabulary Adaptation, 2025) cuts the class list per image with a captioning model and an LLM and gains accuracy on COCO and Objects365; LOVD (ACM MM 2024) filters by image; a driving system (2025) prunes prompts by context. All need work per image or are tied to one domain. New here, as far as a short search shows: one list per scene chosen in advance, sized by a measured phone deadline, and compared with same-size lists. This is a bounded search.

## Lists (57 names of the 1,203 LVIS classes)
- `llm`: openai/gpt-oss-120b (primary). Also qwen/qwen3.8-27b and gemma-4-31b-it. Free APIs, temperature 0, one request per scene, the full name list in the request. Names not in the list and repeats are dropped, more than 57 are cut, fewer are kept as they are. No edit by hand. A failed or empty answer is asked again, at most three times.
- `freq`: the 57 classes found in most images of the statistics part.
- `rand`: 57 random classes (seed 0, one draw per scene).
- `label`: the 57 classes found in most images of the same scene in the statistics part. It needs labelled photos of the scene and serves as an upper reference.
- `all`: all 1,203 names. It misses the 350 ms deadline.

## Images
LVIS v1 val. Scenes: kitchen, bathroom, bedroom, living room, office, restaurant, street, beach, park, airport. An image belongs to a scene if the word stands in at least two of its five COCO captions. Statistics part: the 4,809 images from COCO val2017. Test part: the 15,000 images from COCO train2017. A scene with fewer than 100 test images is dropped and reported.

## Run
YOLO-World S v2, FP32, 640 px, multi-label, score above 0.001, class-wise NMS at 0.7, at most 300 boxes, one GPU, free Kaggle. The model is run again for every list, since the prompts enter the network.

## Measures
- AP over all classes with an object in the scene's test images. A class missing from the list scores 0. Mean over scenes. LVIS rules (unverified classes ignored); point values are checked against the official `lvis` package (within 0.05).
- Share of labelled objects whose class is in the list.
- AP over the classes of the `llm` list only, for `llm` and `all`: what the extra prompts cost.

## Rule
Image bootstrap within scene, 200 resamples, paired; mean over scenes; two primary contrasts, z = 2.24.
- **The LLM list helps** if `llm` - `freq` is above 0 with its interval.
- `llm` - `rand` must also be above 0, or the test itself is doubtful.
- Reported without a rule: `label` - `llm`, the two other LLMs, each scene, the listed classes against `all`.
- **Expected.** `llm` beats both and stays below `label`; on the listed classes the short list gains over `all`.
- Limits known now: one detector, scenes come from captions, FP32 on a GPU and not INT8 on the phone, AP counts rare classes as much as common ones.
All arms are reported whatever the result.

**Change before any detector run (2026-12-26).** With its default setting gpt-oss-120b returned empty answers for two of the first three scenes, because its reasoning used up the free output limit. All its lists are made again with `reasoning_effort: low`. The one list already made is kept outside the paper and not used.

**Before any detector run (2026-12-26).** gemma-4-31b-it answered for two of ten scenes; the free service refused the rest in more than three tries each. By the rule above it is left out. gpt-oss-120b and qwen3.8-27b have all ten scenes. For the beach, 48 of the 60 names from gpt-oss-120b were not on the list and were dropped, so that list has 12 names.

**Before any detector run (2026-12-26), change of machine.** Both free Kaggle GPU slots stayed busy, so the run moves to one Cloud Run L4 GPU. `driver.py`, `lists.json` and the rules are unchanged; `cloud_job.py` only fetches the inputs.

## Result (26 Dec 2026, one L4 GPU, 31 minutes)

Seven scenes have at least 100 test images (2,824 image-scene pairs); bedroom (89), office (44) and restaurant (79) are dropped by the rule. AP matches the official `lvis` package in every checked cell.

- **The LLM list does not help.** `llm` - `freq` = -1.06 AP [-1.73, -0.38]: it loses. `llm` - `rand` = +3.92 [3.40, 4.45], so the test itself works.
- Mean AP: all 24.31, label 7.92, freq 6.28, qwen3.8-27b 6.13, llm 5.23, rand 1.30.
- Without a rule: qwen3.8-27b - freq = -0.16 [-0.89, 0.57]; label - llm = +2.69 [2.09, 3.29]; on the listed classes the short list beats all 1,203 names by 6.60 [5.64, 7.57].
- Expected and wrong: `llm` beats `freq`. Expected and right: below `label`, gain on the listed classes.
- After the fact: the loss depends on the beach, where only 12 names were left. Over the other six scenes the mean difference is -0.20.
