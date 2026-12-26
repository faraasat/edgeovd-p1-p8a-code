# P8-null A: a second model checks the boxes, on two detectors (written 2026-12-26, before any of these runs)

Repeats V2 and V3 (`p5-cascade.md`, `llmcv-pilot.md`), which used YOLO-World only. V2 on 4,809 images: CLIP on all 87.5 candidates per image gave dAP_r +2.69 and dAP +0.94; at most 10 calls gave nothing.

Known before this plan: those results; every decoding and prompt result on the 13,000 images; that about 43 (OWLv2) and 30 (YOLO-World) of the 1,000 stored detections per image belong to a class LVIS scores in that image. Not known: any verifier score on these images, any verifier result for OWLv2.

## Setting
- Stored pools: per-class NMS 0.7, top 1,000 per image, budget 1,000, both detectors. 2,000 tune2 images fit one weight, 13,000 confirm images are read once.
- Verifiers: CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) and SigLIP B/16 (`google/siglip-base-patch16-224`), FP16. Crop = box plus 15% context, prompt "a photo of a {name}.", score v = image-text logit of the detected class, as before. Crops are resized on the GPU; agreement with the official processors is reported on 200 crops, and the run is not used if the median correlation of v is below 0.98.
- Depth K: the K detections with the highest detector score in an image are checked. K = 100 is primary (V2 used 87.5), 10 and 1,000 are secondary. A detection whose class is not scored in that image cannot change AP, because nothing is removed by the budget, so its verifier score is not computed. The cost is still K calls per image.
- Fusion: logit(score) + w * (v - m) / s for checked detections, unchanged for the others. m and s are the mean and SD of v over the checked tune2 detections. w from {0, .25, .5, 1, 1.5, 2, 3, 4} with the highest tune2 AP, one fit per detector, verifier and K; a tie goes to the smaller w. V2 used a logistic fusion with group terms; this one has a single weight.

## Reading
- Eight primary tests at K = 100: {CLIP, SigLIP} x {YOLO-World, OWLv2} x {dAP, dAP_r}. Paired image bootstrap, 200 resamples, normal interval, z = 2.73.
- **Gains / loses** if the adjusted interval excludes 0, else **no difference shown**. w = 0 is a null by construction.
- V2 **repeats** on a detector if CLIP at K = 100 gains in AP_r there.
- Secondary, no verdict: K = 10 and 1,000; AP_c and AP_f; for rare classes the AUROC of the detector score and of v, correct against wrong at IoU 0.5 (V3).
- Predictions: CLIP gains in AP on YOLO-World, by less than the +0.94 of V2; SigLIP gains more than CLIP on YOLO-World; CLIP does not gain on OWLv2, whose own backbone is a stronger CLIP-type model.

All cells are reported whatever the result. No change of rule after results are seen.

## Change before any result (26 Dec 2026)

The first trial (50 images per part, no AP computed) stopped at the agreement rule: CLIP reached 0.989, 0.977 and 0.979 against the limit of 0.98, SigLIP 0.996 on all parts. The crops match the official ones to 0.004 in normalised pixel units, so the suspected cause was the half-precision model. The models now run in full precision and resized pixels are rounded to whole values, as the official code does. The limit is unchanged.

## Result (26 Dec 2026, one L4 on Google Cloud)

**Checks.** Agreement with the official processors: CLIP 0.989 to 0.994, SigLIP 0.997 (limit 0.98). No score missing (482,538 and 715,368 per verifier). Baselines reproduce: 19.627 and 28.633.

Primary, K = 100, interval adjusted for eight tests:

| Detector | Verifier | w | dAP | dAP_r |
|---|---|---|---|---|
| YOLO-World | CLIP | 0.5 | +1.12 [0.80, 1.44] gains | +1.39 [-0.35, 3.12] no difference shown |
| YOLO-World | SigLIP | 1.0 | +2.18 [1.75, 2.61] gains | +3.87 [1.23, 6.50] gains |
| OWLv2 | CLIP | 0.25 | +0.42 [0.11, 0.73] gains | +1.53 [0.15, 2.90] gains |
| OWLv2 | SigLIP | 0.25 | +1.01 [0.67, 1.34] gains | +2.12 [0.17, 4.07] gains |

**V2 (CLIP gains in AP_r)** repeats on OWLv2 and is not shown on YOLO-World, although overall AP gains on both.

Secondary (95%, no verdict). K = 1,000: YOLO-World CLIP +2.32 [1.98, 2.66], SigLIP +5.44 [4.90, 5.98]; OWLv2 CLIP +0.76 [0.48, 1.03], SigLIP +1.69 [1.41, 1.98]. K = 10: at most +0.28.

V3, AUROC on rare classes (detector / CLIP / SigLIP): YOLO-World 0.810 / 0.875 / 0.923; OWLv2 0.867 / 0.783 / 0.852. On OWLv2 neither verifier alone ranks rare boxes better than the detector, but adding its score still helps.

**Predictions.** Wrong: the CLIP gain on YOLO-World is not below V2's +0.94 (different K and fusion, so not a strict comparison), and CLIP does gain on OWLv2. Right: SigLIP gains more than CLIP on YOLO-World.
