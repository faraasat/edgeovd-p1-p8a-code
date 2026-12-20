# LLMCV pilot: crop-based verification of rare detections (Mac CPU, 2026-10-27)

Question: on detections of YOLO-World S v2 on LVIS minival, does a second opinion from pixels (CLIP/SigLIP crop re-scoring, or a small VLM given the crop and a candidate class list) separate correct from wrong detections better than the detector score, especially for rare predicted classes? This tests the **pixel route** that LLMCV's RoI-feature route (design doc) must beat or match. It does NOT test detector-feature tokens: no LLMCV model exists.

## Setup (all CPU, no GPU quota)
- Images: 235 LVIS minival (= COCO val2017) images: 165 chosen because the cached P4 run (`edgeovd-p4-shift-a`, downloaded with 1 call, no retry needed; the cache has no boxes) had a labelled rare-predicted detection, plus 70 random others (seed 0). The rare set is therefore selected on the same detector's output; this is the population the gate escalates, not a random sample of minival.
- Detections: YOLO-World S v2 re-run locally (ultralytics 8.x, measurement only, conf 0.001, NMS IoU 0.7, top-100, imgsz 640), labelled with the P4 protocol rule (correct / wrong / unlabelled; only labelled kept). Sample: all 226 labelled rare-predicted detections (30 correct, 13%), 81 common (24 correct), 450 random frequent (270 correct, 60%). Rare share correct matches the P4 cache (13%).
- Candidate list per detection: predicted class + up to 3 other classes from the detector's own overlapping detections (IoU >= 0.5); options shuffled for the VLM.
- Crop: box + 15% context, min 16 px.
- Methods: (i) detector score; (ii) `clip_*` OpenAI CLIP ViT-B/32 and `siglip_*` google/siglip-base-patch16-224 on the crop, `_raw` = image-text logit of the predicted class, `_list` = softmax over the candidate list; (iii) `smolvlm256_list` = SmolVLM-256M-Instruct, crop + prompt with lettered options plus 'none of these', probability of the predicted class's letter from one forward pass (image splitting off, 512 px); fusion rows = mean percentile rank of detector score and verifier.
- Target: detection correct. Budget e = fraction escalated; the system answers the top (1 - e) by score and we report precision of the answered set. 95% bootstrap CIs over detections (AUROC). Code: `src/llmcv/verify.py` (tests `tests/test_verify.py`), `scripts/llmcv/{make_dets,run_verifiers,analyze_pilot}.py`; results `results/llmcv/pilot_results.json`, `pilot_records.json`, `pilot_verifier_scores.json`.

## Results
AUROC (95% CI) for 'detection is correct':
| Method | rare (n=226) | common (n=81) | frequent (n=450) |
|---|---|---|---|
| detector score | 0.671 [0.58, 0.76] | 0.751 [0.63, 0.86] | **0.831** [0.79, 0.87] |
| CLIP raw | 0.876 [0.82, 0.92] | 0.842 | 0.631 |
| CLIP list | 0.774 [0.69, 0.85] | 0.827 | 0.555 |
| SigLIP raw | **0.929** [0.89, 0.97] | 0.842 | 0.675 |
| SigLIP list | 0.870 [0.82, 0.91] | 0.852 | 0.571 |
| SmolVLM-256M list | 0.562 [0.44, 0.68] | 0.576 | 0.528 |
| fusion det + SigLIP raw | 0.894 [0.85, 0.94] | 0.883 | 0.827 |
| fusion det + CLIP raw | 0.854 | 0.878 | 0.800 |

Precision of the answered set at escalation budget e (rare group; 30 correct of 226, so each point moves about 0.4 pp per detection; base rate 0.133):
| Method | e=0.3 (answer 70%) | e=0.5 | e=0.7 (answer 30%) |
|---|---|---|---|
| detector | 0.171 | 0.186 | 0.206 |
| CLIP raw | 0.190 | 0.257 | 0.368 |
| SigLIP raw | 0.190 | 0.257 | 0.412 |
| SigLIP list | 0.190 | 0.265 | 0.397 |
| SmolVLM-256M | 0.139 | 0.159 | 0.162 |
Frequent group at e=0.5: detector 0.853 vs SigLIP raw 0.720 vs fusion det+SigLIP raw 0.844.

Latency per verification, Mac CPU (8 threads, M-series, one crop, median): CLIP B/32 36 ms (4 candidate texts), SigLIP-B/16 70 ms, SmolVLM-256M 189 ms (p90 233 ms; 64 visual tokens + ~60 text tokens + SigLIP-93M at 512 px). Not phone numbers; phone latency is unmeasured.

## Reading
1. **Rare detections are where a pixel second opinion helps most.** The detector score separates correct from wrong rare detections only weakly (AUROC 0.67), and CLIP/SigLIP crop scores raise it to 0.88-0.93 (CIs clear of the detector). In the same pool the verifiers hurt on frequent classes (0.63-0.68 vs 0.83), where the detector is already good; rank fusion keeps frequent at 0.83 and rare at 0.89. This supports the premise of group-conditional escalation: send rare-predicted detections to a verifier, not everything.
2. Precision at a fixed escalation budget improves but stays low in absolute terms: at e=0.7 rare precision of answered detections 0.41 (SigLIP) vs 0.21 (detector) vs base rate 0.13. Only 30 correct rare detections: differences between CLIP and SigLIP are within noise; the gap to the detector at e=0.5 and 0.7 is not tested with a CI (precision CIs not computed; AUROC CIs are).
3. **SmolVLM-256M with an option-letter prompt is at chance** (AUROC 0.56 rare, picks the predicted option 21% of the time, 4 to 5 options). With an untuned prompt and a 256M model this says: do not expect a tiny VLM to verify from pixels zero-shot; it is not evidence about a trained LLMCV. A fair VLM baseline needs Qwen3-VL-2B or SmolVLM-500M and prompt variants (not run: download/CPU time).
4. Implication for the design: a **trained** class-list head on frozen contrastive features (as in the SigLIP/CLIP rows) is a strong, cheap comparator the RoI-token verifier must beat; the LLM adds value only if it uses context/multiple candidates beyond what a contrastive crop score gives. The CLIP/SigLIP 'raw' score (no candidate list) beat the list-softmax variant, so list competition by itself did not help here.

## Limits (state in any use)
- Small n (30 correct rare detections, 226 total); one detector; one image subset with selection on detector output; the rare group is defined by the predicted class and labels are LVIS federated labels (only labelled detections counted); crops use ground-truth-free detector boxes but a 15% context choice was not tuned (nor was anything else; no hyper-parameter was searched).
- Not tested: detector-feature tokens, any trained verifier, INT8 features, phone latency, AP with the verifier in the loop, SigLIP/CLIP in the P4 gate (the OWLv2 proxy in the P4 pilot was inconclusive).
- CLIP/SigLIP were trained on web data that may contain LVIS/COCO images; exposure is unaudited. SmolVLM was run only at 256M.
- The caches/images are not committed (`data` and scratch); regenerate with the commands in the script headers.

## Next (CPU-feasible)
1. Store PAN features at these 757 boxes (one local detector pass with hooks) and fit a linear/MLP probe: does detector-feature RoI pooling carry the signal that SigLIP crops carry? This is the cheapest test of E1 and needs no GPU.
2. Same with SmolVLM-500M / Qwen3-VL-2B and prompt variants, on rare only (about 226 crops).
3. Bootstrap CIs for precision at budget; more rare images (use cpuB shards and RF100-VL) before any number enters a paper.
