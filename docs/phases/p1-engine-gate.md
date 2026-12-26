# P1: does the loss limit catch the broken engine, a third detector, and a second engine (plan written 2026-12-26, before any run)

Free Kaggle CPU. Why: open objections 1, 2 and 4 in `docs/research/edgeovd/notes/p1-engine-version-prior-art-2026-12-26.md`.

## Part 1. Loss limit as a gate for engine updates
Saved boxes only, no new inference. Code: `notebooks/kaggle/p1_engine_gate/`.

**Situation.** An app already runs a compressed file on an approved release and wants to move to another release. Reference: the same file with XNNPACK on 1.4.0. Candidates: the same file with XNNPACK on every other release that loads.

| Detector | Files | Images | Cut-off |
|---|---|---|---|
| YOLO-World S | 4 | 100 | 0.25 |
| OWL-ViT B/32, file A | 1 | 100 | 0.1 (scores are lower; the model library's usual default) |

Broken pairs: XNNPACK on 2.0.2 to 2.1.2. Good pairs: all others. For 2.1.4 and 2.1.5 only the rerun with the fixed runner counts.

| Check | Labels | Alarm when |
|---|---|---|
| Limit | yes or no on new boxes only; the reference's boxes were judged once | F1-loss limit above 10% of the reference F1 (slack 0.05, IoU 0.5, as in the fresh test) |
| Agreement | none | F1 disagreement between the two sets of boxes above 10% |
| Repeat run | none | outputs of two runs differ. Not run: earlier runs were bit-identical, so it cannot alarm |

**Rule.** The limit works as a gate if it alarms on every broken pair and on no good pair, with 100 images, and in at least 95% of 1,000 random draws of 20 images, for each detector.

**Expected.** The agreement check probably does as well on a fault this large. If it does, the limit adds a guaranteed number and fewer false alarms at most, not detection, and the paper must say so.

**Known before.** On 300 images the two-step recall limit already separated 2.1.2 from 2.3.0 (pilot). AP of every pair is known. Not known: F1 loss, F1 limit or disagreement of any pair here.

Reported without a rule: the same against the float model; 5, 10 and 50 images; labels needed.

## Part 2. Third detector, RF-DETR S (Apache-2.0, COCO, 30 BATCH_MATMUL)
Same files (A to D), choice rule, releases and predictions 1 to 3 as `p1-engine-second-detector.md`. Choice on COCO val2017 positions 3,401 to 3,440, test on positions 1 to 100. COCO AP. This detector is not open-vocabulary.

## Part 3. Second and third engine: ONNX Runtime and OpenVINO on x86
One INT8 file of RF-DETR S, made once with ONNX Runtime's own static quantiser (default signed 8-bit settings, 8 images). First of these recipes to keep at least 50% of float AP on the 40 choice images: convolution, MatMul and Gemm; MatMul and Gemm. The same file then runs on 16 ONNX Runtime releases (1.17.3 to 1.32.0) and 9 OpenVINO releases (2024.1 to 2026.5.1), 100 images.
Yardstick: the same file in ONNX Runtime with all graph optimisations off, where the arithmetic is done in float around the rounding steps.
- **Collapse:** AP below half of the yardstick. **Loss:** below 90%.
- Expected: neither, since no such fault is known to us. A null result is reported as such, and then the paper has one case, not a pattern.

## Result of part 1 (2026-12-26): rule not met for YOLO-World, met for OWL-ViT
Kaggle run complete, 100 images. Summary: `results/edgeovd/p1-engine-gate/gate_summary.json`. No limit was violated.

**All 100 images**
| Detector | Pairs | True F1 loss | Limit | Disagreement | Limit alarms | Agreement alarms |
|---|---|---|---|---|---|---|
| YOLO-World, broken | 20 | 16.0 to 27.1 (all but 0.2 to 0.5 of the reference F1, or all of it) | same | 97.6 to 100% | 20 of 20 | 20 of 20 |
| YOLO-World, good | 42 | -0.2 to 0.6 | 0.0 to 0.8 | 0 to 7.6% | 0 of 42 | 0 of 42 |
| OWL-ViT, broken | 2 | 9.8 of 33.7 | 9.8 | 61.3% | 2 of 2 | 2 of 2 |
| OWL-ViT, good | 2 | -0.6 | -0.3 | 29.0% | 0 of 2 | **2 of 2** |

**Random draws of fewer images** (share of 1,000 draws in which every pair is judged rightly)
| Images | YOLO: broken caught, limit / agreement | YOLO: good passed | OWL: broken caught | OWL: good passed |
|---|---|---|---|---|
| 5 | 99.5 / 100 | 38.0 / 35.7 | 82.5 / 100 | 80.5 / 0.1 |
| 10 | 100 / 100 | 53.2 / 47.5 | 91.3 / 100 | 88.2 / 0.0 |
| **20 (the rule)** | 100 / 100 | **78.9** / 73.6 | 98.8 / 100 | 96.2 / 0.0 |
| 50 | 100 / 100 | 99.3 / 98.6 | 100 / 100 | 100 / 0.0 |

- **The rule is missed:** with 20 images the limit raises a false alarm on at least one of the 42 good YOLO-World pairs in 21% of draws (95% needed). It passes at 50 images, but that was not the rule.
- **On YOLO-World the no-label check does practically as well**, as expected.
- **On OWL-ViT the no-label check cannot tell** a harmless update from a harmful one at this threshold: ordinary rounding differences move 29% of boxes. The limit can. A threshold set per detector (29% against 61%) would separate them, but it needs a known good release to set it.
- **The limit is not cheap there:** 768 of 820 OWL-ViT boxes count as new at slack 0.05, so it amounts to labelling almost everything.
- Only two broken and two good OWL-ViT pairs, and within each group the outputs are identical, so this is one case each.
- Against the float model the limit alarms on all good MER and 99.99th-percentile files too. Those alarms are right: the files really lose more than 10% of F1 at this cut-off.

## Parts 2 and 3: log
- 2026-12-26: small trial (4 choice images, 4 test images, 2 calibration images) finished without a fault. All releases install. Its numbers are not used.
- The full test is split into two jobs that do not depend on each other, `tflite` (part 2) and `onnx` (part 3). Files, images, rules and releases are unchanged.

## Result of part 2 (2026-12-26): RF-DETR S loses accuracy but does not collapse
Kaggle job complete, no failed step. File A was picked (56.0 of 57.6 float AP on the 40 choice images; 27 of its 30 INT8 BATCH_MATMUL have a nonzero second zero point). 100 test images, COCO AP. Summary: `results/edgeovd/p1-engine-gate/rfdetr_litert_summary.json`.

| File | Kernels, release | AP | Share of built-in |
|---|---|---|---|
| float | built-in, 2.3.0 | 61.2 | |
| A | built-in, 2.3.0 | 59.5 | 100% |
| A | XNNPACK 2.1.1 and 2.1.2 (same outputs) | **48.3** | **81%** |
| A | XNNPACK 2.1.3 / 2.3.0 | 57.9 / 57.9 | 97% |
| A | XNNPACK 1.4.0 | 58.6 | 98% |
| D (no INT8 BATCH_MATMUL) | built-in, 2.3.0 | 59.1 | 100% |
| D | XNNPACK 2.1.2 / 2.3.0 | 60.7 / 60.7 | 103% |

- **Prediction 1 failed.** 81% is far above the 50% line. The 4-image trial (43%) overstated it, as the OWL-ViT trial had.
- **Predictions 2 and 3 held.**
- What can be said: on three of three detectors the faulty releases lose accuracy with no error (11.3 AP here, 9.6 AP against the corrected release). Collapse is shown on YOLO-World only.
- By the plan, no phone runs follow.

## Result of part 3 (2026-12-26): ONNX Runtime is clean; OpenVINO loses about 13% in every release
Kaggle job complete, 100 images, COCO AP. File O1 (convolution, MatMul, Gemm in INT8) was picked. Yardstick: 58.35 (same file, ONNX Runtime 1.26.0, optimisations off). Float in ONNX Runtime: 61.0. Summary: `results/edgeovd/p1-engine-gate/rfdetr_onnx_openvino_summary.json`.

| Engine | Releases | AP | Share of yardstick | By the rule |
|---|---|---|---|---|
| ONNX Runtime | 16 of 16, 1.17.3 to 1.32.0 | 57.7 to 58.3 | 99 to 100% | neither |
| OpenVINO | 8 of 9, 2024.1 to 2026.5.1 | 50.4 to 51.5 | 86 to 88% | **loss** |
| OpenVINO | 2024.6.0 | load error (INT8 needs VNNI) | | refused |

- No collapse, and no release that is much worse than its neighbours. The fault pattern of LiteRT (good, broken, good again) does not recur here.
- Outputs change between releases in both engines (5 different outputs over 16 ONNX Runtime releases), with at most 0.7 AP between them.
- The OpenVINO loss has no known cause yet. The float model was not run in OpenVINO, so it is not shown that INT8 is to blame.

### Follow-up check of the OpenVINO loss (written before its run; exploratory)
Same images and yardstick method, one Kaggle CPU job. The message above says the machine has no VNNI instructions, and OpenVINO's INT8 path may then overflow 16-bit sums. If so, 7-bit weights avoid it.
| Run | Expected if overflow is the cause |
|---|---|
| float model in OpenVINO 2024.1.0 and 2026.5.1 | at least 98% of float in ONNX Runtime |
| O1 again in both | about 86 to 88% (or near 100% if this machine has VNNI) |
| O1 made with 7-bit weights (`reduce_range`), in both | at least 95% of its own yardstick |

All three: overflow is the likely cause. Float also low: the loss is not about INT8. 7-bit also low: cause unknown, and reported so. The processor type is recorded.

Prior knowledge, read before the run: OpenVINO and ONNX Runtime both document this overflow on x86 without VNNI and advise 7-bit weights ([OpenVINO](https://docs.openvino.ai/2023.3/pot_saturation_issue.html), [ONNX Runtime](https://onnxruntime.ai/docs/how-to/quantization.html)). OpenVINO also has a pull request on it dated 2026-10-20 ([39028](https://github.com/openvinotoolkit/openvino/pull/39028)). If the check confirms the cause, this is a known hardware limit and not a new finding. It would still be a second case of the same file losing accuracy silently because of where it runs.

### Result of the follow-up check (2026-12-26): INT8 is to blame, overflow is not shown
Processor: Intel Xeon 2.20 GHz with AVX2 only, no VNNI. Summary: `results/edgeovd/p1-engine-gate/openvino_cause_summary.json`.

| File | Yardstick (ONNX Runtime, optimisations off) | OpenVINO 2024.1.0 | OpenVINO 2026.5.1 |
|---|---|---|---|
| float | 61.0 | 61.0 (100%) | 61.0 (100%) |
| O1, 8-bit weights | 58.35 | 51.5 (88%) | 50.5 (87%) |
| 7-bit weights | 56.65 | **45.8 (81%)** | **45.3 (80%)** |

The third expectation failed: 7-bit weights make the loss larger. So the documented overflow does not explain it, and by the rule the cause is unknown.

### Second follow-up: which operation (written before its run; exploratory)
1. **One-operation models.** One quantised MatMul, OpenVINO 2024.1.0 and 2026.5.1 against ONNX Runtime with optimisations off. Second matrix computed or constant; zero points of either matrix zero or not; values small (within 40 steps of the zero point) or full range; 3 draws each. Wrong means a mean error above 2 output steps.
2. **Parts of RF-DETR S in INT8:** convolutions only; MatMul and Gemm with constant weights only; MatMul of two computed matrices only. Each with its own yardstick, OpenVINO 2026.5.1, 100 images. A part is the source if it alone loses at least half of the 7.9 AP that O1 loses.
3. O1 with OpenVINO's low-precision rewriting switched off, if the release accepts the setting. If accuracy returns, the fault is in the engine's INT8 path and not in how it reads the file.

### Result of the second follow-up (2026-12-26): the convolutions, inside OpenVINO's INT8 path
Summary: `results/edgeovd/p1-engine-gate/openvino_operation_summary.json`.

| INT8 part | Nodes | Yardstick | OpenVINO 2026.5.1 | Loss |
|---|---|---|---|---|
| all (O1) | 152 | 58.35 | 50.5 | 7.9 |
| **convolutions only** | 9 | 60.9 | 53.9 | **7.0** |
| MatMul and Gemm, constant weights | 113 | 59.3 | 59.7 | -0.4 |
| MatMul, two computed matrices | 30 | 60.7 | 60.6 | 0.0 |
| O1, low-precision rewriting off, 2024.1.0 / 2026.5.1 | 152 | 58.35 | 57.8 / 58.6 | 0.6 / -0.2 |

- By the rule the convolutions are the source, and the fault is in the engine's INT8 path, not in how it reads the file. The operation that fails in LiteRT is fine here.
- The one-operation models did not run: my script left out an output shape.
- **Already public:** [OpenVINO issue 38972](https://github.com/openvinotoolkit/openvino/issues/38972) (2026-10-19, open) reports a quantised YOLOv12 that detects nothing, and an open pull request (39028) blames overflow in INT8 convolutions on AVX2 without VNNI. So the fault is not ours to claim. Our 7-bit result does not fit overflow alone.

### Last diagnosis run (written before it; exploratory)
One-operation MatMul models as planned, plus one-operation convolutions: kernel 1x1, 3x3 and 16x16; weights full range, 7-bit or 6-bit; activation zero point 0 or 9; bias or none; 3 draws. Then each of the nine RF-DETR convolutions in INT8 alone, against its own yardstick. No further diagnosis after this, whatever it shows.

### Result of the last diagnosis run (2026-12-26): overflow is real, but does not explain the detector's loss
Summary: `results/edgeovd/p1-engine-gate/openvino_convolution_summary.json`. AVX2 machine without VNNI. OpenVINO 2024.1.0 and 2026.5.1 give the same errors on every one-operation model.

| One-operation models (3 draws per group) | Groups wrong | Mean error, output steps |
|---|---|---|
| Convolution, full-range weights | 12 of 12 | 2.0 to 5.1 |
| Convolution, 7-bit or 6-bit weights | 0 of 24 | 0.0 |
| MatMul, full range, second zero point 0 | 3 of 4 | 2.7 to 4.8 |
| MatMul, full range, second zero point not 0 | 0 of 4 | 0.0 |
| MatMul, small values | 0 of 8 | 0.0 |

This is the documented overflow: it needs large weights and disappears with 7 bits. Random full-range values are a hard case, not typical weights.

**Each RF-DETR convolution in INT8 alone:** eight of nine lose at most 0.4 AP. The ninth, a 1x1 convolution at the end of the projector (640 to 256 channels), goes from 61.2 to **53.1**, which is the whole loss.

- Overflow in this one layer would be the natural reading, but the file with 7-bit weights loses even more (10.8 to 11.4 AP). So for the detector the cause inside that layer stays **unexplained**.
- Diagnosis ends here, as fixed beforehand.

## What the three parts add up to
| Objection | Before | Now |
|---|---|---|
| One bug in one engine | open | Weaker. A second engine loses 7 to 8 AP silently on the same kind of file. It is not a release regression, it concerns x86 without VNNI and not phones, and a similar fault is already public (issue 38972) |
| Severe on one detector only | open | Stays. Loss on three of three detectors (kept: under a quarter, 58%, 81%), collapse on YOLO-World only |
| Loss limit untested on broken releases | open | Tested. Right on every pair with 100 images, but the fixed rule was missed at 20 images. Adds something over a label-free check only where harmless updates also move many boxes (OWL-ViT, one good and one bad case) |
| Share of apps on 2.0.2 to 2.1.2 | unknown | unknown |

Scores (own judgement, 1 to 10): novelty 5 (unchanged), impact 6 (unchanged). The evidence is broader and the claims are narrower.

**Not tested:** the loss limit on RF-DETR and on OpenVINO; OpenVINO on a VNNI machine; any other INT8 recipe in OpenVINO.
