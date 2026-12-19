# Regenerate the four INT8 files for the P1 phone check (prepared 2026-12-18; NOTHING RUN)

Files (YOLO-World S v2, 1203 LVIS prompts, cut graph, full-INT8 PTQ, n=128 LVIS-train calibration images from configs/ovd_int8_v6_calsize_draws.json):
1. minmax seed 7 (bad draw), 2. minmax seed 9 (bad draw), 3. minmax seed 0 (good draw), 4. MER (mean of per-image extremes) seed 7.

## How the originals were made
Kaggle CPU kernels (Xeon 2.2 GHz): ultralytics YOLOWorld `yolov8s-worldv2.pt` -> `set_classes(1203 LVIS names)` -> fuse -> ONNX opset 13 (cut graph: raw box and embedding maps, float head outside) -> onnxsim -> onnx2tf `-tb tf_converter` -> `tf.lite.TFLiteConverter` DEFAULT optimisation + representative dataset (128 letterboxed 640 images, /255 float) with TFLITE_BUILTINS_INT8 + TFLITE_BUILTINS. That is the min/max file (calsize template, notebooks/kaggle/ovd_int8_v6_calsize/template_run.py). MER = same calibrate-only flatbuffer, per-tensor range replaced by the mean over images of per-image min and max, then the converter's own `mlir_quantize` (notebooks/kaggle/ovd_int8_v6_range/template_range.py, `per_image_stats` / `requant`). Recorded versions (calsize runs): tensorflow 2.20.0, ai-edge-litert 2.1.2, ultralytics 8.4.191, torch 2.11.0+cpu, onnx2tf 2.6.9, numpy 2.2.6, lvis 0.5.3.
`regen_run.py` is that range template with only path rewrites and 4 marked patches (see make_colab_script.py): no pip, histogram pass skipped, keep the .tflite files, std-convert sha1 recorded.

## Good seed: 0
Stored minmax n=128 AP (first-1000, REF, x100), seeds 0-9: 26.83, 26.53, 26.95, 26.38, 27.17, 26.61, 26.29, **21.83**, 27.21, **22.54** (calvar + calsize summaries). Typical draws: 26.29-27.21 (median 26.78); bad: 21.83 (s7), 22.54 (s9); gap about 4.3-5.0 AP. Seed 0 is the draw closest to the median (26.83), not the max (s8 27.21), so "good" means typical, not cherry-picked; it also has the most corroboration (held-out re-conversion, MER intervention alpha 1.0 = 29.01 on it). Any of the 8 typical seeds would give the same sign; the choice is a judgement, not a result.

## Where: Colab free CPU (recommended), no Kaggle needed
- Needs: Colab CPU runtime (2 vCPU, 12 GB), internet (COCO val2017 1 GB, 384 train jpgs, LVIS val json, YOLO-World weights, CLIP from GitHub). Nothing private is uploaded. Colab is Python 3.13: tensorflow 2.20.0 and torch 2.11.0 have cp313 wheels, but onnxsim has none (cp311/312/314 only) and onnx2tf needs >=3.12, so setup builds a Python 3.12 venv with uv. Untested.
- Kaggle also works (templates are native there, 4 vCPU, about 4x faster) but the Kaggle MCP is unauthenticated: the owner must authorise the Kaggle MCP (OAuth), or paste the generated script into a Kaggle notebook by hand with datasets awsaf49/coco-2017-dataset and alexanderyyy/lvis-v1-valid attached (and change the work path). Use it if Colab times out.
- Time (estimated from Kaggle logs; 2 vCPU is slower): per draw stats + convert 10-40 min, AP check 1000 images (OPT) 30-60 min per file; four files about 3-5 h with the AP check, 1-1.5 h with `--no-eval`. Keep the tab open; run one draw at a time if the session drops (edit PLAN in make_colab_script.py).

## Steps (owner, Colab CPU notebook; shell cells start with `!`)
1. Put the repo files in /content/repo keeping the layout: experiments/p1_phone/regen/, configs/ovd_int8_v6_calsize_draws.json, notebooks/kaggle/ovd_int8_v6_range/template_range.py (upload, or git clone if reachable).
2. `bash colab_setup.sh` (5-15 min), then `/content/p1regen/venv/bin/python fetch_calib.py /content/p1regen`.
3. `python3 make_colab_script.py --work /content/p1regen` (add `--no-eval` to only convert and compare sha1).
4. `cd /content/p1regen && venv/bin/python /content/repo/experiments/p1_phone/regen/regen_run.py 2>&1 | tee run.log`
5. `python3 verify_regen.py /content/p1regen/working/out` prints PASS/FAIL per file, sha256 and MANIFEST rows (with `--no-eval` the AP part will read FAIL; judge by control and sha1 instead). Download `working/out/final/` to the Mac at ~/research-store/edgeovd/p1_phone/ and append the rows to results/edgeovd/MANIFEST.tsv. Do not commit the .tflite files.

## Reproduction check (verify_regen.py)
- In-run control: min/max requantisation scales equal the standard convert; per-image extremes reproduce the converter's min/max (must be true).
- AP on first-1000 images, OPT kernel, vs stored: s7 minmax 21.50, s9 minmax 22.88, mer s7 28.94 (OPT, same kernel); s0 minmax 26.83 is REF (its OPT value was not kept). Tolerance 0.5 AP = the pre-registered OPT-vs-REF caveat bar (observed mean |diff| 0.22). Same kernel on another CPU normally agrees to about 0.05.
- sha1 of the std-convert file vs the stored tflite_sha1 (s7, s9, s0): equality is possible only with identical package versions; reported, not required.
- sha256 of each output, for the phone-run record.

## Not verified / risks
- Nothing was run; the Colab Python 3.12 venv and pins are untested. Unrecorded (floating) versions: onnx, onnxsim, onnxruntime, tf_keras, onnx_graphsurgeon, sng4onnx, torchvision, CLIP, and the yolov8s-worldv2.pt weight hash. A different onnx/onnxsim could change the graph slightly; the AP check is the guard.
- Per-draw OPT AP for seed 0 and per-draw MER REF values are not on disk (raw Kaggle reports not in the repo); the s0 check compares OPT with stored REF.
- Original Kaggle outputs may still exist online (not checked): calsize kernels keep no .tflite in the repo copy; range kernels did not save .tflite.
- The shipped min/max file is the std-convert output; AP is measured on the requant copy (scales proven equal by the control), not on the std file itself.
- PIL version and CPU may shift APs by a few hundredths.
