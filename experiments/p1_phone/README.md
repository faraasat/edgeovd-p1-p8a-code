# P1 phone check on Samsung Remote Test Lab (prepared 2026-12-19; nothing run, nothing downloaded)

Goal: run the 4 INT8 YOLO-World files (bad s7, good s0, bad s9, MER s7) on one Samsung phone via adb, pull raw outputs, compute LVIS AP on 100 images, compare with the x86 baseline.
Files: `run_samsung.sh` (one command, has `--check`), `get_benchmark_model.sh`, `p1_phone_colab.ipynb`, `ap_from_outputs.py`, `regen/` (model regeneration), `testlab/` (Firebase fallback).

## benchmark_model (official, arm64, classic TFLite Interpreter build; same tool and flags as the TECNO run)
- URL: https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model (linked from https://ai.google.dev/edge/litert/models/measurement). Do not use the newer `litert/binaries/.../android_arm64/benchmark_model` (CompiledModel API, different flags).
- Bucket metadata (headers only, read 2026-12-18): 7,170,632 bytes, md5 e032b174d1443c3acb6648bf7bdb5822, generation 1738915191063979, last modified 2025-02-07. Google gives md5/crc32c, no sha256: the script checks size+md5, then pins the sha256 it computes in `bundle/benchmark_model.sha256` (record it in results/edgeovd/MANIFEST.tsv). "latest" is rolling: a mismatch means stop.

## Checklist (reserve ONLY after step 4 passes)
| # | Step | Where | Budget |
|---|------|-------|--------|
| 1 | Colab (CPU): run `p1_phone_colab.ipynb` cells 1-6 (sign in and login code by you); unzip the downloaded bundle into `~/research-store/edgeovd/p1_phone/bundle/` | Colab + Mac | 2-6 h, no phone needed |
| 2 | Approve the 7.2 MB download, then `bash experiments/p1_phone/get_benchmark_model.sh` | Mac | 1 min |
| 3 | `bash experiments/p1_phone/run_samsung.sh --check` (verifies binary, models, images, Mac disk >= 8 GB; no phone) | Mac | 1 min |
| 4 | Reserve a Samsung phone, minimum 30 min (60 min recommended for N=100), download the rdb zip beforehand; start rdb, press Connect in the web client, accept the RSA dialog; `~/Library/Android/sdk/platform-tools/adb devices` must show 1 device | RTL | up to 5 min of the reservation |
| 5 | `RESERVATION_MIN=30 N=50 bash experiments/p1_phone/run_samsung.sh` (30 min: N=50; 60 min: `RESERVATION_MIN=60 N=100`). Smoke 2 min -> push models+images 3-6 min (link dependent) -> 4 models x N x about 2 s (5-17 min, pulls overlap) -> pull tail 2-5 min -> wipe 1 min. It stops starting new models when time is short, wipes the phone on exit | RTL | 20-28 min |
| 6 | Release the phone. On the Mac: `python3 experiments/p1_phone/ap_from_outputs.py --bundle ~/research-store/edgeovd/p1_phone/bundle --params .../bundle/params.pt --common .../bundle/common.py --lvis .../bundle/lvis_v1_val.json --phone ~/research-store/edgeovd/p1_phone/<serial> --out .../<serial>/ap_summary.json`, compare with `bundle/x86_baseline.json` (notebook cell 7 does it on Colab/Drive) | Mac | 10 min |

Notes: raw outputs are 19.4 MB each (N=100: 7.7 GB on the Mac, deleted from the phone after each pull). N must equal the baseline image count for a like-for-like AP (the baseline covers 100; with N=50 compare on the first 50, or rerun the baseline cell). Smoke failure messages name the cause (exec blocked, wrong ABI, storage, output size). Never upload anything else to the RTL phone; the models are the only closed-ish files, already approved for RTL (p1-phone-check-approvals).
Known unverified: whether RTL allows exec from /data/local/tmp (the smoke test finds out in under 2 min); regenerated models take ONE input (text is applied in the float tail), unlike the TECNO two-input file; the notebook and run script were not executed.
