#!/usr/bin/env bash
# Colab (CPU runtime) setup for regen_run.py. Colab is Python 3.13; onnxsim has no cp313 wheel and onnx2tf needs >=3.12,
# so a standalone Python 3.12 venv is made with uv. Versions pinned to the ones recorded in results/ovd_int8_v6_calsize_runs.json.
# Packages NOT recorded in the stored runs (onnx, onnxsim, onnxruntime, tf_keras, onnx_graphsurgeon, sng4onnx, torchvision) float: see RUNBOOK.md.
set -euo pipefail
WORK=${WORK:-/content/p1regen}; mkdir -p "$WORK"/{input/coco/annotations,input/coco/val2017,input/coco/train2017,temp,working,out}
pip -q install uv
uv venv --python 3.12 "$WORK/venv"
PY="$WORK/venv/bin/python"
uv pip install --python "$PY" tensorflow==2.20.0 ai-edge-litert==2.1.2 ultralytics==8.4.191 onnx2tf==2.6.9 numpy==2.2.6 lvis==0.5.3 \
  onnx onnxsim onnxruntime tf_keras onnx_graphsurgeon sng4onnx pillow "git+https://github.com/ultralytics/CLIP.git"
uv pip install --python "$PY" torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
# placeholder: the template only uses this file's location to find the COCO root
: > "$WORK/input/coco/annotations/instances_val2017.json"
# val2017 (about 1 GB): the template derives the first-1000 LVIS-minival ids from the val images present, so the full set is needed
cd "$WORK/input/coco" && curl -sL -O http://images.cocodataset.org/zips/val2017.zip && unzip -q -o val2017.zip && rm val2017.zip
"$PY" -c "import tensorflow as t, ai_edge_litert, ultralytics, torch, onnx2tf, numpy; print(t.__version__, ultralytics.__version__, torch.__version__, numpy.__version__)"
