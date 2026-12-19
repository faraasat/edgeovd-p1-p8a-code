#!/bin/bash
# P8-null A generality study. Bucket mounted at /gcs/p8a (in: lvis_v1_val.json; cap/: pools; res/: scores).
# STAGE env: capture (GPU) | eval (CPU)
set -euo pipefail
export PYTHONPATH=/app/src
B=/gcs/p8a; mkdir -p $B/cap $B/res
cd /app/p8a
if [ "${STAGE:-capture}" = "capture" ]; then
  python3 capture.py meta $B/in/lvis_v1_val.json $B/cap
  for M in ${MODELS:-yw owl}; do python3 capture.py run $B/in/lvis_v1_val.json $B/cap $M --sets=${SETS:-t0,tune2,confirm} --shard=250 ${EXTRA:-}; done
else
  python3 evaluate.py $B/in/lvis_v1_val.json $B/cap $B/res --boot=200 --procs=${PROCS:-6}
fi
echo DONE
