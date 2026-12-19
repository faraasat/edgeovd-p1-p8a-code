#!/bin/bash
# P1 R2: analysis only (captures already in /gcs/p1r2/out).
set -euo pipefail
IN=/gcs/p1r2/in; OUT=/gcs/p1r2/out
export PYTHONPATH=/app/src:/app
for CAP in 1000 10000; do
  python3 /app/vocab_analyze.py $IN/lvis_v1_val.json $OUT/img_order.json /app/sets.json $OUT/dets_cap$CAP $OUT/analysis_cap$CAP --boot=1000
done
echo DONE
