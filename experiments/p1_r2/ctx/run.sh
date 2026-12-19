#!/bin/bash
# P1 R2: cap-lifted decoding control. Inputs in /gcs/p1r2/in (lvis_v1_val.json); outputs in /gcs/p1r2/out.
set -euo pipefail
IN=/gcs/p1r2/in; OUT=/gcs/p1r2/out; W=/tmp/w; mkdir -p $W $OUT
export PYTHONPATH=/app/src:/app
python3 /app/prep.py $IN/lvis_v1_val.json $W/imgs $W/meta
cp $W/meta/*.json $OUT/
if [ ! -f $OUT/emb.npz ]; then python3 /app/prompt_capture.py embed $IN/lvis_v1_val.json $W/emb && cp $W/emb/emb.npz $W/emb/emb_check.json $OUT/; fi
for CAP in 1000 10000; do
  for CFG in v80 v1203 v320_d0; do
    python3 /app/vocab_capture.py $CFG /app/sets.json $W/meta/img_order.json $W/imgs $OUT/emb.npz $OUT/dets_cap$CAP --lo=0 --hi=2000 --threads=8 --maxdet=$CAP
  done
done
for CAP in 1000 10000; do
  python3 /app/vocab_analyze.py $IN/lvis_v1_val.json $W/meta/img_order.json /app/sets.json $OUT/dets_cap$CAP $OUT/analysis_cap$CAP --boot=1000
done
echo DONE
