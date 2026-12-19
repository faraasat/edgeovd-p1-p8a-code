#!/bin/bash
# env: MODEL (yw|owl), ARGS (extra flags), TAG (output subfolder), SEEDLIST (e.g. "0 1 2"), SIZES. Input /gcs/p1r3b/in, output /gcs/p1r3b/out/$TAG
set -uo pipefail
W=/tmp/w; mkdir -p $W/in; cp /gcs/p1r3b/in/* $W/in/
if [ "$MODEL" = "owl" ]; then for i in 1 2 3 4 5 6; do python3 -c "from transformers import Owlv2ForObjectDetection as M; M.from_pretrained('google/owlv2-base-patch16-ensemble')" && break; sleep 20; done; fi
OUT=/gcs/p1r3b/out/$TAG; mkdir -p $OUT
cd /tmp
for sd in $SEEDLIST; do
  python3 /app/run_study.py $MODEL $W $OUT --sizes=${SIZES:-8,128} --seeds=$sd $ARGS 2>&1 | tee -a $OUT/log_s$sd.txt
done
echo DONE
