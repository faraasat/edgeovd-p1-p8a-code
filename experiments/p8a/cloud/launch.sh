#!/bin/bash
# launch.sh gen|verify|llm MINUTES    one Cloud Run job, L4, 8 vCPU, 32 GiB, about $1.42 an hour; needs PROJ, ACCT, BUCKET. The time limit is the spending limit.
set -euo pipefail
A=(--account="$ACCT" --project="$PROJ" --region=europe-west1)
gcloud beta run jobs deploy "p8a-$1" "${A[@]}" --image=docker.io/pytorch/pytorch:2.11.0-cuda12.6-cudnn9-runtime --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy --cpu=8 --memory=32Gi \
  --task-timeout="$2m" --max-retries=0 --tasks=1 --add-volume=name=out,type=cloud-storage,bucket="$BUCKET" --add-volume-mount=volume=out,mount-path=/out \
  --command=bash --args="^@^-c@export PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/tmp/hf PYTHONUNBUFFERED=1; cp /out/code/job.py /tmp/job.py && python /tmp/job.py $1" --quiet
gcloud run jobs execute "p8a-$1" "${A[@]}" --async --quiet
