#!/usr/bin/env bash
# Fetch the official arm64 TFLite benchmark_model ONCE, after the owner approves the download (7.2 MB). NOT RUN yet.
# Source: https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
# (linked from the official LiteRT page https://ai.google.dev/edge/litert/models/measurement ; classic Interpreter benchmark, supports
#  --use_xnnpack, --input_layer, --input_layer_value_files, --output_filepath as used on the TECNO run).
# Bucket metadata read 2026-12-18 (headers only): size 7170632, md5 e032b174d1443c3acb6648bf7bdb5822 (= base64 4DKxdNFEPDrLZki/e9tYIg==),
# generation 1738915191063979, last-modified 2025-02-07. Google publishes md5/crc32c only, NO sha256, so:
#   1. size + md5 are checked against the bucket values above (integrity of the transfer),
#   2. sha256 is computed here and written to benchmark_model.sha256 (pinned for all later runs; record it in results/edgeovd/MANIFEST.tsv).
# "latest" is a rolling object: if the size/md5 differ, STOP, do not use it; re-read the bucket metadata and re-pin deliberately.
set -euo pipefail
STORE="${STORE:-$HOME/research-store/edgeovd/p1_phone}"; B="$STORE/bundle"; mkdir -p "$B"
URL=https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
curl -fL --retry 3 -o "$B/benchmark_model.part" "$URL"
sz=$(wc -c < "$B/benchmark_model.part" | tr -d ' ')
[ "$sz" = 7170632 ] && [ "$(md5 -q "$B/benchmark_model.part")" = e032b174d1443c3acb6648bf7bdb5822 ] || { echo "size/md5 mismatch: not using it"; exit 1; }
mv "$B/benchmark_model.part" "$B/benchmark_model"
( cd "$B" && shasum -a 256 benchmark_model > benchmark_model.sha256 && cat benchmark_model.sha256 )
