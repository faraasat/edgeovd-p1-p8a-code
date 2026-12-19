#!/usr/bin/env bash
# Samsung RTL run through the official TFLite benchmark APK (no pushed binary is executed). Prepared 2026-12-19.
# Usage: N=50 bash run_samsung_app.sh     (rerun with N=100 to extend; finished outputs are skipped)
#        bash run_samsung_app.sh --wipe   (remove our files from the phone)
# Env: SERIAL, N, THREADS=4, IMG_TIMEOUT=45, STORE=~/research-store/edgeovd/p1_phone
# Phone use: adb push into /data/local/tmp/p1, mkdir, ls, rm of our own files, pull, logcat, am start. Nothing else.
set -uo pipefail
ADB="${ADB:-$HOME/Library/Android/sdk/platform-tools/adb}"
STORE="${STORE:-$HOME/research-store/edgeovd/p1_phone}"; B="$STORE/bundle"
N="${N:-50}"; THREADS="${THREADS:-4}"; TMO="${IMG_TIMEOUT:-45}"; PH=/data/local/tmp/p1; DL=/sdcard/Download
OUT="${OUT:-$STORE/phone_out}"; mkdir -p "$OUT"
A() { if [ -n "${SERIAL:-}" ]; then "$ADB" -s "$SERIAL" "$@" </dev/null; else "$ADB" "$@" </dev/null; fi; }
say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
wipe() { say "wipe phone files"; A shell "rm -rf $PH" >/dev/null 2>&1; A shell "rm -f $DL/p1_*.bin $DL/smoke.bin" >/dev/null 2>&1; }
[ "${1:-}" = "--wipe" ] && { wipe; exit 0; }
wait_dev() { # never poll faster than 20 s
  until [ "$(A shell echo ok 2>/dev/null | tr -d '\r')" = ok ]; do say "adb link down, waiting"; sleep 20; done; }
MODELS=$(python3 -c "import json;m=json.load(open('$B/meta.json'));print('\n'.join('%s|%s|%s|%d'%(x['label'],x['file'],x['input'],x['out_bytes']) for x in m['models']))")
IDS=$(python3 -c "import json;print(' '.join('%012d'%i for i in json.load(open('$B/meta.json'))['images'][:$N]))")
wait_dev; A shell "mkdir -p $PH/models $PH/images" >/dev/null
have() { A shell "ls $PH/$1 2>/dev/null" | tr -d '\r' | tr ' ' '\n'; }
while IFS='|' read -r L F IN OB; do
  mkdir -p "$OUT/$L"; LAT="$OUT/$L.latency_us.txt"; touch "$LAT"
  todo=0; for id in $IDS; do [ "$(stat -f%z "$OUT/$L/$id.bin" 2>/dev/null || echo 0)" = "$OB" ] || todo=$((todo+1)); done
  [ $todo = 0 ] && { say "$L: all $N done"; continue; }
  say "$L: $todo to do"
  wait_dev; A shell "ls $PH/models/$F" >/dev/null 2>&1 || A push "$B/models/$F" $PH/models/ >/dev/null || { say "push model failed"; continue; }
  for id in $IDS; do
    f="$OUT/$L/$id.bin"; [ "$(stat -f%z "$f" 2>/dev/null || echo 0)" = "$OB" ] && continue
    for try in 1 2 3; do
      wait_dev
      A shell "ls $PH/images/$id.bin" >/dev/null 2>&1 || A push "$B/images/$id.bin" $PH/images/ >/dev/null || continue
      nm="p1_${L}_$id"; A shell "rm -f $DL/$nm.bin" >/dev/null 2>&1
      c0=$(A logcat -d -s tflite | grep -c 'Inference (avg)')
      A shell "am start -S -n org.tensorflow.lite.benchmark/.BenchmarkModelActivity --es args '--graph=$PH/models/$F --num_runs=1 --warmup_runs=0 --min_secs=0 --warmup_min_secs=0 --num_threads=$THREADS --use_xnnpack=true --input_layer=$IN --input_layer_shape=1,640,640,3 --input_layer_value_files=$IN:$PH/images/$id.bin --output_filepath=$DL/$nm.bin'" >/dev/null 2>&1
      t0=$SECONDS; ok=0
      while [ $((SECONDS-t0)) -lt "$TMO" ]; do
        sleep 2
        s=$(A shell "wc -c < $DL/$nm.bin" 2>/dev/null | tr -d '\r ')
        c1=$(A logcat -d -s tflite | grep -c 'Inference (avg)')
        if [ "$s" = "$OB" ] && [ "$c1" -gt "$c0" ]; then ok=1; break; fi
      done
      if [ $ok = 1 ]; then
        us=$(A logcat -d -s tflite | grep 'Inference (avg)' | tail -1 | sed 's/.*Inference (avg): *//')
        A pull "$DL/$nm.bin" "$f" >/dev/null 2>&1
        if [ "$(stat -f%z "$f" 2>/dev/null || echo 0)" = "$OB" ]; then echo "$id $us" >> "$LAT.ids"; echo "$us" >> "$LAT"; A shell "rm -f $DL/$nm.bin" >/dev/null 2>&1; break; fi
        rm -f "$f"
      fi
      say "$L $id try $try failed"
    done
  done
  say "$L: $(ls "$OUT/$L" | wc -l | tr -d ' ') outputs"
done <<< "$MODELS"
say "done pass N=$N"
