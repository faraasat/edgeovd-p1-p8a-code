#!/usr/bin/env bash
# One-command Samsung Remote Test Lab (RTL) phone run for the P1 phone check. Prepared 2026-12-19, NOT RUN.
# Usage:  bash run_samsung.sh --check     # Mac-only preflight, no phone, run BEFORE reserving (costs no reservation minutes)
#         bash run_samsung.sh             # smoke test (<=2 min), then push, run 4 models, pull, wipe
# Env:    SERIAL=<adb serial> (only if several devices)  N=100 (images)  RESERVATION_MIN=30  THREADS=4  XNN=true
#         STORE=~/research-store/edgeovd/p1_phone  ADB=~/Library/Android/sdk/platform-tools/adb  MODELS="label1 label2" (subset)
# Bundle (built by the Colab notebook + get_benchmark_model.sh on the Mac BEFORE reserving): $STORE/bundle/
#   benchmark_model  benchmark_model.sha256  meta.json  SHA256SUMS  models/*.tflite  images/<12-digit id>.bin (float32 1x640x640x3)
# Nothing is downloaded or uploaded to the internet by this script; it only talks to the phone through adb.
set -uo pipefail
ADB="${ADB:-$HOME/Library/Android/sdk/platform-tools/adb}"
STORE="${STORE:-$HOME/research-store/edgeovd/p1_phone}"
BUNDLE="$STORE/bundle"; N="${N:-100}"; THREADS="${THREADS:-4}"; XNN="${XNN:-true}"; RESERVATION_MIN="${RESERVATION_MIN:-30}"
PH=/data/local/tmp/p1   # phone work dir (only ever removed by the literal path below)
BM_SIZE=7170632; BM_MD5=e032b174d1443c3acb6648bf7bdb5822   # official nightly android_aarch64_benchmark_model (bucket headers read 2026-12-18)
T0=$SECONDS; CHECK_ONLY=0; [ "${1:-}" = "--check" ] && CHECK_ONLY=1
say() { printf '[%4ss] %s\n' $((SECONDS-T0)) "$*"; }
die() { say "ABORT: $*"; exit 1; }

# ---------- Mac-side preflight (no phone) ----------
[ -x "$ADB" ] || die "adb not found at $ADB"
command -v python3 >/dev/null || die "python3 missing"
[ -d "$BUNDLE" ] || die "bundle missing: $BUNDLE (run the Colab notebook, unzip into it)"
for f in benchmark_model benchmark_model.sha256 meta.json SHA256SUMS; do [ -f "$BUNDLE/$f" ] || die "missing $BUNDLE/$f"; done
sz=$(wc -c < "$BUNDLE/benchmark_model" | tr -d ' '); [ "$sz" = "$BM_SIZE" ] || die "benchmark_model size $sz != $BM_SIZE (wrong or partial file)"
[ "$(md5 -q "$BUNDLE/benchmark_model")" = "$BM_MD5" ] || die "benchmark_model md5 differs from the official bucket md5 $BM_MD5"
( cd "$BUNDLE" && shasum -a 256 -c benchmark_model.sha256 >/dev/null ) || die "benchmark_model sha256 file does not match"
( cd "$BUNDLE" && shasum -a 256 -c SHA256SUMS >/dev/null ) || die "SHA256SUMS check failed (models/images corrupted or incomplete)"
MODELS_FILE="$STORE/.models.$$"
python3 - "$BUNDLE/meta.json" "$N" > "$MODELS_FILE" <<'PY' || die "meta.json unreadable, file missing, or fewer than N images"
import json, sys, os
m = json.load(open(sys.argv[1])); n = int(sys.argv[2]); assert len(m["images"]) >= n, "meta has %d images" % len(m["images"])
b = os.path.dirname(sys.argv[1])
for x in m["models"]:
    assert os.path.exists(os.path.join(b, "models", x["file"])), x["file"]
    print("|".join([x["label"], x["file"], x["input"], str(x["out_bytes"])]))
for i in m["images"][:n]:
    assert os.path.exists(os.path.join(b, "images", "%012d.bin" % i)), i
PY
trap 'rm -f "$MODELS_FILE"' EXIT
NM=$(wc -l < "$MODELS_FILE" | tr -d ' '); [ "$NM" = 4 ] || say "WARNING: meta lists $NM models (expected 4)"
OUTB=$(head -1 "$MODELS_FILE" | cut -d'|' -f4)
need_mac_mb=$(( NM * N * OUTB / 1048576 + 500 )); free_mac_mb=$(df -m "$STORE" | awk 'NR==2{print $4}')
[ "$free_mac_mb" -ge "$need_mac_mb" ] || die "Mac free ${free_mac_mb} MB < needed ${need_mac_mb} MB for raw outputs"
say "Mac preflight OK: $NM models, $N images, binary verified, Mac free ${free_mac_mb} MB (need ${need_mac_mb})"
if [ $CHECK_ONLY = 1 ]; then say "--check done. Safe to reserve the phone now."; exit 0; fi

# ---------- device selection ----------
"$ADB" start-server >/dev/null 2>&1
if [ -z "${SERIAL:-}" ]; then
  DEVS=$("$ADB" devices | awk 'NR>1 && $2=="device"{print $1}'); ND=$(printf '%s\n' "$DEVS" | grep -c .)
  [ "$ND" = 1 ] || die "need exactly 1 device in state 'device' in 'adb devices' (found $ND). Is rdb connected and the RSA dialog accepted? Set SERIAL= to choose."
  SERIAL=$DEVS
fi
A() { "$ADB" -s "$SERIAL" "$@"; }
S() { A shell "$@" | tr -d '\r'; }
OUT="$STORE/$(printf '%s' "$SERIAL" | tr ':/' '__')"; mkdir -p "$OUT"
wipe() { say "wiping phone files"; A shell "rm -rf /data/local/tmp/p1" >/dev/null 2>&1; }
trap 'wipe; rm -f "$MODELS_FILE"' EXIT

# ---------- 2-minute smoke test (aborts on first failure) ----------
say "SMOKE: device $SERIAL"
ABI=$(S getprop ro.product.cpu.abi); [ "$ABI" = arm64-v8a ] || die "ABI is '$ABI', need arm64-v8a"
{ echo "serial=$SERIAL"; for p in ro.product.manufacturer ro.product.model ro.build.version.release ro.build.version.sdk ro.soc.manufacturer ro.soc.model ro.board.platform ro.hardware ro.build.fingerprint; do echo "$p=$(S getprop $p)"; done; } | tee "$OUT/device_props.txt"
S "mkdir -p $PH/models $PH/images && echo ok" | grep -q ok || die "cannot create $PH (not writable)"
FREE_MB=$(S "df -k /data/local/tmp" | awk 'END{print int($4/1024)}'); need_ph=$(( N*5 + 600 + 2300 + 200 )); say "phone free ${FREE_MB} MB, need about ${need_ph} MB"
[ "$FREE_MB" -ge "$need_ph" ] || die "not enough free phone storage"
A push "$BUNDLE/benchmark_model" $PH/benchmark_model >/dev/null || die "push benchmark_model failed"
S "chmod 755 $PH/benchmark_model"
S "$PH/benchmark_model --help 2>&1" | grep -qi "graph" || die "benchmark_model --help did not run (exec blocked or wrong ABI)"
say "benchmark_model executes"
IFS='|' read -r L0 F0 IN0 OB0 < <(head -1 "$MODELS_FILE")
ID0=$(python3 -c "import json;print('%012d'%json.load(open('$BUNDLE/meta.json'))['images'][0])")
A push "$BUNDLE/models/$F0" $PH/models/ >/dev/null && A push "$BUNDLE/images/$ID0.bin" $PH/images/ >/dev/null || die "smoke push failed"
S "$PH/benchmark_model --graph=$PH/models/$F0 --num_runs=1 --warmup_runs=0 --min_secs=0 --warmup_min_secs=0 --num_threads=$THREADS --use_xnnpack=$XNN --input_layer=$IN0 --input_layer_shape=1,640,640,3 --input_layer_value_files=$IN0:$PH/images/$ID0.bin --output_filepath=$PH/smoke.bin 2>&1" | tail -4
GOT=$(S "wc -c < $PH/smoke.bin" | tr -d ' '); [ "$GOT" = "$OB0" ] || die "smoke output $GOT bytes, expected $OB0 (model/IO mismatch or exec failed)"
S "rm -f $PH/smoke.bin $PH/images/$ID0.bin"
[ $((SECONDS-T0)) -le 150 ] || say "WARNING: smoke took $((SECONDS-T0)) s (>2 min): slow link, consider N=50"
say "SMOKE PASSED"

# ---------- device-side runner and images ----------
cat > "$STORE/.run_model.sh" <<'DEV'
#!/system/bin/sh
# usage: run_model.sh LABEL MODELFILE INPUTNAME THREADS XNN
P=/data/local/tmp/p1
mkdir -p $P/out_$1
for f in $P/images/*.bin; do
  b=${f##*/}; id=${b%.bin}
  $P/benchmark_model --graph=$P/models/$2 --num_runs=1 --warmup_runs=0 --min_secs=0 --warmup_min_secs=0 --num_threads=$4 --use_xnnpack=$5 --input_layer=$3 --input_layer_shape=1,640,640,3 --input_layer_value_files=$3:$f --output_filepath=$P/out_$1/$id.bin > $P/out_$1/$id.log 2>&1
done
touch $P/$1.done
DEV
A push "$STORE/.run_model.sh" $PH/run_model.sh >/dev/null || die "push runner failed"
say "pushing $N images"
python3 -c "import json;[print('$BUNDLE/images/%012d.bin'%i) for i in json.load(open('$BUNDLE/meta.json'))['images'][:$N]]" > "$STORE/.imglist.$$"
# shellcheck disable=SC2046
A push $(cat "$STORE/.imglist.$$") $PH/images/ >/dev/null || die "image push failed"
[ "$(S "ls $PH/images | wc -l" | tr -d ' ')" = "$N" ] || die "phone has wrong image count"
say "push done"

# ---------- run models (pull of model k overlaps run of model k+1) ----------
PULL_PIDS=""
pull_bg() { # label: pull the finished output dir, then free the phone space
  ( A pull "$PH/out_$1" "$OUT/" >/dev/null 2>&1; mv "$OUT/out_$1" "$OUT/$1" 2>/dev/null; A shell "rm -rf /data/local/tmp/p1/out_$1" ) &
  PULL_PIDS="$PULL_PIDS $!"
}
PREV=""; PER_MODEL=0; DONE_LIST=""
while IFS='|' read -r LABEL FILE INP OB; do
  if [ -n "${MODELS:-}" ] && ! printf ' %s ' "$MODELS" | grep -q " $LABEL "; then continue; fi
  elapsed=$(( (SECONDS-T0)/60 )); remain=$(( RESERVATION_MIN - elapsed - 2 ))
  if [ "$PER_MODEL" -gt 0 ] && [ "$remain" -lt "$PER_MODEL" ]; then say "STOP: ${remain} min left < ${PER_MODEL} min per model; skipping $LABEL and later"; break; fi
  A push "$BUNDLE/models/$FILE" $PH/models/ >/dev/null || { say "push $FILE failed; skipping"; continue; }
  TM=$SECONDS; say "RUN $LABEL"
  A shell "nohup sh $PH/run_model.sh $LABEL $FILE $INP $THREADS $XNN >/dev/null 2>&1 &" >/dev/null
  if [ -n "$PREV" ]; then pull_bg "$PREV"; fi
  while [ "$(S "ls $PH/$LABEL.done 2>/dev/null | wc -l" | tr -d ' ')" != 1 ]; do
    sleep 10; c=$(S "ls $PH/out_$LABEL/*.bin 2>/dev/null | wc -l" | tr -d ' '); printf '\r  %s: %s/%s images' "$LABEL" "$c" "$N"
    if [ $((SECONDS-T0)) -gt $((RESERVATION_MIN*60+600)) ]; then say "hard time limit hit"; break 2; fi
  done; echo
  PER_MODEL=$(( (SECONDS-TM)/60 + 1 )); PREV="$LABEL"; DONE_LIST="$DONE_LIST $LABEL"; say "$LABEL done in $((SECONDS-TM)) s"
done < "$MODELS_FILE"
if [ -n "$PREV" ]; then pull_bg "$PREV"; fi
say "waiting for pulls"; for p in $PULL_PIDS; do wait "$p"; done

# ---------- verify pulled files, latency lists ----------
for L in $DONE_LIST; do
  OBL=$(grep "^$L|" "$MODELS_FILE" | cut -d'|' -f4); ok=0; bad=0
  for f in "$OUT/$L"/*.bin; do [ -f "$f" ] || continue; if [ "$(wc -c < "$f" | tr -d ' ')" = "$OBL" ]; then ok=$((ok+1)); else bad=$((bad+1)); fi; done
  grep -h "Inference (avg)" "$OUT/$L"/*.log 2>/dev/null | sed 's/.*Inference (avg): *//' > "$OUT/$L.latency_us.txt"
  say "$L: $ok good outputs, $bad bad/short, $(wc -l < "$OUT/$L.latency_us.txt" | tr -d ' ') latency lines"
done
cp "$BUNDLE/meta.json" "$BUNDLE/SHA256SUMS" "$BUNDLE/benchmark_model.sha256" "$OUT/" 2>/dev/null
echo "N=$N threads=$THREADS xnnpack=$XNN models=$DONE_LIST elapsed_s=$((SECONDS-T0))" > "$OUT/run_info.txt"
rm -f "$STORE/.run_model.sh" "$STORE/.imglist.$$"
say "outputs in $OUT ; phone files wiped on exit. Next: ap_from_outputs.py (Mac) or notebook cell 7 (Colab)."
