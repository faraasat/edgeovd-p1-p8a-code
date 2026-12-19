#!/usr/bin/env bash
# RUNBOOK (do not run blindly; each step is a manual decision). Set GCLOUD_CONFIG, PROJ and BUCKET to your own
# gcloud configuration, Google Cloud project and results bucket before use.
# 0. Check:  gcloud config configurations list ; gcloud config get account   (confirm it is the account you intend)
export CLOUDSDK_ACTIVE_CONFIG_NAME="${GCLOUD_CONFIG:?set GCLOUD_CONFIG}"
PROJ="${PROJ:?set PROJ}"; B="gs://${BUCKET:?set BUCKET}/p1_phone_testlab"
# 1. Colab: put the 4 INT8 .tflite, 20 jpgs, text.bin on Colab; python prep_payload.py ... ; bash colab_build.sh
#    then download the two APKs to the Mac (small: each = payload size ~ 100-150 MB for the test APK).
# 2. Enable APIs once (owner, console or): gcloud services enable testing.googleapis.com toolresults.googleapis.com --project $PROJ
# 3. List phones, choose 3-5 with different SoCs (not Mediatek mt6768 duplicates):
gcloud firebase test android models list --filter="form=PHYSICAL" --project $PROJ
# 4. One run per phone (free plan: 5 physical runs/day; each run = one device here):
APP=app/build/outputs/apk/debug/app-debug.apk
TEST=app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
run() { # $1=model id  $2=android version
  gcloud firebase test android run --type instrumentation --app $APP --test $TEST \
    --device model=$1,version=$2,locale=en,orientation=portrait \
    --directories-to-pull /sdcard/Download/p1_phone --results-bucket ${B#gs://} --results-dir "$1-$2" \
    --timeout 40m --project $PROJ
}
# run <model> <version>     e.g. (pick real ids from step 3)
# 5. Pull and compare: gsutil -m cp -r $B/<dir>/<device>/artifacts/ ./pulled_<dev>; python compare_samples.py pulled_<dev> ref/
