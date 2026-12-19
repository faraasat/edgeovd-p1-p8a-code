#!/usr/bin/env bash
# Run in a Colab cell (!bash colab_build.sh) from this directory, after prep_payload.py made ./payload.
# Builds app-debug.apk + app-debug-androidTest.apk. CPU work: Colab or Camber only, never the Mac.
set -euo pipefail
apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless unzip wget >/dev/null
export ANDROID_HOME=$HOME/android-sdk; mkdir -p $ANDROID_HOME/cmdline-tools
if [ ! -d $ANDROID_HOME/cmdline-tools/latest ]; then
  wget -q https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip -O /tmp/clt.zip
  unzip -q /tmp/clt.zip -d $ANDROID_HOME/cmdline-tools && mv $ANDROID_HOME/cmdline-tools/cmdline-tools $ANDROID_HOME/cmdline-tools/latest
fi
yes | $ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager --licenses >/dev/null || true
$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager "platform-tools" "platforms;android-34" "build-tools;34.0.0" >/dev/null
if [ ! -d $HOME/gradle-8.7 ]; then
  wget -q https://services.gradle.org/distributions/gradle-8.7-bin.zip -O /tmp/g.zip && unzip -q /tmp/g.zip -d $HOME
fi
echo "sdk.dir=$ANDROID_HOME" > local.properties
test -f payload/manifest.json || { echo "run prep_payload.py first"; exit 1; }
$HOME/gradle-8.7/bin/gradle --no-daemon :app:assembleDebug :app:assembleDebugAndroidTest
ls -la app/build/outputs/apk/debug/*.apk app/build/outputs/apk/androidTest/debug/*.apk
