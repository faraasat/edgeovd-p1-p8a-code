#!/bin/bash
# build.sh WORK VERSION...   One APK per engine release, Android SDK tools only (no Gradle). WORK holds assets/ from payload.py. Every build uses a new folder; nothing is deleted.
set -euo pipefail; H=$(cd "$(dirname "$0")" && pwd); W=$1; shift; S=$HOME/Library/Android/sdk; T=$S/build-tools/36.0.0; J=$S/platforms/android-36/android.jar; export JAVA_HOME=${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}; export PATH=$JAVA_HOME/bin:$PATH
B=https://dl.google.com/android/maven2/com/google/ai/edge/litert; K=$W/test.keystore
[ -f "$K" ] || keytool -genkeypair -keystore "$K" -storepass android -alias t -keyalg RSA -validity 3650 -dname CN=test >/dev/null 2>&1
for v in "$@"; do D=$(mktemp -d "$W/b-$v-XXXX"); mkdir -p "$D"/{cls,dex,add/lib/arm64-v8a}; cp=$J; jars=()
  for a in litert litert-api; do curl -sf -o "$D/$a.aar" "$B/$a/$v/$a-$v.aar" || continue
    mkdir -p "$D/$a"; unzip -qo "$D/$a.aar" -d "$D/$a"; cp=$cp:$D/$a/classes.jar; jars+=("$D/$a/classes.jar")
    for l in tensorflowlite_jni LiteRt litert_jni; do f=$D/$a/jni/arm64-v8a/lib$l.so; [ -f "$f" ] && cp "$f" "$D/add/lib/arm64-v8a/"; done; done
  javac -nowarn --release 11 -cp "$cp" -d "$D/cls" "$H"/src/dev/p1engine/*.java
  "$T/d8" --release --min-api 26 --lib "$J" --output "$D/dex" $(find "$D/cls" -name '*.class') "${jars[@]}" > "$D/d8.log" 2>&1 || { tail -5 "$D/d8.log"; exit 1; }
  mkdir "$D/assets"; cp -R "$W/assets/." "$D/assets/"; echo "$v" > "$D/assets/engine.txt"
  "$T/aapt2" link -o "$D/a.apk" -I "$J" --manifest "$H/AndroidManifest.xml" -A "$D/assets"
  cp "$D"/dex/*.dex "$D/add/"; (cd "$D/add" && zip -qr ../a.apk .); "$T/zipalign" -f -P 16 4 "$D/a.apk" "$D/b.apk"
  "$T/apksigner" sign --ks "$K" --ks-pass pass:android --out "$W/p1engine-$v.apk" "$D/b.apk"; ls -la "$W/p1engine-$v.apk"; done
