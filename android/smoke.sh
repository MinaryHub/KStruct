#!/bin/bash
# Use the app on the running emulator (or a phone with USB debugging) as a person would:
#   android/smoke.sh dist/KStruct-0.11.0-android.apk [folder for the screenshots]
# Opens the example, a file handed over by another app, the list of recent files, and a file
# that is not a result; in English and in Korean, upright and on its side. Fails when a
# result does not appear or the app logs an error.
set -euo pipefail

apk=$1
out=${2:-smoke}
here=$(cd "$(dirname "$0")" && pwd)
app=io.github.minaryhub.kstruct
mkdir -p "$out"

log() { adb logcat -d -v brief -s KStruct:V AndroidRuntime:E; }
fail() {
  echo "FAILED: $1" >&2
  log >&2 || true
  adb exec-out screencap -p >"$out/failed.png" || true
  exit 1
}
# wait_for <number> <text>: until the app has logged a text that often
wait_for() {
  for _ in $(seq 60); do
    if [ "$(log | grep -c "$2" || true)" -ge "$1" ]; then return; fi
    sleep 1
  done
  fail "no '$2' (${1}x) within a minute"
}
# tap <text>...: the button with one of these texts
tap() {
  for _ in $(seq 30); do
    adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1 || true
    if place=$(adb exec-out cat /sdcard/ui.xml | python3 -c '
import re, sys
page = sys.stdin.read()
for node in re.findall(r"<node [^>]*>", page):
    text = re.search(r" text=\"([^\"]*)\"", node)[1] or re.search(r" content-desc=\"([^\"]*)\"", node)[1]
    if text.startswith(tuple(sys.argv[1:])):
        x0, y0, x1, y1 = map(int, re.search(r"bounds=\"\[(\d+),(\d+)\]\[(\d+),(\d+)\]\"", node).groups())
        if x1 > x0 and y1 > y0:
            print((x0 + x1) // 2, (y0 + y1) // 2)
            sys.exit()
sys.exit(1)' "$@"); then
      # shellcheck disable=SC2086
      adb shell input tap $place
      return
    fi
    sleep 1
  done
  fail "no button '$1'"
}
shot() {
  sleep 2
  adb exec-out screencap -p >"$out/$1.png"
}
# hand_over <file>: put a file among the downloads and open it as another app would
hand_over() {
  local folder=content://media/external/downloads name id
  name="smoke-$RANDOM.ksr"
  adb shell content insert --uri $folder --bind _display_name:s:"$name" \
    --bind mime_type:s:application/octet-stream
  id=$(adb shell content query --uri $folder --projection _id --where "\"_display_name='$name'\"" |
    sed -n 's/.*_id=\([0-9]*\).*/\1/p' | head -1)
  [ -n "$id" ] || fail "the file is not among the downloads"
  adb shell content write --uri "$folder/$id" <"$1"
  adb shell am start -W -a android.intent.action.VIEW -d "$folder/$id" \
    -t application/octet-stream -p $app --grant-read-uri-permission
}

adb uninstall $app >/dev/null 2>&1 || true
adb install "$apk"
adb shell settings put system accelerometer_rotation 0
adb logcat -c

adb shell am start -W -n $app/.MainActivity
shot 1-start
tap "See an example"
wait_for 1 "KStruct: shown, 27376 triangles"
shot 2-example
size=$(adb shell wm size | tail -1 | tr -dc '0-9x')
adb shell input tap $((${size%x*} * 45 / 100)) $((${size#*x} * 31 / 100))
shot 3-value

hand_over "$here/app/src/main/assets/example-ko.ksr"
wait_for 2 "KStruct: shown, 27376 triangles"
shot 4-handed-over
adb shell settings put system user_rotation 1
shot 5-on-its-side
adb shell settings put system user_rotation 0
adb shell input keyevent KEYCODE_BACK
tap "smoke-"
wait_for 3 "KStruct: shown, 27376 triangles"

if log | grep -q "^E/"; then fail "the app logged an error"; fi
adb logcat -c
hand_over "$here/app/src/main/AndroidManifest.xml"
wait_for 1 "KStruct: not opened: foreign"
shot 6-not-a-result

# the same in Korean (Android 13 and later can set the language of one app)
if [ "$(adb shell getprop ro.build.version.sdk)" -ge 33 ]; then
  adb shell am force-stop $app
  adb logcat -c
  adb shell cmd locale set-app-locales $app --user 0 --locales ko-KR
  adb shell am start -W -n $app/.MainActivity
  shot 7-korean
  tap "예제 보기"
  wait_for 1 "KStruct: shown, 27376 triangles"
  shot 8-korean-example
  if log | grep -q "^E/"; then fail "the app logged an error"; fi
fi
if log | grep -q "FATAL"; then fail "the app crashed"; fi
echo "smoke test passed; pictures in $out"
