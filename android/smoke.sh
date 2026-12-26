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
  {
    echo "--- on the screen"
    look | python3 "$here/screen.py" list
    adb shell dumpsys window | grep mCurrentFocus
    echo "--- the app's log"
    log
    echo "--- warnings and errors of the phone"
    adb logcat -d -v brief '*:W' InputDispatcher:I | grep -v "^W/A  " | tail -60
  } >&2 || true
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
no_errors() {
  # (uiautomator itself crashes now and then, which is not our concern)
  if [ -n "$(log | grep "^E/KStruct\|Process: $app" || true)" ]; then
    fail "the app logged an error"
  fi
}
look() { # what uiautomator sees; nothing while the page is still moving
  adb shell rm -f /sdcard/ui.xml
  adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1 || true
  adb exec-out cat /sdcard/ui.xml 2>/dev/null || true
}
# tap <text>...: the button that starts with one of these texts, once it stands still
tap() {
  local place before=
  for _ in $(seq 20); do
    place=$(look | python3 "$here/screen.py" find "$@" || true)
    if [ -n "$place" ] && [ "$place" = "$before" ]; then
      echo "tap '$1' at $place"
      # shellcheck disable=SC2086
      adb shell input tap $place
      return
    fi
    before=$place
    sleep 1
  done
  fail "no button '$1'"
}
# shot <name> [model]: a picture, and its texts in the log; "model": it must show the example
shot() {
  sleep 2
  adb exec-out screencap -p >"$out/$1.png"
  echo "--- $1"
  look | python3 "$here/screen.py" list
  if [ "${2:-}" = model ]; then
    adb exec-out screencap | python3 "$here/screen.py" model || fail "no model in $1"
  fi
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
    -t application/octet-stream -p $app --grant-read-uri-permission >/dev/null
}

adb uninstall $app >/dev/null 2>&1 || true
adb install "$apk"
# turn <0: upright, 1: on its side>, and wait: Android drops keys pressed meanwhile
turn() {
  local size
  if [ "$1" = 1 ]; then size=2400x1080; else size=1080x2400; fi
  adb shell cmd window user-rotation lock "$1"
  for _ in $(seq 20); do
    if [ "$(adb shell dumpsys window displays | grep -c "cur=$size" || true)" -gt 0 ]; then
      sleep 2 # the end of the animation
      return
    fi
    sleep 1
  done
  fail "the screen did not turn"
}
turn 0
adb logcat -c

adb shell am start -W -n $app/.MainActivity >/dev/null
shot 1-start
tap "See an example"
wait_for 1 "KStruct: shown, 27376 triangles"
shot 2-example model
size=$(adb shell wm size | tail -1 | tr -dc '0-9x')
adb shell input tap $((${size%x*} * 45 / 100)) $((${size#*x} * 36 / 100)) # the top of the bench
wait_for 1 "KStruct: value, Safety factor: Top"
shot 3-value model

hand_over "$here/app/src/main/assets/example-ko.ksr"
wait_for 2 "KStruct: shown, 27376 triangles"
shot 4-handed-over model
for round in 1 2 3; do
  turn 1
  shot 5-on-its-side model
  turn 0
  adb shell input keyevent KEYCODE_BACK
  wait_for "$round" "KStruct: back"
  tap "smoke-"
  wait_for $((round + 2)) "KStruct: shown, 27376 triangles"
done

no_errors
adb logcat -c
hand_over "$here/app/src/main/AndroidManifest.xml"
wait_for 1 "KStruct: not opened: foreign"
shot 6-not-a-result

# the same in Korean (Android 13 and later can set the language of one app)
if [ "$(adb shell getprop ro.build.version.sdk)" -ge 33 ]; then
  adb shell am force-stop $app
  adb logcat -c
  adb shell cmd locale set-app-locales $app --user 0 --locales ko-KR
  adb shell am start -W -n $app/.MainActivity >/dev/null
  shot 7-korean
  tap "예제 보기"
  wait_for 1 "KStruct: shown, 27376 triangles"
  shot 8-korean-example model
  no_errors
fi
echo "smoke test passed; pictures in $out"
