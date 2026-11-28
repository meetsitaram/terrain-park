#!/bin/bash
# Record a Pico session into this repo.     bash capture/session.sh <session name, e.g. 2026-12-01> [usb] [noviewer]
# noviewer: record with capture/pico_record.py (no MuJoCo viewer, no live retarget: least CPU, GPU and battery). The tapes
# are the same; the viewer only shows the live retarget.
# Starts the XRoboToolkit PC service if it is not running, prints the address for the headset app, and opens the live
# viewer. Raw tapes go to data/<session>/raw/record_<date>_<time>.npz. Nothing is retargeted here: tools/pico/retarget_batch.sh.
# usb: the headset streams over a USB-C cable instead of Wi-Fi (adb reverse of port 63901; the headset needs USB debugging
# on). The forward is re-applied every 2 s, so unplugging and replugging the cable recovers. Headset app address: 127.0.0.1.
# Controllers: A recalibrate (stand straight, arms hanging) | X start; while recording: discard this take and start it again |
# Y stop and save. The PC speaks "recording / restarted / stopped" (capture/sounds/).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); DAY=${1:?session name, e.g. 2026-12-01}; shift; LINK=wifi; VIEW=viewer
for a in "$@"; do
  case $a in usb|wifi) LINK=$a ;; noviewer) VIEW=none ;; *) echo "unknown option '$a' (usb, wifi, noviewer)"; exit 1 ;; esac
done
OUT=$REPO/data/$DAY; mkdir -p "$OUT/raw"
PY=${PY:-$REPO/.venv_pico/bin/python}
if [ ! -x "$PY" ] || { [ -z "${X2_XML:-}" ] && [ ! -f "$(dirname "$(dirname "$PY")")/share/x2/x2_ultra.xml" ]; }; then
  echo "first run on this PC: building the capture venv (capture/setup.sh)"; bash "$REPO/capture/setup.sh"
fi
if ! pgrep -f RoboticsServiceProcess >/dev/null; then
  echo "starting the XRoboToolkit PC service"; (cd /opt/apps/roboticsservice && bash runService.sh >/dev/null 2>&1) || true; sleep 3
fi
if [ "$LINK" = usb ]; then
  command -v adb >/dev/null || { echo "adb not found: sudo apt install adb"; exit 1; }
  adb start-server >/dev/null 2>&1
  (prev=start
   while true; do
     state=$(adb devices 2>/dev/null | awk 'NR > 1 && $2 { print $2; exit }')
     if [ "$state" = device ]; then
       adb reverse --list 2>/dev/null | grep -q 'tcp:63901' || adb reverse tcp:63901 tcp:63901 >/dev/null 2>&1 || true
       adb reverse --list 2>/dev/null | grep -q 'tcp:63901' && state=forwarding
     fi
     if [ "$state" != "$prev" ]; then
       case $state in
         forwarding)   echo "[usb] headset connected, port 63901 forwarded" ;;
         device)       echo "[usb] headset connected but the port forward failed: retrying" ;;
         unauthorized) echo "[usb] headset found but not authorised: accept 'Allow USB debugging' in the headset" ;;
         *)            echo "[usb] no headset on USB: plug in the cable (USB debugging must be on)" ;;
       esac
       prev=$state
     fi
     sleep 2
   done) &
  USB_WATCH=$!; trap 'kill $USB_WATCH 2>/dev/null' EXIT
  echo "headset: XRoboToolkit app -> PC Service 127.0.0.1, body tracking 'Full body' with both ankle trackers."
else
  echo "headset: XRoboToolkit app -> this PC, port 63901, body tracking 'Full body' with both ankle trackers. This PC's address:"
  ip -4 addr show | grep -oP 'inet \K(192\.168|10)\.[0-9.]+' | head -2
fi
RECORDER=capture/pico_mocap.py; [ "$VIEW" = none ] && RECORDER=capture/pico_record.py
cd "$REPO" && systemd-inhibit --what=sleep:idle:handle-lid-switch --who=pico-capture --why="Pico recording session" \
  "$PY" "$RECORDER" --takes-dir "$OUT"
