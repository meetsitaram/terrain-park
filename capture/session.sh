#!/bin/bash
# Record a Pico session into this repo.     bash capture/session.sh <date folder name, e.g. 2026-12-01>
# Starts the XRoboToolkit PC service if it is not running, prints this PC's LAN address for the headset app, and opens the live
# viewer. Raw tapes go to data/<date>/raw/record_<date>_<time>.npz. Nothing is retargeted here: tools/pico/retarget_batch.sh.
# Controllers: A recalibrate (stand straight, arms hanging) | X start; while recording: save this take and start the next | Y stop
# and save. There is no discard button: note the bad takes and leave them out later (SKIP_TAKES).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); DAY=${1:?date folder, e.g. 2026-12-01}; OUT=$REPO/data/$DAY; mkdir -p "$OUT/raw"
PY=${PY:-$HOME/Projects/x2-pico-capture/.venv_pico/bin/python}
if ! pgrep -f RoboticsServiceProcess >/dev/null; then
  echo "starting the XRoboToolkit PC service"; (cd /opt/apps/roboticsservice && bash runService.sh >/dev/null 2>&1) || true; sleep 3
fi
echo "headset: XRoboToolkit app -> this PC, port 63901, body tracking 'Full body' with both ankle trackers. This PC's address:"
ip -4 addr show | grep -oP 'inet \K(192\.168|10)\.[0-9.]+' | head -2
cd "$REPO" && "$PY" capture/pico_mocap.py --takes-dir "$OUT"
