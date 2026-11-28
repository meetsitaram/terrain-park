#!/bin/bash
# Retarget every raw Pico tape of a session to the X2 (headless).   bash retarget_batch.sh data/<date> [human]
#   data/<date>/raw/record_*.npz -> data/<date>/x2/pico_from_<time>.npz   (wide stance, the default)
#   with "human":                -> data/<date>/x2_close/pico_from_<time>.npz (X2_FOOT_SPACING=human: feet as close as the person's)
# PY = the capture venv's python (mink, qpsolvers[daqp], mujoco, scipy); see capture/README.md. One take at a time, niced.
set -u
D=$(realpath "${1:?data/<date>}"); MODE=${2:-wide}; REPO=$(cd "$(dirname "$0")/../.." && pwd); PY=${PY:-$HOME/Projects/x2-pico-capture/.venv_pico/bin/python}
OUT=$D/x2; [ "$MODE" = human ] && OUT=$D/x2_close; mkdir -p "$OUT"
for f in "$D"/raw/record_*.npz; do
  s=$(basename "$f" .npz | sed 's/record_[0-9]*_//'); [ -f "$OUT/pico_from_$s.npz" ] && continue
  tmp=$(mktemp -d)
  X2_FOOT_SPACING=$MODE nice -n 10 timeout 300 "$PY" "$REPO/capture/pico_mocap.py" --tape "$f" --headless 999 --takes-dir "$tmp" > "$tmp/log.txt" 2>&1
  p=$(ls "$tmp"/pico_*.npz 2>/dev/null | head -1)
  if [ -n "$p" ]; then mv "$p" "$OUT/pico_from_$s.npz"; echo "ok $s"; else echo "FAIL $s"; tail -2 "$tmp/log.txt"; fi
  rm -rf "$tmp"
done
