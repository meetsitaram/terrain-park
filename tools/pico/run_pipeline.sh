#!/bin/bash
# X2 takes of one session -> training sets with fitted props.
#     bash tools/pico/run_pipeline.sh X2_DIR WORK_DIR TAG [SPLIT_TIME]
# X2_DIR      data/<date>/x2 (or x2_close): pico_from_<HHMMSS>.npz from retarget_batch.sh
# WORK_DIR    scratch folder for the intermediate files; the sets land in WORK_DIR/sets
# TAG         set name prefix (pico1128, pico1128c, ...)
# SPLIT_TIME  takes up to this HHMMSS are the in-place turn session, later ones the stepping session (default: all in both)
# SKIP_TAKES=pico_from_<t>,... leaves bad takes out. PY = a python with joblib, mujoco, scipy, numpy.
set -euo pipefail
X2=$(realpath "$1"); W=$(realpath -m "$2"); TAG=$3; SPLIT=${4:-}; H=$(cd "$(dirname "$0")" && pwd); PY=${PY:-$HOME/Projects/gwbc-x2/.venv/bin/python}
mkdir -p "$W/seg" "$W/stonefit" "$W/sets"
"$PY" "$H/takes_to_clips.py" "$X2" "$W/all_clips.pkl"
"$PY" - "$W" "$SPLIT" <<'PYEOF'
import joblib, sys
W, split = sys.argv[1], sys.argv[2]; A = joblib.load(W + "/all_clips.pkl"); t = lambda n: n.replace("pico_from_", "")
joblib.dump({n: c for n, c in A.items() if not split or t(n) <= split}, W + "/turns_clips.pkl")
joblib.dump({n: c for n, c in A.items() if not split or t(n) > split}, W + "/stones_clips.pkl")
PYEOF
"$PY" "$H/segment_takes.py" "$W/turns_clips.pkl" "$W/stones_clips.pkl" "$W/seg" | head -1
SEG_OUT="$W/seg" STONES_SRC="$W/stones_clips.pkl" "$PY" "$H/final_sets.py" | head -1
for k in final_turn_in_place final_stepping_cross; do "$PY" "$H/deslide.py" "$W/seg/$k.pkl" "$W/seg/${k}_deslid.pkl"; done
"$PY" "$H/cut_legs.py" "$W/stones_clips.pkl" "$W/seg/stone_takes_full.pkl"
"$PY" "$H/deslide.py" "$W/seg/stone_takes_full.pkl" "$W/seg/stone_takes_full_deslid.pkl"
"$PY" "$H/cut_legs.py" --legs "$W/seg/stone_takes_full_deslid.pkl" "$W/seg/stone_legs.pkl"
for src in stone_legs final_stepping_cross_deslid; do
  STONEFIT_ALL=1 STONEFIT_MIN_S=1.2 STONEFIT_MIN_STANCES=2 STONEFIT_MIN_STONES=2 STONEFIT_DECK_TOL=0.03 "$PY" "$H/gen_stonefit.py" "$W/seg/$src.pkl" "$W/stonefit/sf_$src" | tail -1 | cut -c1-40
done
TAG=$TAG SF_DIR="$W/stonefit" TURNS_PKL="$W/seg/final_turn_in_place_deslid.pkl" "$PY" "$H/build_fitted_sets.py" "$W/sets"
TAG=${TAG}s H_FIX=0.2 STONES_ONLY=1 SF_DIR="$W/stonefit" TURNS_PKL="$W/seg/final_turn_in_place_deslid.pkl" "$PY" "$H/build_fitted_sets.py" "$W/sets"
"$PY" "$H/build_flat_sets.py" "$W/seg/final_stepping_cross_deslid.pkl" "$W/sets" "$TAG"
