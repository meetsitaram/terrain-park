#!/bin/bash
# One-time PC setup for Pico capture + retarget.     bash capture/setup.sh
# Builds .venv_pico/ (Python 3.10, pinned versions) and copies into it the two things this public repo can't ship:
#   - the X2 model (AgiBot's x2_ultra.xml + meshes/)       -> .venv_pico/share/x2/
#   - the XRoboToolkit Python binding (xrobotoolkit_sdk)   -> site-packages (only live recording needs it)
# Sources, searched in order (override with the env vars):
#   X2_MODEL_SRC  a folder with x2_ultra.xml and meshes/ (X2_URDF-v1.3.0, or agibot-x2-record-and-replay/sim)
#   XRT_PYBIND_DIR a built XRoboToolkit-PC-Service-Pybind checkout (xrobotoolkit_sdk.cpython-310-*.so + lib/)
# Safe to re-run: an existing venv is reused and the copies refreshed. The XRoboToolkit PC service itself is a .deb
# (/opt/apps/roboticsservice) and is only checked here.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); VENV=$REPO/.venv_pico; PY=$VENV/bin/python; P=$(dirname "$REPO")

first() { for d in "$@"; do [ -n "$d" ] && [ -e "$d" ] && { echo "$d"; return; }; done; }

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
[ -x "$PY" ] || uv venv --python 3.10 "$VENV"
uv pip install --python "$PY" mink==1.3.0 qpsolvers==4.13.0 daqp==0.11.2 mujoco==3.17.0 scipy==1.15.3 numpy==2.2.6 patchelf
SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")

# X2 model
SRC=$(first "${X2_MODEL_SRC:-}" "$P/luni/X2_URDF-v1.3.0" "$P/X2_URDF-v1.3.0" "$P/agibot-x2-record-and-replay/sim" \
            "$HOME/Projects/x2-pico-capture/sim")
if [ -n "$SRC" ] && [ -f "$SRC/x2_ultra.xml" ] && [ -d "$SRC/meshes" ]; then
  mkdir -p "$VENV/share/x2"
  cp "$SRC/x2_ultra.xml" "$VENV/share/x2/" && cp -r "$SRC/meshes" "$VENV/share/x2/"
  echo "X2 model: $SRC -> $VENV/share/x2"
else
  echo "X2 model NOT found: set X2_MODEL_SRC to a folder with x2_ultra.xml and meshes/, then re-run"; MISSING=1
fi

# XRoboToolkit binding: copy the .so and its SDK library side by side, and point its RUNPATH at its own folder
XRT=$(first "${XRT_PYBIND_DIR:-}" "$P/GR00T-WholeBodyControl/external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64" \
            "$P/XRoboToolkit-PC-Service-Pybind")
SO=$([ -n "$XRT" ] && ls "$XRT"/xrobotoolkit_sdk.cpython-310-*.so 2>/dev/null | head -1 || true)
if [ -n "$SO" ] && [ -f "$XRT/lib/libPXREARobotSDK.so" ]; then
  cp "$SO" "$XRT/lib/libPXREARobotSDK.so" "$SITE/"
  "$VENV/bin/patchelf" --set-rpath '$ORIGIN' "$SITE/$(basename "$SO")"
  echo "xrobotoolkit_sdk: $XRT -> $SITE"
else
  echo "xrobotoolkit_sdk NOT found (live recording only): build XRoboToolkit-PC-Service-Pybind, set XRT_PYBIND_DIR, re-run"
  MISSING=1
fi

[ -x /opt/apps/roboticsservice/runService.sh ] || { echo "XRoboToolkit PC service NOT installed (/opt/apps/roboticsservice)"; MISSING=1; }

cd "$REPO/capture" && "$PY" - <<'EOF'
import importlib.util, mujoco
from pico_mocap_lib.x2_ik import X2_XML, X2Retargeter
X2Retargeter()
sdk = importlib.util.find_spec("xrobotoolkit_sdk") is not None
if sdk:
    import xrobotoolkit_sdk
print(f"check: mujoco {mujoco.__version__}, X2 model {X2_XML}, retargeter ok, xrobotoolkit_sdk {'ok' if sdk else 'missing'}")
EOF
[ -z "${MISSING:-}" ] && echo "setup complete: bash capture/session.sh <date>" || echo "setup incomplete: see NOT found above"
