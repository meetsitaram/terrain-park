# Pico capture and X2 retarget

Record a person with a Pico headset (full-body tracking) and retarget the motion to the AgiBot X2. This is the recorder every
terrain capture in this repo was made with (2026-10-29, 2026-10-30, 2026-11-28); it used to live only on the `Halloween` branch
of `agibot-x2-record-and-replay` (`scripts/pico_mocap.py`, `src/x2_recorder/pico_mocap/`). It needs no SONIC and no robot.

| File | What |
|---|---|
| `session.sh` | start a recording session into `data/<date>/raw` |
| `pico_mocap.py` | live viewer + recorder; `--tape RAW.npz --headless 999 --takes-dir DIR` retargets a recorded tape |
| `pico_capture_check.py` | checks that the body stream arrives |
| `pico_mocap_lib/` | `sources.py` (headset stream, tape reader, recorder), `x2_ik.py` (segment morph + mink IK), `x2_joints.py` |
| `config/xrobot_to_x2.json` | the IK table |
| `pico-mocap-notes.md` | design notes from the original repo |

## Setup (once per PC)

- Python 3.10 venv with `mink 1.3.0`, `qpsolvers 4.13.0` + `daqp 0.11.2`, `mujoco 3.17.0`, `scipy 1.15.3`, `numpy 2.2.6`
  (`uv venv --python 3.10 .venv_pico && uv pip install mink 'qpsolvers[daqp]' mujoco scipy`). Scripts default to
  `PY=~/Projects/x2-pico-capture/.venv_pico/bin/python`; set `PY` to yours.
- XRoboToolkit: the PC service (`/opt/apps/roboticsservice/runService.sh`) and its Python binding `xrobotoolkit_sdk`
  (XRoboToolkit-PC-Service-Pybind) installed into that venv. Only live recording needs it; retargeting a tape does not.
- The X2 model (MJCF + 86 MB of meshes) is NOT in this repo. `x2_ik.py` looks for `x2_ultra.xml` in: `X2_XML`, then
  `X2_RECORDER/sim/`, then a sibling checkout of `agibot-x2-record-and-replay`, then `~/Projects/x2-pico-capture/sim/`.
  The tools in `tools/pico/` use `PA_ROBOT_DIR` (a robot_description folder with `mjcf/x2_ultra.xml` and `urdf/x2_ultra/meshes`).

## Record

    bash capture/session.sh 2026-12-01

Headset: XRoboToolkit app -> the PC's address (printed by the script), port 63901; body tracking "Full body" with both ankle
trackers. Start every take standing straight with the arms relaxed. Controllers: **A** recalibrate, **X** start (while
recording: save and start the next take), **Y** stop and save. No discard: list bad takes and leave them out.

## Retarget

    bash tools/pico/retarget_batch.sh data/2026-12-01            # wide stance (default): data/<date>/x2
    bash tools/pico/retarget_batch.sh data/2026-12-01 human      # feet as close as the person's: data/<date>/x2_close

The X2's hips are 0.27 m apart, so the default keeps its feet wide even when the person's feet touch; `human` maps the
sideways foot gap by stance (median foot-centre distance 0.38 m -> 0.30 m on an in-place turn take). The replay of a tape is
paced by the clock, so two retargets of one tape can differ by a few frames at the start (checked: 0.0009 rad mean difference
after a 5-frame shift).
