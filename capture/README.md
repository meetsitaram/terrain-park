# Pico capture and X2 retarget

Record a person with a Pico headset (full-body tracking) and retarget the motion to the AgiBot X2. This is the recorder every
terrain capture in this repo was made with (2026-10-29, 2026-10-30, 2026-11-28); it used to live only on the `Halloween` branch
of `agibot-x2-record-and-replay` (`scripts/pico_mocap.py`, `src/x2_recorder/pico_mocap/`). It needs no SONIC and no robot.

| File | What |
|---|---|
| `session.sh` | start a recording session into `data/<date>/raw` (runs `setup.sh` on first use) |
| `setup.sh` | builds `.venv_pico/` with the X2 model and the XRoboToolkit binding copied in |
| `pico_mocap.py` | live viewer + recorder; `--tape RAW.npz --headless 999 --takes-dir DIR` retargets a recorded tape |
| `pico_capture_check.py` | checks that the body stream arrives |
| `pico_mocap_lib/` | `sources.py` (headset stream, tape reader, recorder), `x2_ik.py` (segment morph + mink IK), `x2_joints.py` |
| `config/xrobot_to_x2.json` | the IK table |
| `sounds/` | spoken record cues: [Piper](https://github.com/rhasspy/piper) voice `en_US-joe-medium` (male), `--length-scale 0.95`, "Recording." / "Restarted." / "Stopped.", leading silence trimmed and loudness-normalised with ffmpeg |
| `pico-mocap-notes.md` | design notes from the original repo |

## Setup (once per PC)

`session.sh` runs `capture/setup.sh` itself the first time; run it by hand to re-check or refresh. It builds `.venv_pico/`
(Python 3.10: `mink 1.3.0`, `qpsolvers 4.13.0` + `daqp 0.11.2`, `mujoco 3.17.0`, `scipy 1.15.3`, `numpy 2.2.6`) and copies
into it what this public repo can't ship:

- The X2 model (AgiBot's `x2_ultra.xml` + 112 MB of meshes) -> `.venv_pico/share/x2/`, from `X2_MODEL_SRC` or the first of
  `../luni/X2_URDF-v1.3.0`, `../X2_URDF-v1.3.0`, `../agibot-x2-record-and-replay/sim`. `x2_ik.py` uses `X2_XML` if set, else
  this copy. The tools in `tools/pico/` use `PA_ROBOT_DIR` (a robot_description folder with `mjcf/x2_ultra.xml` and `urdf/x2_ultra/meshes`).
- The XRoboToolkit binding `xrobotoolkit_sdk` (a built XRoboToolkit-PC-Service-Pybind) -> site-packages, from
  `XRT_PYBIND_DIR` or `../GR00T-WholeBodyControl/external_dependencies/XRoboToolkit-PC-Service-Pybind_X86_and_ARM64`.
  Only live recording needs it; retargeting a tape does not.

The XRoboToolkit PC service (`/opt/apps/roboticsservice`) is a separate install; setup only checks for it.

## Record

    bash capture/session.sh 2026-12-01          # headset on the same Wi-Fi as the PC
    bash capture/session.sh 2026-12-01 usb      # headset on a USB-C cable (no Wi-Fi needed; app address 127.0.0.1)
    bash capture/session.sh 2026-12-01 usb noviewer   # no MuJoCo viewer or live retarget: least CPU and battery

USB needs `adb` (`sudo apt install adb`) and the headset's USB debugging on (Settings -> Developer); accept "Allow USB
debugging" in the headset the first time. The script keeps the port forwarded, so a replugged cable recovers.

Headset: XRoboToolkit app -> the PC's address (printed by the script), port 63901; body tracking "Full body" with both ankle
trackers. Start every take standing straight with the arms relaxed. Controllers: **A** recalibrate, **X** start (while
recording: discard the take so far and start it again; nothing is written), **Y** stop and save. The PC plays a spoken cue
for each: "recording", "restarted", "stopped" (`sounds/`, played with `pw-play`, `paplay` or
`aplay`). In the viewer window, **9** starts, or stops and saves.

## Retarget

    bash tools/pico/retarget_batch.sh data/2026-12-01            # wide stance (default): data/<date>/x2
    bash tools/pico/retarget_batch.sh data/2026-12-01 human      # feet as close as the person's: data/<date>/x2_close

The X2's hips are 0.27 m apart, so the default keeps its feet wide even when the person's feet touch; `human` maps the
sideways foot gap by stance (median foot-centre distance 0.38 m -> 0.30 m on an in-place turn take). The replay of a tape is
paced by the clock, so two retargets of one tape can differ by a few frames at the start (checked: 0.0009 rad mean difference
after a 5-frame shift).
