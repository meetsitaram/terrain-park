# Pico full-body mocap → X2 (no SONIC)

Captures the operator's whole body with the Pico and retargets it to X2 joint
angles. There's no balance policy: the robot is posed kinematically in a MuJoCo
viewer, and takes are saved for replay. This is the capture and retarget half of
gwbc-supermimic's Pico stack. That repo is only read from, never changed:

| Stage | Here | Ported from (gwbc-supermimic) |
|---|---|---|
| Capture | `pico_mocap/sources.py` (`xrobotoolkit_sdk`) | `utils/teleop/pico_tape.py` |
| Morph to X2 proportions | `pico_mocap/x2_ik.py` | `scripts/pico_tape_to_x2_gmr.py` |
| IK table + arm calibration | `sim/gmr/xrobot_to_x2.json`, `X2Retargeter.calibrate` | `scripts/tools/build_gmr_x2_asset.py` |
| Two-stage mink IK | `X2Retargeter.step` | GMR `motion_retarget.py` |

![retarget](img/pico-retarget-seg01.png)

## Setup

```bash
pip install mink "qpsolvers[daqp]" xrobotoolkit_sdk
```

- **PC.** Run the XRoboToolkit PC Service (`tools/xrobotoolkit/win/RoboticsServiceProcess.exe`).
- **Headset.** Open the XRoboToolkit client app and point it at this PC's IP.
- **Trackers.** Pair the two ankle trackers and set body tracking to **Full body**.

This path uses the app, not the browser page.

## Run

```bash
python scripts/pico_mocap.py                         # live
python scripts/pico_mocap.py --skeleton-only         # raw Pico skeleton only; X/Y save raw tapes
python scripts/pico_mocap.py --tape <raw.npz>        # replay a raw tape in the viewer
python scripts/pico_mocap.py --tape <raw.npz> --headless 999 --takes-dir data/reretarget
                                                     # re-retarget a raw tape into a take
```

1. **Calibrate.** Stand straight with your arms hanging. The first frame like
   that sets your height ratio and the arm offsets, and the overlay says
   "calibrated". Press **A** to redo it.
2. **Record.** Press **X** to start a take and **Y** to stop it. Repeat for as
   many moves as you like. In the viewer window, **9** also toggles recording.

Each take writes two files:

| File | Content |
|---|---|
| `halloween/takes/pico_<stamp>.npz` | X2 take: `t`, `q` (31 joints, MuJoCo order), `joint_names`, `root_pos`, `root_quat_wxyz`, at 50 Hz with light smoothing (σ 40 ms) |
| `halloween/takes/raw/pico_<stamp>.npz` | Raw Pico stream at the device rate: 24-joint body (Unity frame), headset, controllers, sticks, buttons, triggers. Same format as gwbc-supermimic's `pico_tape.py`, so its tools read it too |

The raw tape is the source of truth. If the retarget turns out wrong, fix
`x2_ik.py` and re-run `--tape … --headless` over the raw files.

The X2 takes play in the gantry sim like any other take
(`python scripts/sim_gantry.py play halloween/takes/pico_<stamp>.npz`) and show
up in the studio playlist. The root pose is ignored there because the rope
holds the robot.

## Known limits

- The floor is measured once, at calibration, so calibrate **standing**. After
  that, jumps, steps and raised feet keep their real height: the robot is
  never snapped back to the floor. Pressing the Pico's recenter moves its
  origin, so recalibrate with A afterwards.
- Wrists follow position only. Wrist yaw is the noisiest joint (peak about
  6 rad/s after smoothing on the test tape), so check `play --headless` speeds
  before running a take on hardware.
- Hands and fingers are not retargeted.
