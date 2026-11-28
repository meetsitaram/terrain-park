# Pico captures 2026-11-28: in-place turns and stepping-stone crossings

Recorded with the Pico headset (XRoboToolkit, full body with both ankle trackers) through x2-pico-capture `scripts/pico_mocap.py`,
retargeted to the AgiBot X2 (wide-stance default). For ACP reference motions (in-place turns at stations, stepping stones).

- `raw/record_*.npz` - the full raw Pico sessions (24-joint body, headset, controllers) at device rate. File times are local
  (2026-11-27 PST). Takes up to 22:32:02 are the in-place turn session, later ones the stepping-stone session.
- `x2/pico_from_<time>.npz` - each take retargeted to the X2 (t, q by joint name, root pose, 50 Hz), with `capture/pico_mocap.py` of this repo:
  `python scripts/pico_mocap.py --tape raw/record_<time>.npz --headless 999`.
- `manifest.json` - per take: session, category, turn angle, travel, steps (lift-offs), alternating steps, step height.
  Categories: `turn_in_place` (stepping turns, feet below 18 cm), `turn_in_place_high_step` (feet 18-35 cm: turns made to clear
  4x4s), `stepping_cross` (stepping-stone crossings), `turn_and_walk`. Three bad takes (the long one at 22:23:46, two with no turn and no steps) were removed.
- Training sets in `data/train_sets/`:
  - `pico_2026-11-28_turn_in_place.pkl`: 56 clips, each a turn of 90 deg or more with at least 2 alternating steps and at most
    0.35 m of drift.
  - `pico_2026-11-28_stepping_cross.pkl`: 25 straight crossings of 1.05-3.1 m in 3-8 steps.
  Both are cut at double support, with 0.5 s kept on each side, and have stance-foot sliding removed: the horizontal motion of a
  planted foot is taken off the root. Slide went from 0.10 to 0.04 m/s for the turns and from 0.15 to 0.02 m/s for the crossings.
