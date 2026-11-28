# Fitting terrain to a motion ("generated and fitted" sets)

A generated-and-fitted set keeps a motion clip and builds terrain under its footsteps, so the clip becomes a correct walk on
that terrain. Tools in this repo, all of which take our own captures (or any clip file in the format below) as input:

| Terrain | Tool | Input |
|---|---|---|
| Stepping stones under every stance, decks at the ends | `tools/pico/gen_stonefit.py` | a clips pkl |
| 4x4s / 2x2s under high steps, stone size variants, shallow pit, flat | `tools/pico/build_fitted_sets.py`, `build_flat_sets.py` | gen_stonefit output |
| Random flights of stairs under a flat walk, feet re-solved onto the treads (climbs and descents) | `tools/fit/gen_stairfit.py` (+ `stairfit_lib.py`) | a clips pkl of flat walks |
| Stairs under a captured stair walk | `tools/fit_stairs_x2.py` | Pico takes of a real stair |
| Ramp under a captured ramp walk | `tools/fit_ramp_x2.py` | Pico takes of a real ramp |

Clip format: a joblib dict `name -> {root_trans_offset (T,3), root_rot (T,4) xyzw, dof (T,31) in X2 MJCF order, fps}`; props:
`name -> [{kind, center, half, yaw}]`, meant to be solid boxes in the simulator.

**No third-party motion data.** Nothing in this repo is derived from a licensed motion corpus: no clips, no props or manifests
keyed by corpus clip names, no generators that read a corpus. Sets made that way are kept out of this repo.

## Stairs from flat walks (`gen_stairfit.py`, 2026-11-28)

    python tools/fit/gen_stairfit.py data/train_sets/pico_2026-11-28_stepping_cross.pkl OUT_PREFIX --k 2 --rise 0.10 0.19

IK-based: every stance of the walk is assigned a level (floor, treads, landing), moved onto its tread and laid flat, and the
legs and pelvis are solved around that (`stairfit_lib.py`: our own fitting pipeline, ported here; the method, its limits and
the acceptance checks are in the two files' headers). A descent is the same walk turned around, so the feet face down the
stairs. Output: `OUT_PREFIX.pkl`, `_props.json` (solid `step` / `wall` boxes), `_report.json` (accepted clips with their
numbers; rejected ones with the reason, counted).

Measured on our 25 stepping crossings (2 flights per clip and direction = 100 fits per riser, seed 11, treads 24-32 cm):

| Riser | Accepted | Climbs | Descents | Source clips used | Risers per flight |
|---|---|---|---|---|---|
| 10 cm | 30 | 11 | 19 | 14 | 2 (23), 3 (6), 5 (1) |
| 14 cm | 22 | 12 | 10 | 11 | 2 (19), 3 (3) |
| 18 cm | 14 | 13 | 1 | 8 | 2 (14) |

Why clips are rejected, most frequent first: the walk turns on what would be the stairs (21 of 100: the crossings end in a
turn-around), a joint faster than 16 rad/s (16-19: a knee opening or folding fast around a touchdown), arms outside the
set's range (12, as `gen_stonefit.py`), a foot inside a step (8-18, rising with the riser: mostly the trailing toe of a
descent, where the X2's ankle is at its limit).

Limits: kinematic only (no dynamics or balance check; the accepted clips have not been tracked in a simulator yet); short
flights (2-3 risers: the crossings are 1-3 m); the walks are long deliberate steps with a high knee lift, which stays in the
swings before and after the stairs; descents on risers of 14 cm and more mostly fail. Longer, plainer straight walks
(8+ steps, no turn at the end) would give longer flights and more accepted clips.

Open: tracking the accepted clips in the simulator (closed loop) before they go into a training set; quantised box sizes
if the simulator needs one box slot per size; a fitter for captured stair walks with other flights (`fit_stairs_x2.py`
only fits the stair that was walked).
