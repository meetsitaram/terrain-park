# Fitting terrain to a motion ("generated and fitted" sets)

A generated-and-fitted set keeps a motion clip and builds terrain under its footsteps, so the clip becomes a correct walk on
that terrain. Tools in this repo, all of which take our own captures (or any clip file in the format below) as input:

| Terrain | Tool | Input |
|---|---|---|
| Stepping stones under every stance, decks at the ends | `tools/pico/gen_stonefit.py` | a clips pkl |
| 4x4s / 2x2s under high steps, stone size variants, shallow pit, flat | `tools/pico/build_fitted_sets.py`, `build_flat_sets.py` | gen_stonefit output |
| Random flights of stairs under a flat walk, feet re-solved onto the treads (climbs and descents) | `tools/fit/gen_stairfit.py` (+ `stairfit_lib.py`) | a clips pkl of flat walks |
| Stairs under a captured stair walk | `tools/fit_stairs_x2.py` | Pico takes of a real stair |
| The measured flight, or random flights, under a captured stair walk's root and upper body, the LEGS GENERATED (not the recorded gait) | `tools/pico/cut_stair_legs.py` + `tools/fit/gen_stairfit.py --captured` | X2 takes of a stair walk |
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
if the simulator needs one box slot per size (`--grid` rounds drawn risers / treads).

## Generated legs under a captured stair walk's root (`gen_stairfit.py --captured`, 2026-11-28)

    python tools/pico/cut_stair_legs.py LEGS data/2026-11-28_stairs/x2/pico_from_1*.npz --rise 0.1232 --tag pico1128
    python tools/fit/gen_stairfit.py LEGS.pkl OUT --captured LEGS_legs.json --flight 0.1232 0.212 --widths 0.9 1.2 1.5 --walls none --k 1 --tag stairfit_real
    python tools/fit/gen_stairfit.py LEGS.pkl OUT --captured LEGS_legs.json --rise 0.10 0.19 --tread 0.24 0.32 --grid 0.01 0.02 --walls none --k 6 --tag stairgen

**Corrected 2026-11-28 (second pass).** The first version of this text said the retargeted feet are "not usable" on stairs
(both feet level, a standing foot creeping, one foot swinging too high). That reading was wrong. The recording IS a stair
walk: found from the recording itself, the plants read one tread per step with the feet alternating, on whole risers (median
0.08 riser off, 120024), and a stair fitted to them is 12.2 / 21.6 cm (120024) and 12.3 / 22.7 cm (120045) against the
tape's 12.3 / 21.2. The ankles are level for 22-44 % of a climb because the walker pulls up on the leading leg while the
trailing foot hangs beside the standing one. The sets made by this path therefore have GENERATED LEGS (only the root's path,
orientation, upper body and step timing are the recording's) and are not the recorded gait. What is really wrong in the
recording is listed in `data/2026-11-28_stairs/README.md`, "How the walk reads".

What had to be found (each was a joint-speed spike of 20-80 rad/s or a foot in a step until fixed): the capture's swing
heights and foot pitch (replaced by designed swings and flat feet); the solver's swing optimiser, which lifts a foot 20 cm
at once when its toe starts 0.5 cm from a riser (off for designed swings); the root at the capture's height, which leaves the
trailing leg straight at every lift-off, and a straight knee snaps (height from the step schedule, within reach of both
ankles); two IK warm starts that flip (one in this mode); the trailing foot of a descent at its ankle limit, whose toe dips
1-2 cm into the tread (sink repair pass, short double support going down).

Measured with `tools/pico/stair_metrics.py` (plants found from the clip itself; unmirrored clips):

| | lock_feet.py clean-up, same seconds | generated legs, `--flight 0.1232 0.212` (measured stair) | generated legs, drawn flights (risers 10-18 cm, treads 24-32 cm) |
|---|---|---|---|
| Clips / seconds | 7 / 57 | 7 / 58 (of 13 legs) | 21 / 174 (of 78 fits) |
| Plants / with overhang <= 3 cm, penetration <= 1 cm, slide <= 1 cm | 73 / 61 | 73 / 70 | 214 / 187 |
| Worst toe or heel overhang | 6.1 cm | 1.3 cm (the foot is 22 cm, the tread 21.2) | 0 |
| Worst penetration, planted / swinging | 3.8 / 4.2 cm | 1.1 / 0.4 cm | 1.1 / 0.7 cm |
| Worst slide within a plant | 2.6 cm | 1.2 cm | 1.6 cm |
| Largest joint speed, median / worst clip | 76 / 84 rad/s | 10.3 / 14.3 rad/s | 11.2 / 15.5 rad/s |
| Frames outside a joint limit | 0 | 0 | 0 |

Limits: kinematic only, not yet tracked in a simulator; the feet (timing aside) are generated, so are the knees; which foot
leads is a guess where the feet's speed peaks do not decide it (`lead_peaks_mps` in LEGS_legs.json); the robot climbs
crouched (root 3 cm and more under standing height); descents on risers of 13 cm and more mostly fail (1 of 24 accepted);
legs with a turn on the stairs or on the landing, and legs cut mid-take whose start level is not a plateau, are dropped by
the cutter (16 of 29 legs of 2 risers or more).
