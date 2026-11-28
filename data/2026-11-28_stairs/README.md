# Pico captures 2026-11-28: parking-garage stairs

> **Quality: LOW (2026-11-28, user: "keep the original motions as they are instead of trying to stitch, and label these captured
> motions as of low quality for now").** One leg is captured poorly in the raw recording itself: on all eight climbs the right
> ankle lifts 5-11 cm where the left lifts 20-31 cm (relative to the pelvis, robot scale), and the right foot reaches less far
> ahead on descents. The pelvis and headset path are good (a flight rises 1.57-1.60 m against 1.62 m measured). The takes stay here
> exactly as recorded and retargeted (`raw/`, `x2/`, `x2_locked/`, `sets/`); every entry of `manifest.json` carries
> `quality: low`. They are not in any training set. Generated-leg clips made from them are in `data/train_sets/pico1128_stairs/`, with their caveats, and are not in training either. To be re-recorded
> after checking the right ankle tracker; view a short test take as a skeleton before recording a session.

One person walking up, down and turning on a concrete stair in a parking garage, recorded with the Pico headset (XRoboToolkit,
full body with both ankle trackers, USB link, `bash capture/session.sh stairs-outdoor usb noviewer`) and retargeted to the
AgiBot X2 (wide-stance default). 18 takes, 16 of them real motion.

## The stairs

Switchback flights of **9 risers** with a landing between flights (two flights per garage floor, about 3.2 m).

| | Real (measured) | Robot scale (x 0.684) |
|---|---|---|
| Rise | 18 cm (7 in), `photos/riser_tape.jpg` | 12.3 cm |
| Run (nosing to nosing) | ~31 cm (33 cm tread less ~2 cm nosing), `photos/tread_tape.jpg` | 21.2 cm |
| Width | ~1.2 m (estimated, not measured) | 0.82 m |
| One flight | 9 x 18 cm = 1.62 m | 1.11 m |

The motion agrees with the tape: full-flight takes rise 1.58-1.66 m at the headset, and the cleaned X2 feet land on exactly
levels 0-9. 0.684 is the retarget's human-to-X2 height ratio for this session (the same within 0.5% on every take).

## The takes

| Group | Takes | What happens |
|---|---|---|
| **Up: 4** | 120005, 120024 | one whole flight, about 9 steps |
| | 120139 | two flights, about 18 steps, with the turn on the landing |
| | 120222 | part of a flight, about 4 steps |
| **Down: 4** | 120045, 120105 | one whole flight |
| | 120209 | two flights, with the landing turn |
| | 120313 | about 6 steps (it ends 1.08 m lower; turned about 126 deg along the way) |
| **Up and down combined: 6** | 120237 | up about 2 steps, turn around, back down |
| | 120254 | down about 2 steps, then up about 5 |
| | 120333 | up about 5 steps, 90 deg turn on a step, back down |
| | 120404 | up about 3 steps, turn on a step, back down |
| | 120538 | up about 14 steps (over the landing), turn, down about 5 |
| | 120651 | down about 11 steps, turn, back up |
| **In-place turns on the stairs: 2** | 120427 | going up about 7 steps, it turns about 90 deg on a step and back again, twice |
| | 120459 | going down about 8 steps, with a 92 deg turn on a step about 6 steps down |

115751 (1.0 s) and 120617 (0.7 s) are accidental starts, kept only as raw files. The groups were read from the headset
height and heading (a turn = 90 deg or more within 1.5 s while moving less than 0.4 m), not from notes taken at the time.

## Files

- `raw/record_20261128_<time>.npz` - the raw Pico takes (24-joint body, headset, controllers) at device rate, local time (PST).
- `x2/pico_from_<time>.npz` - each take retargeted to the X2 (`t`, `q` by joint name, root pose, 50 Hz) by
  `tools/pico/retarget_batch.sh`.
- `x2_locked/pico_from_<time>.npz` - the X2 takes cleaned by `tools/pico/lock_feet.py` (same keys, plus `stance_t` and, for
  straight-flight takes, `stair_fit`). Pico lets a resting foot creep up and down with the body (5-10 cm here) and overstates
  horizontal travel on stairs (~8-16%); the cleanup:
  - finds every stance (one foot is always planted), snaps its height to floor + n x 12.3 cm, and holds the foot flat there
    by leg IK (the toe stays put and the heel lifts where a flat foot is out of reach); the root follows the headset and
    drops at most 3 cm;
  - straight-flight takes (`--run 0.212`: 120005, 120024, 120045, 120105, 120222, 120404, 120427, 120459): travel along the
    climb is scaled to 21.2 cm per step, each foot on a step is centred on its tread, feet on the floor or landing are kept
    clear of the end risers, and swinging feet are lifted to clear the steps by 2 cm;
  - the others (switchbacks and turn-around takes) have heights only (`--rise 0.1232`), from an earlier version of the tool
    without heel-off or swing lift: a single straight flight does not fit two flights with a turn on the landing.

  Reproduce: `python tools/pico/lock_feet.py x2_locked x2/pico_from_<time>.npz ... --rise 0.1232 [--run 0.212]`.
- `sets/` - two training sets of the 8 straight-flight takes, by `tools/pico/build_stair_sets.py`, in the format of
  `data/train_sets/` (pkl: clip -> `root_trans_offset`, `root_rot` xyzw, `dof` MJCF order, `fps` 50; `_props.json`: clip ->
  `step` boxes {`center`, `half`, `yaw`} standing on the floor at z = 0, the top one the landing; `_meta.json`: per clip start,
  levels, sizes, contact checks):
  - `pico_2026-11-28_stairs` - **robot scale** (12.3 / 21.2 / 0.82 m): the flight the motion was cleaned to; clips and terrain
    match.
  - `pico_2026-11-28_stairs_real` - **real size** (18 / 31 / 1.2 m), the stairs the robot should eventually learn to climb.
    Same motion, which does not fit them: lined up with each clip's start (a floor start keeps step 1's riser in place; a
    landing start keeps the landing edge and raises the root by the extra height).

  Reproduce: `python tools/pico/build_stair_sets.py sets pico_2026-11-28_stairs x2_locked/pico_from_<time>.npz ...
  --rise 0.1232 --run 0.212 --width 0.82 --real-rise 0.18 --real-run 0.31 --real-width 1.2`.
- `manifest.json` - per take: group, note, seconds, headset rise, which files exist, how it was cleaned, its clip name.
- `photos/` - the two tape measurements (metadata stripped).

## Contact quality (robot-scale set)

Planted = stance frames less 3 at each end; sink is the shortest way out of a box (a toe touching a riser counts a few mm).

| Clip | Starts on | Steps | s | Planted sink / float, worst cm | Planted frames off > 2 cm | Swing sink, worst cm (frames > 2 cm) |
|---|---|---|---|---|---|---|
| `pico_stairs_120005` | floor | 9 | 16.1 | 0.7 / 0.8 | 0/838 | 1.3 (0) |
| `pico_stairs_120024` | floor | 9 | 14.6 | 0.9 / 0.6 | 0/690 | 2.4 (1) |
| `pico_stairs_120045` | landing | 9 | 13.8 | 1.4 / 5.0 | 14/733 | 1.6 (0) |
| `pico_stairs_120105` | landing | 9 | 13.3 | 3.7 / 23.9 | 61/681 | 3.9 (2) |
| `pico_stairs_120222` | floor | 5 | 6.3 | 1.7 / 0.7 | 0/166 | 1.7 (0) |
| `pico_stairs_120404` | floor | 4 | 14.2 | 2.8 / 0.6 | 19/789 | 1.8 (0) |
| `pico_stairs_120427` | floor | 7 | 19.0 | 12.3 / 12.3 | 40/704 | 11.5 (8) |
| `pico_stairs_120459` | landing | 8 | 25.9 | 3.8 / 61.6 | 35/1231 | 5.3 (8) |

## Known issues

- 120105 (poor foot tracking: missed stances, two steps landing at the same spot), 120427 and 120459 (turns on the stairs)
  still have bad stances; 120005, 120024, 120045 and 120222 are the clean ones.
- The renders before the final cleanup showed a crouching lunge at the foot of the stairs and swinging feet through the
  risers; both were addressed (heel-off instead of dropping the root, swing lift) but the final clips have not been reviewed
  in a render yet.
- Not in the sets: the two-flight switchbacks (120139, 120209, 120538, 120651) need a two-flight stair with a landing turn;
  the up-and-down takes 120237, 120254, 120313, 120333 are not yet checked against a single flight.
- Width is estimated; mirrored (left-right) sets are not made yet.

## How the walk reads (measured 2026-11-28, tools from the stairs-1128-fit work)

- The recording is a stair walk. Plants found from the X2 retarget itself (sole centre slower than 0.25 m/s) read one tread per
  step, feet alternating, on whole risers (120024: median 0.08 riser off, worst 0.40); a stair fitted to them is 12.2 / 21.6 cm
  (120024) and 12.3 / 22.7 cm (120045) against the tape's 12.3 / 21.2. Pelvis and headset rise 1.53-1.63 m per flight.
- The retarget loses nothing: X2 ankle-height difference minus 0.684 x the human's is 2.6-3.4 cm rms. No time offset between
  legs and pelvis (best lag 0.02-0.08 s on three of four takes).
- The walker pulls up on the leading leg and the trailing foot hangs beside the standing foot, so the ankles are level for
  22-44 % of a climb. A foot is not planted just because it is slow sideways (`lock_feet.py` pins such feet; its output
  has knee speeds of 56-84 rad/s against 6-10 in the retarget).
- The right leg is under-recorded on climbs: relative to the pelvis the right ankle moves 0.05-0.11 m in height and reaches
  0.01-0.24 m ahead (0.03 m in 120024), the left 0.20-0.31 m and 0.19-0.30 m (X2 scale, 8 climbs). The right-led steps are
  missing from the leg motion; the body is carried through them by the headset path.
- So the legs do not carry the body: with the recorded joint angles and the best possible choice of one foot held still at a
  time, the body travels 42-65 % of the recorded distance on the full-flight climbs (120005: 1.50 of 2.91 m, 120024: 0.97 of
  2.30 m) and descends 72-79 % of the recorded height on the descents (120045, 120105, 120209). A practical support detector
  (the slower foot) gives less. The rest is foot skating in the recording, and no re-rooting removes it without shrinking the
  stairs.
- Pinning the recorded plants on a fitted stair and re-solving the legs from the recorded angles (trial tool
  `tools/pico/clean_stair_takes.py`, not a set) removes penetration (<= 1.1 cm) but moves the ankles 5-16 cm on average and
  the leg joints 0.17-0.28 rad on average.
