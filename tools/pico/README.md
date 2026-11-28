# Pico takes -> training clips with fitted props

Everything after the retarget (`capture/README.md`): cut the X2 takes into clips, remove foot slide, fit props to the motion,
build the training sets, render them for review. One command runs the chain:

    bash tools/pico/run_pipeline.sh data/2026-11-28/x2 /tmp/pico_work pico1128 223231

(`223231` = takes up to 22:32:31 are the in-place turn session, later ones the stepping session.) Run from this repo it
reproduces `data/train_sets/pico1128_fitted/` exactly (clip names, root trajectories and props equal; checked 2026-11-28).
`PY` = a python with joblib, mujoco, scipy, numpy; `PA_ROBOT_DIR` = the X2 robot_description folder.

| Step | Script | What it does | Rules |
|---|---|---|---|
| 1 | `takes_to_clips.py X2_DIR OUT.pkl` | takes -> clip pkl (root_trans_offset, root_rot xyzw, dof in MJCF order, 50 fps) | skips takes not at 50 Hz |
| 2 | `take_metrics.py CLIPS.pkl OUT_DIR` | per take: turn angle, travel, path, lift-offs, alternating steps, step height (+ walks for renders) | for the manifest |
| 3 | `segment_takes.py TURNS.pkl STONES.pkl OUT_DIR` | cuts at double support into in-place turns and crossings | `SKIP_TAKES` leaves bad takes out |
| 4 | `final_sets.py` (`SEG_OUT`, `STONES_SRC`) | keeps turns of >= 90 deg with >= 2 alternating steps, <= 0.35 m drift, <= 1.2 m path; cuts straight crossings (run >= 1 m at > 0.25 m/s within 50 deg, >= 3 steps) | |
| 5 | `deslide.py IN.pkl OUT.pkl` | subtracts the stance foot's horizontal motion from the root, so a planted foot stays put | reports slide before / after |
| 6 | `cut_legs.py` | walking takes -> legs between turnarounds (an out-and-back take would merge its stones into a path) | |
| 7 | `gen_stonefit.py IN.pkl OUT_PREFIX` | a stone under every stance, decks at the ends; rejects clips with a foot over a gap, a scuff, odd arms | `STONEFIT_ALL`, `STONEFIT_MIN_S`, `_MIN_STANCES`, `_MIN_STONES`, `_DECK_TOL` |
| 8 | `build_fitted_sets.py OUT_DIR` (`TAG`, `SF_DIR`, `TURNS_PKL`, `H_FIX`) | the sets: stones quantised to one pit depth and three top sizes, a wide-stone variant, 4x4s / 2x2s under high-step turns (never touched), 0-2 far 4x4s for flat turns, left / right mirrors | `H_FIX=0.2 STONES_ONLY=1` = the shallow-pit set |
| 9 | `build_flat_sets.py CROSS.pkl OUT_DIR TAG` | the crossings on flat ground, with mirrors | |
| 7b | `render_stonefit.py STONEFIT_PREFIX OUT_DIR [N]` | review renders of gen_stonefit.py output (clips on their fitted stones) | |
| 10 | `render_props_clips.py OUT_DIR SET.pkl:CLIP[:LABEL] ...` | review videos and a contact sheet of clips on their props (walls drawn see-through) | `MUJOCO_GL=egl`, needs imageio; `SHEET_N` frames per clip, `RENDER_NOTE` caption, `RENDER_CAM` az,el,dist (side view: `90,-22,3.4`), `RENDER_REFLECT=0` no mirror image on the floor |
| 0 | `render_takes.py OUT_DIR X2_TAKE.npz ... [--terrain steps\|ladder\|stairs]` | quick side-view MP4 of X2 takes, before any cutting: `steps` a solid block grid under the raised plants, `ladder` rungs and rails, `stairs` a straight flight of given `--rise` / `--run` (uses `stair_fit` from lock_feet.py when present); the camera looks across the climb | `MUJOCO_GL` defaults to glfw (software GL works), needs ffmpeg; render one take at a time on a small machine |
| S1 | `lock_feet.py OUT_DIR X2_TAKE.npz ... --rise M [--run M]` | stair takes: pins resting feet (one foot always planted), snaps them to floor + n x rise, heel-off by toe pivot; with `--run` scales travel to the tread run, centres feet on treads and lifts swinging feet clear of the steps | `data/2026-11-28_stairs/README.md` |
| S2 | `build_stair_sets.py OUT_DIR TAG X2_LOCKED.npz ... --rise --run --width --real-rise --real-run --real-width` | two sets of the same clips: TAG on the robot-scale flight they were cleaned to, TAG_real on the real-size stairs, with props and contact checks | reports planted sink / float and swing sink |
| S3 | `cut_stair_legs.py OUT_PREFIX X2_TAKE.npz ... --rise M` | climbs and descents cut out of raw X2 stair takes, with every footstep and its level, timed from the root's height (its one-foot-always-planted step model is NOT how the walker moved: the trailing foot hangs beside the standing one; see `data/2026-11-28_stairs/README.md`) | prints why a leg is dropped |
| S4 | `../fit/gen_stairfit.py LEGS.pkl OUT --captured LEGS_legs.json [--flight RISE TREAD]` | GENERATED legs (not the recorded gait) on the measured flight or on drawn ones | `tools/fit/README.md` |
| S5 | `stair_metrics.py SET.pkl [--json OUT]` | per clip: plants, plants clean, toe / heel overhang, penetration (planted, swinging), slide, joint speed, limit frames; works on any set with props | the same measure for every method |
| S6 | `build_stairfit_sets.py OUT_DIR NAME GEN_PREFIX LEGS.json --method TEXT` | the generated-legs set: accepted clips + left / right mirrors, props, meta with the metrics | `data/train_sets/pico1128_stairs/README.md` |

Props are meant to be solid boxes in the simulator, never height-field cells (a height-field edge is a one-cell slope and feet sink
into it). Box sizes are quantised because simulators that keep one box slot per size would otherwise need a slot per clip.

Stairs under these walks: `tools/fit/gen_stairfit.py` (see `tools/fit/README.md`).

What is not here: turning the sets into a training config (x2-perception `models/acp/code/tools/import_extended_v5.py`).
