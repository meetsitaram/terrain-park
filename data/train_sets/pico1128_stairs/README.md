# pico1128_stairs: GENERATED-LEGS stair clips under the root of the 2026-11-28 garage captures

**These are not the recorded stair gait.** The user reviewed the renders on 2026-11-28 and rejected them ("do not look any
way close to how i walked on the stairs"). They are kept as a labelled extra only; the recorded motion is in
`data/2026-11-28_stairs/` (see its README, "How the walk reads", for what a clean-up of it runs into).

Source: our own Pico takes in `data/2026-11-28_stairs/x2/` (nothing else). **Generated / fitted**: of each capture the root's
path, its orientation, the upper body and the step timing are kept; the feet and legs are re-solved onto a flight of stairs
(`tools/pico/cut_stair_legs.py`, `tools/fit/gen_stairfit.py --captured`; why and how: `tools/fit/README.md`). Kinematic
only: not yet tracked in a simulator.

| File | What | Clips | Seconds |
|---|---|---|---|
| `pico1128_stair_legs_cut.pkl`, `_legs.json` | the 13 legs as cut from the raw retargets (uncleaned: input of the generator), with footsteps and levels | 13 | 102 |
| `pico1128_stairs_genlegs_measured.pkl`, `_props.json`, `_meta.json` | **generated legs** on the stair that was walked at robot scale (riser 12.3 cm, tread 21.2 cm); 7 clips + mirrors | 14 | 117 |
| `pico1128_stairs_genlegs_drawn.pkl`, `_props.json`, `_meta.json` | **generated legs** on drawn flights (risers 10-18 cm in 1 cm steps, treads 24-32 cm in 2 cm steps, widths 0.9 / 1.2 / 1.5 m); 21 clips + mirrors | 42 | 347 |

Format as the other sets (pkl: clip -> `root_trans_offset`, `root_rot` xyzw, `dof` MJCF order, `fps` 50). Props: clip ->
`step` boxes {`center`, `half`, `yaw`}, each from the floor (z = 0) up to its tread, the last the landing: SOLID BOXES in the
simulator, never height-field cells. `_meta.json` per clip: method, take and its seconds, direction, risers, rise, tread,
width, lead foot, mirrored, and `stair_metrics.py`'s numbers. Clip names: `stairfit_real_` / `stairgen_` +
`<up|dn><risers>_r<riser mm>_t<tread mm>_w<width cm>_none_pico1128_<take>_<up|dn><n>_<leg>` (+ `_mir`).

Measured flight: climbs 120005, 120024 (9 risers), 120254 (4), 120404 (3); descents 120045, 120105, 120209 second flight (9 risers).
Generated: 15 climbs (120024 x 6, 120254 x 4, 120404 x 3, 120005 x 2), 6 descents (120105 x 3, 120209 x 3; risers 10-15 cm).
Step quality: the table in `tools/fit/README.md`. Worst cases over both sets, mirrors included: overhang 1.3 cm (real-fit:
the foot is longer than the tread), penetration 1.1 cm planted / 0.7 cm swinging, slide 1.6 cm, joint speed 15.5 rad/s, no
joint-limit frame.

Reproduce (PA_ROBOT_DIR = the X2 robot_description folder):

    python tools/pico/cut_stair_legs.py LEGS data/2026-11-28_stairs/x2/pico_from_1*.npz --rise 0.1232 --tag pico1128
    python tools/fit/gen_stairfit.py LEGS.pkl REAL --captured LEGS_legs.json --flight 0.1232 0.212 --widths 0.9 1.2 1.5 --walls none --k 1 --tag stairfit_real
    python tools/fit/gen_stairfit.py LEGS.pkl GEN --captured LEGS_legs.json --rise 0.10 0.19 --tread 0.24 0.32 --grid 0.01 0.02 --widths 0.9 1.2 1.5 --walls none --k 6 --tag stairgen
    python tools/pico/build_stairfit_sets.py data/train_sets/pico1128_stairs pico1128_stairs_genlegs_measured REAL LEGS_legs.json --method "generated legs, measured flight"
    python tools/pico/build_stairfit_sets.py data/train_sets/pico1128_stairs pico1128_stairs_genlegs_drawn GEN LEGS_legs.json --method "generated legs, drawn flight"

Not in the sets: legs the generator rejected (6 of 13 on the measured stair: 120139 second flight, 120222, 120538 first
flight, 120313, 120459, 120651), legs the cutter dropped (turns on the stairs or landing, legs starting mid-climb), the
switchback landings. Open: closed-loop tracking in the simulator; descents on risers over 12 cm.
