# Fitting terrain to a motion ("generated and fitted" sets)

A generated-and-fitted set keeps a motion clip and builds terrain under its footsteps, so the clip becomes a correct walk on
that terrain. Tools in this repo, all of which take our own captures (or any clip file in the format below) as input:

| Terrain | Tool | Input |
|---|---|---|
| Stepping stones under every stance, decks at the ends | `tools/pico/gen_stonefit.py` | a clips pkl |
| 4x4s / 2x2s under high steps, stone size variants, shallow pit, flat | `tools/pico/build_fitted_sets.py`, `build_flat_sets.py` | gen_stonefit output |
| Stairs under a captured stair walk | `tools/fit_stairs_x2.py` | Pico takes of a real stair |
| Ramp under a captured ramp walk | `tools/fit_ramp_x2.py` | Pico takes of a real ramp |

Clip format: a joblib dict `name -> {root_trans_offset (T,3), root_rot (T,4) xyzw, dof (T,31) in X2 MJCF order, fps}`; props:
`name -> [{kind, center, half, yaw}]`, meant to be solid boxes in the simulator.

**No third-party motion data.** Nothing in this repo is derived from a licensed motion corpus: no clips, no props or manifests
keyed by corpus clip names, no generators that read a corpus. Sets made that way are kept out of this repo.

Open: a stair fitter that works like `gen_stonefit.py` (random flights fitted under any flat or stair walk of ours, feet
re-solved onto the treads). The existing one reads the corpus directly and lives outside this repo.
