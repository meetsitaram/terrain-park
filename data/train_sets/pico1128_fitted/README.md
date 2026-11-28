# Pico 2026-11-28 reference sets with fitted props (ACP)

Built from `data/2026-11-28` by x2-perception `models/acp/code/data_build/` (`gen_stonefit.py`, `build_pico1128_sets.py`).
Each set is `<name>.pkl` (clips: root_trans_offset, root_rot xyzw, dof in X2 MJCF order, 50 fps) plus `<name>_props.json`
(per clip: boxes with kind, centre, half extents, yaw). The props are solid boxes in training. Every set includes left / right
mirrored copies (`_mir`). `pico1128c*` is the same takes retargeted with the feet as close as the person's
(`X2_FOOT_SPACING=human`); `pico1128*` keeps the X2's wide stance.

| Set | What |
|---|---|
| `*_turns_flat` | in-place turns on flat ground, 0-2 4x4s 0.7-1.2 m away |
| `*_turns_2x2`, `*_turns_4x4` | in-place turns with 2x2s / 4x4s the swing feet pass over and never touch |
| `*_stones` | crossings on stones just larger than the sole, 0.6 m pit (hard) |
| `*_stones_wide` | the same crossings, stones grown where no swing foot passes under their top (easy) |
| `pico1128s_stones`, `pico1128cs_stones` | the same crossings over a 0.2 m pit |
| `*_cross_flat` | the same crossings on flat ground, no props |
