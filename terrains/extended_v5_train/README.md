# extended_v5_train
Training-only variants of extended_v5 tile types (the route eval keeps extended_v5).
- stepping_stones: twenty rungs, levels 0-19 (2026-11-28, user: "For these like 20 levels of difficulty"): `python generator/addons/make_stepping_stones_v2.py <dir> --ladder`, then add_turns_in_place.py.

## garage_stairs: the parking-garage stair of the 2026-11-28 Pico stair walks (user, 2026-11-28)

"Those are parking garage stairs ... model the stairs accordingly including the textures ... include the side brick wall as
well ... get two stairs in the terrain map - one to fit the retargeted x2 steps and another the real size for training."

Made by `python generator/addons/make_garage_stairs.py <dir>`, `make_textures.py <dir>`, then `write_materials.py <dir>`.
Training only: the type is not in extended_v5. 4 tiles (8 x 8 m, 2 cm raster, as the other types), 24 routes (user: "have 4
sets - two at x2 retargetted scale, and 2 at real scale - one of each with bricks next to the rails and one with just the side
rails"). The photos are not in the repo; the geometry is generated from what was read off them and from the two tape
measurements (`data/2026-11-28_stairs/photos`), the textures are generated patterns.

| tile_id (= `garage_stairs_` + `variant_kind`) | level, variant | size | wall |
|---|---|---|---|
| `garage_stairs_robot_scale_wall` | L0 v0 | x 0.684, fits the retargeted X2 clips | block wall beside the guard of the first flight |
| `garage_stairs_robot_scale_rails_only` | L0 v1 | x 0.684 | none: guards on both sides of both flights |
| `garage_stairs_real_size_wall` | L1 v0 | real | block wall |
| `garage_stairs_real_size_rails_only` | L1 v1 | real | none |

Here the level is the size, not a difficulty (meta `scale`, `scale_factor`, `wall`, `texture_scale`; `difficulty` = riser /
0.20). Seeds 1000000 + 100 * level + variant (nothing is random). All four: wall (if any) on the right of the first flight,
U-turn to the left, as photographed.

The stair: a switchback of two flights of 9 risers (8 treads; the 9th riser lands on the landing). The first flight runs along
a concrete-block wall; a landing; a walked U-turn; the second flight comes back beside the first, its outer side open, up to a
top platform. Poured concrete, a yellow anti-slip strip on every nosing, sage-green steel guards on both sides of both flights
and on the open edges of the landing and the platform (posts, a top rail, a second rail under it, a bottom rail, pickets
between the bottom and the second rail), a round handrail on the walking side of every flight guard.

| | L0 `robot_scale` (x 0.684) | L1 `real_size` | from |
|---|---|---|---|
| Riser | 0.123 m | 0.18 m | measured (tape, 7 in) |
| Tread, nosing to nosing | 0.212 m | 0.31 m | measured (tape) |
| Risers a flight / flights | 9 / 2 | 9 / 2 | counted (photos, takes) |
| Landing height / top | 1.108 / 2.216 m | 1.62 / 3.24 m | 9 and 18 risers |
| Flight width | 0.889 m | 1.30 m | estimated |
| Clear between the handrails | 0.70 m | 1.02 m | follows from the estimates |
| Landing (depth x width), platform | 0.889 x 1.847 m, 0.889 x 0.889 m | 1.30 x 2.70 m, 1.30 x 1.30 m | estimated |
| Slot between the flights | 0.068 m | 0.10 m | estimated |
| Guard top rail / handrail above the nosing line | 0.732 / 0.616 m | 1.07 / 0.90 m | estimated (42 in / 36 in guards) |
| Pickets | every 0.079 m | every 0.115 m | estimated (about 10 between posts 4 treads apart) |
| Nosing strip | 0.068 m deep, 2 mm proud | 0.10 m deep, 3 mm proud | depth measured (4 in), thickness estimated |
| Wall | 0.137 m thick, to 1.37 m above the landing (2.48 m) | 0.20 m thick, to 2.0 m above the landing (3.62 m) | estimated |
| Wall: smooth band under the blocks | floor to 0.68 m | floor to 1.0 m | estimated |
| Wall blocks (texture) | 0.274 x 0.137 m | 0.40 x 0.20 m (16 x 8 in), 1 cm joints | nominal block size |

The width estimate: nobody measured it. The session README guessed about 1.2 m; the level guard at the end of the lower landing
shows about 12 pickets across one flight (about 1.4-1.5 m at 0.115 m a picket); the strips look like 48 in (1.22 m) stock with
a margin on each side. 1.30 m is the middle of those; treat it as +- 0.15 m. Measure it (and the landing depth) on the next
visit and change `REAL["width"]` in the generator.

Routes, 6 a tile, all on the centre lines (0.44 / 0.65 m from the side edges; the rule is at least 0.25 m; starts 0.41 / 0.60 m from the nearest guard): 0 up both flights
(start on the floor 1.0 m before the first riser, two waypoints around the landing turn, end on the platform), 1 the reverse,
2 / 3 the first flight up / down, 4 / 5 the second flight up / down. Routes 1, 3, 4, 5 start above the floor (route `z`).

Collision and appearance. The format has no visual-only geometry: every box is collision unless the consumer skips its label.
- In the raster (`in_raster` true, role 0, solid boxes from the floor up, `height` equals their tops): `stair_step:garage` (a
  column per tread), `stair_body:garage` (the block under the second flight, the landing, the platform),
  `stair_step:garage_nosing_strip` (2 cm thick, sunk into the nosing, the top 3 mm x scale above the tread: the first step up is
  riser + 3 mm, every strip-to-strip step is exactly the riser). `stair_zone` marks each flight for an eval: not geometry.
- Not in the raster (role 2): `stair_side:garage_wall` (the block courses, one box) on `stair_side:garage_wall_base` (the
  smooth concrete band, one box), `stair_side:garage_post`, `stair_side:garage_rail` (sloping
  boxes on the flights), `stair_side:garage_handrail` (`box_shape` 1: cylinders along the box's own x, with level returns of
  0.20 m x scale at both ends, and the box stubs that carry them), and
  - `stair_side:garage_panel`: **the guard's collision surface**. 2 cm thick upright panels over the picket field (one per
    tread on the flights, one per span on the level) so an arm cannot pass between the pickets. `materials.json` gives it
    alpha 0.10: draw it clear or not at all.
  - `stair_side:garage_picket`: one size, standing inside the panels. **Appearance only in effect**: a consumer that collides
    the panels can leave the pickets out (meta `appearance_only_labels`), which removes 156 of the 307-309 boxes.
- 25 distinct box sizes on the wall tiles, 23 on the rails-only tiles: 8 tread columns, 3 body blocks, 1 strip, 1 post, 1 picket, 2 rail
  lengths level + 1 sloping, 2 panels level + 1 flight, the handrail, its return and its stub, the two wall boxes.
- `height_top` has the tops of everything; tiles carry `scan_top: true` (as real_stairs).

Not as the real stair: the flights are solid down to the floor (the real ones are slabs, open underneath); risers are vertical
(the real ones lean back about 2 cm under the nosing); no ceiling or floor slab above, no bollard at the top; the top platform
is a guarded 1.30 m square, not a garage floor; the wall is plain (see "Colours").

Colours and textures. `materials.json` has the garage entries (sage-green painted steel, safety yellow, poured concrete, the
block wall and its smooth band), listed before the generic `stair_*` entries so they win; the home-stair colours of the other
types are unchanged. Two labels also carry an image (user: "i want the brick style texture for the walls"):

    {"label": "stair_side:garage_wall", "material": "concrete block wall, split-face blocks 0.40 x 0.20 m in running bond",
     "rgba": [0.61, 0.61, 0.60, 1], "texture": {"file": "textures/concrete_block.png", "size_m": [0.80, 0.40]}}
    {"label": "stair_step:garage_nosing_strip", ..., "texture": {"file": "textures/nosing_strip.png", "size_m": [0.10, 0.10]}}

- `texture` is optional; `rgba` stays as the fallback, so a consumer that reads only `rgba` keeps working.
- `file` is relative to this directory. `size_m` = the width and height in metres that one copy of the image covers on a face
  (image x along the face, image y up), at real size. Multiply it by the tile's meta `texture_scale` (0.684 on the robot-scale
  tiles, 1.0 on the others; absent = 1): the blocks shrink with the stair.
- `textures/concrete_block.png` (512 x 256 px, two blocks by two courses, tiles both ways) and `textures/nosing_strip.png`
  (256 x 256 px, a diamond pattern) are generated by `generator/addons/make_textures.py`: our own patterns, no photo.
- `render_example.py` here is the reference for MuJoCo: `add_tile(spec, set_dir, type, index)` adds a tile's boxes with their
  colours and textures (`MUJOCO_GL=egl python render_example.py garage_stairs 2 out.png`). Two things it had to solve, both in
  its docstring: MuJoCo lays a 2d texture on a box only across the box's own z (so a wall gets a 1 mm textured plate on each
  vertical face), and texuniform repeats once per 2 / texrepeat metres.
- Collision is unchanged by any of this: textures are appearance only.

Robot fit, to know before training on L0: the X2 standing with its arms down is 0.68 m across the hands; the robot-scale stair
leaves 0.70 m between the handrails, and the handrails are at 0.62 m above the nosings. Arms that
swing wide will touch them. The fitted clip props (`data/2026-11-28_stairs/sets`) have a 0.82 m flight and no rails.
