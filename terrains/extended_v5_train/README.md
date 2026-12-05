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
top platform. Poured concrete, a worn ochre anti-slip strip on every nosing, sage-green steel guards on both sides of both flights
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
    the panels can leave the pickets out (meta `appearance_only_labels`), which removes 156 of the 308-310 boxes.
- 26 distinct box sizes on the wall tiles (310 boxes), 24 on the rails-only tiles (308 boxes), the floor skin included: 8 tread columns, 3 body blocks, 1 strip, 1 post, 1 picket, 2 rail
  lengths level + 1 sloping, 2 panels level + 1 flight, the handrail, its return and its stub, the two wall boxes.
- `height_top` has the tops of everything; tiles carry `scan_top: true` (as real_stairs).

Not as the real stair: the flights are solid down to the floor (the real ones are slabs, open underneath); risers are vertical
(the real ones lean back about 2 cm under the nosing); no ceiling or floor slab above, no bollard at the top; the top platform
is a guarded 1.30 m square, not a garage floor; the wall is plain (see "Colours").

Colours and textures. `materials.json` has the garage entries (sage-green painted steel, the strips' worn ochre - user: "reduce the yellow saturation and make it low toned like the ones in the pic" -, poured concrete, the
block wall and its smooth band), listed before the generic `stair_*` entries so they win; the home-stair colours of the other
types are unchanged. Two labels also carry an image (user: "i want the brick style texture for the walls"):

    {"label": "stair_side:garage_wall", "material": "concrete block wall, split-face blocks 0.40 x 0.20 m in running bond",
     "rgba": [0.61, 0.61, 0.60, 1], "texture": {"file": "textures/concrete_block.png", "size_m": [0.80, 0.40]}}
    {"label": "stair_step:garage_nosing_strip", ..., "texture": {"file": "textures/nosing_strip.png", "size_m": [0.10, 0.10]}}

    {"label": "floor:garage_concrete", ..., "texture": {"file": "textures/worn_concrete.png", "size_m": [2.0, 2.0], "apply": "top"}}
    {"label": "stair_step:garage" and "stair_body:garage", ..., "texture": {... worn_concrete.png, [2.0, 2.0], "apply": "all"}}
    {"label": "floor:home_oak", ..., "texture": {"file": "textures/oak_planks.png", "size_m": [1.52, 0.76], "apply": "top"}}
    {"label": "stair_step:home", ..., "texture": {"file": "textures/oak_planks.png", "size_m": [1.52, 0.76], "apply": "all",
                                                  "top": {"file": "textures/oak_planks_y.png", "size_m": [0.76, 1.52]}}}
    {"label": "stair_body:home_riser", ..., "texture": {... oak_planks.png, [1.52, 0.76], "apply": "sides"}}

- `texture` is optional; `rgba` stays as the fallback, so a consumer that reads only `rgba` keeps working.
- `apply` (optional): "top" = the image on the box's top face, image x along the box's own x; "sides" = on its four vertical
  faces, image x along the face, y up; "all" = both, and `top` {file, size_m} then gives the top face its own image (the oak
  turned 90 deg, so the grain runs across the flight on a tread and along its nosing and side edges). Without `apply`: "top"
  for a flat box, "sides" for any other.
- Floors (user: "oak wood texture to the floor and stair step", "worn out concrete texture for the garage stair floor"): the
  shared `ground` label and box are untouched. Each garage / home tile has one extra box, `floor:garage_concrete` /
  `floor:home_oak`: a 2 cm (x scale) skin over the whole tile, in the raster, role 0, its top flush with the ground at z = 0.
  A renderer draws it in place of its own floor (do not also draw the `ground` box: the tops coincide).
- `file` is relative to this directory. `size_m` = the width and height in metres that one copy of the image covers on a face
  (image x along the face, image y up), at real size. Multiply it by the tile's meta `texture_scale` (0.684 on the robot-scale
  tiles, 1.0 on the others; absent = 1): the blocks shrink with the stair.
- `textures/concrete_block.png` (512 x 256 px, two blocks by two courses), `nosing_strip.png` (256 px, a worn diamond pattern),
  `worn_concrete.png` (1024 px = 2 m: mottled grey, stains, water marks, pits, faint broom streaks), `oak_planks.png` (1024 x
  512 px = 1.52 x 0.76 m: pale oak boards 0.19 m wide, grain, a few arches, pores, joints) and `oak_planks_y.png` (the same
  turned 90 deg) all tile both ways and are generated by `generator/addons/make_textures.py`: our own patterns, no photo.
- `render_example.py` here is the reference for MuJoCo: `add_tile(spec, set_dir, type, index)` adds a tile's boxes with their
  colours and textures (`MUJOCO_GL=egl python render_example.py garage_stairs 2 out.png`). Two things it had to solve, both in
  its docstring: MuJoCo lays a 2d texture on a box only across the box's own z (so a wall gets a 1 mm textured plate on each
  vertical face), and texuniform repeats once per 2 / texrepeat metres.
- Collision is unchanged by any of this: textures are appearance only.

Robot fit, to know before training on L0: the X2 standing with its arms down is 0.68 m across the hands; the robot-scale stair
leaves 0.70 m between the handrails, and the handrails are at 0.62 m above the nosings. Arms that
swing wide will touch them. The fitted clip props (`data/2026-11-28_stairs/sets`) have a 0.82 m flight and no rails.

## home_stairs: the home stair with overhanging treads, as a switchback (user, 2026-11-28)

"Do we also have the nose stairs similarly - i think that is also a u-shaped, with side rails ... we need similar sets - with
rails, wall - x2 scale and real world scale."

Made by `python generator/addons/make_home_stairs.py <dir>`, then `write_materials.py <dir>`. Training only. 4 tiles, 24 routes,
the same structure as garage_stairs. Sources: the user's two photos of the stair (2026-11-26: the nosing and the open side; the
first treads) and the numbers the eval set's generators already read off the Gaussian-splat scan of the stairwell and those
photos (`real_stairs` kinds `stairwell` and `home_nosed`, `nosed_stairs`). Neither photos nor scan are in the repo.

| tile_id (= `home_stairs_` + `variant_kind`) | level, variant | size | walls |
|---|---|---|---|
| `home_stairs_robot_scale_wall` | L0 v0 | x 0.684 | one white wall along the outer side of the second flight; the white body under the second flight is the first flight's inner side (no guard there); the first flight's outer side, the second flight's inner side and the landing end are open with the bar guard |
| `home_stairs_robot_scale_rails_only` | L0 v1 | x 0.684 | none: bar guards on both sides of both flights and round the landing |
| `home_stairs_real_size_wall` | L1 v0 | real | as L0 v0 |
| `home_stairs_real_size_rails_only` | L1 v1 | real | none |

The stair: 7 risers, a landing, a walked U-turn to the left, 7 risers back beside the first flight, a top platform. Every
tread, the landing and the platform carry a pale-oak slab that overhangs the riser under it and both sides of the flight; oak
risers and skirt, a white painted body below. Guards (user: "black round metal rails, but corners are thick 4x4 probably wooden posts"): square 4x4 timber posts at the
corners only (foot and head of each flight, landing and platform corners), a black round steel top rail and five black round
bars parallel to it. No intermediate posts: the longest spans are 1.6 m (a flight) and 2.2 m (the landing end).

| | L0 `robot_scale` | L1 `real_size` | from |
|---|---|---|---|
| Riser | 0.123 m | 0.18 m | `home_nosed` (0.165-0.20 m, photos) |
| Run (riser face to riser face) | 0.185 m | 0.27 m | `home_nosed` (0.255-0.29 m) |
| Tread slab / nosing / side overhang | 0.034 / 0.021 / 0.021 m | 0.05 / 0.03 / 0.03 m | `home_nosed` (0.045-0.055, 0.02-0.045 m) |
| Open slot under a nosing (high x deep) | 0.089 x 0.021 m | 0.13 x 0.03 m | follows |
| Risers a flight | 7 | 7 | `stairwell` (the scan, about 7) |
| Flight width | 0.752 m | 1.10 m | `stairwell` (1.1 m between walls) |
| Landing height / top | 0.862 / 1.724 m | 1.26 / 2.52 m | follows |
| Landing, platform depth; between the flights | 0.752 m; 0.068 m | 1.10 m; 0.10 m | estimated (scan: landings 1.1-1.3 m) |
| Top rail / bars above the nosing line | 0.65 m / 0.10-0.54 m | 0.95 m (4 cm round) / 0.15-0.79 m, five bars of 2.5 cm | estimated from the photos |
| Corner posts | 6.1 cm square | 8.9 cm square (4x4) | user |
| Clear between corner posts / bars | 0.62 / 0.67 m | 0.91 / 0.98 m | follows |
| Walls | 0.068 m thick, to 0.82 m above the top | 0.10 m thick, to 1.2 m above the top | estimated |

The numbers from the scan and the photos are good to a few centimetres (the earlier generators drew them from ranges; the
middle is used here). The photos do not show whether the stair is a U or an L (the eval set's `home_nosed` is a quarter turn),
or how many bars there are in a whole guard: the U and the five bars are assumptions. The walls are as the user described
them ("white wall only on one side for the upper stairs section and one side wall under it and side of lower section"; the
landing end: "remove that wall. it is not there"); the wall beside the second flight also runs along the landing's side.

Collision and appearance (make_nosed_stairs.py's convention with this map's solid boxes):
- In the raster (role 0, solid boxes; `height` = their tops, one slab below the walking surface): `stair_body:home` (white:
  columns under the steps, the block under the second flight, landing, platform) and `stair_body:home_riser` (oak: the top
  riser-high block of each step).
- Not in the raster: `stair_step:home` (role 1) = **the walking surface**: the slabs with their overhang (one size for all 12
  treads; landing and platform slabs). `stair_side:home_wall`, `stair_side:home_post` (4x4 corner posts), `stair_side:home_handrail` (the black round top rail, `box_shape` 1) (role 2).
  `stair_side:home_panel` = **the guard's collision surface** (3 cm upright panels over the bar field, drawn almost clear).
  `stair_side:home_bar` (`box_shape` 1 cylinders) stand inside the panels: appearance only in effect (meta
  `appearance_only_labels`). `stair_zone`: a marker per flight.
- 26 distinct box sizes on the wall tiles (109 boxes), 25 on the rails-only tiles (152 boxes), the floor skin included.
- `height_top` has the slabs and everything else; `scan_top: true`. Colours in `materials.json` (pale oak, white paint, black
  steel), before the generic `stair_*` entries. Oak texture (see garage_stairs, "Colours and textures"): the floor, the tread,
  landing and platform slabs (top: grain across the flight; nosing and side edges: grain along the edge), the risers and
  skirt (grain horizontal). Plain colour: the posts, the white body and walls, the black rails.

Routes as garage_stairs (6 a tile, on the centre lines, 0.36 / 0.54 m from the slab edges). Robot fit, to know before
training on L0: the flight is 0.75 m wide and the X2 is 0.68 m across the hands with its arms down, so 0.62 m between the
posts is tight; and the starts on the landing and the platform (routes 1, 3, 4, 5) are 0.33 m from the nearest guard, under
the 0.40 m start-clearance rule of the eval set (it cannot be met on a 0.75 m flight). Real size: 0.48 m.

Not as the real stair: flights solid to the floor; no ceiling; the skirt is a riser-high oak band, not a mitred trim; no
handrail on the walls; the bumper pads on the slab corners are left out.

## nosed_stairs: training variant with side supports (2026-12-05)

User, 2026-12-04: "fix all these failed ones by adding side rails in some of them, and walls on some others and few ones without
anything. so the robot doesn't learn weird behaviors at edges that dont exist in real world without supports". Same 30 tiles and
geometry as extended_v5 nosed_stairs (levels 0-9 x over_and_down / up_to_deck / open_side), with the open sides of each flight /
deck given guards with a handrail on 12 tiles, solid side walls on 12, and 6 left open (4 / 4 / 2 per kind). Routes kept; legs that
broke the new side clearance were shifted inward (99 of 184 on supported tiles). Training only: the route eval keeps extended_v5.
Built by x2-perception eval/tools/v3_build (2026-12-05); used by the ACP main run's v3 / v3b / v3c training data.
