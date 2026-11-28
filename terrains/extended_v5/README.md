# extended_v4k

The terrain set the X2 perception policies trained on (2026-11-12). Same files and format as `../extended_v1/` (read its
README for keys, frame and units); `load_example.py` loads one tile.

- Tiles: the 330 tiles of extended_v1, with the 60 straight, L and U stairs tiles replaced by the inset versions (stair foot
  2.5-3.0 m inside the tile; same ids, seeds and stair parameters; some straight flights lose 1-6 steps).
- Routes: 2,382 (extended_v1's own, the 1,116 prop routes and the 700 inset-stairs routes), after the spawn fix: starts and spawns
  closer than 0.40 m to anything rising 0.25-1.5 m above the start floor moved or dropped. Per type: `v4j_report.json`.
- Made by `../generator/addons/make_terrain_v4j.py` and `make_terrain_v4k.py` (see `../README.md`, "Rebuild").
- `README_v4j.json`, `v4j_report.json`: the build note and per-type counts of the spawn fix.

## nosed_stairs (user, 2026-11-26, photos of a home stair: "there is an extended edge where robot can easily trip")

Made by `../generator/addons/make_nosed_stairs.py ../extended_v5`. 30 tiles (levels 0-9 x `over_and_down`, `up_to_deck`, `open_side`),
80 routes (straight up and over, the reverse, off-axis 30-45 deg, diagonal across the treads). Each tread is a solid board
(0.025 -> 0.045 m) that overhangs the riser by 0.015 -> 0.045 m (and the open sides by 0 -> 0.04 m), leaving an open slot under its
front edge (riser minus board high, nosing deep). By level: rise 0.10 -> 0.20 m, run 0.32 -> 0.24 m, 3 -> 8 steps, width 1.4 -> 0.7 m.
The floor raster holds only the stair body (its top a board below the tread top); the boards are boxes with `in_raster` false
(label `stair_step`, role 1). `height_top` includes the board tops and the tiles carry `scan_top: true`: the eval
(x2-perception `eval/ladder.py`) reads the height scan from it and scores contacts with the boards as stair hits.
`preview_nosed_stairs.png`: side sections at levels 0, 4, 9.

First try (2026-11-26, ACP on perfect maps, routes 0 and 1, 2 seeds, levels 0 / 4 / 9): L0 12 / 12, L4 4 / 12, L9 11 / 12. The L4
falls are toe trips: the swing foot strikes a board's front edge at 0.10-0.15 m, then knee / thigh against the next boards.

## wedge_field and beam_pile (user, 2026-11-26: "10ft by 10ft of wedges of various heights and slopes all together with some gaps in
the middle that can trap the feet" and "another 8x8 of 4X4s of different lengths 2ft to 6ft scattered around not just flat in floor
but also tossed around on each others")

Made by `../generator/addons/make_fields.py ../extended_v5`. `preview_fields.png`: levels 0, 4, 9.
- `wedge_field`: 30 tiles, 180 routes. A 3.05 m square packed with wedges (3 x 3 cells of 0.98 m at level 0 -> 6 x 6 of 0.45 m at
  level 9): full wedges, ramps to a plateau and ridges, any of four orientations, 0.05-0.25 m high, 8-30 deg; gaps of 1-3 cm between
  cells and 1-8 trap gaps of 5-12 cm down to the floor. All in the floor raster (meshes `wedge`, role 0).
- `beam_pile`: 30 tiles, 150 routes. A 2.44 m square with 6-18 4x4s of 0.61-1.83 m at any yaw, each laid at rest on the floor
  and the beams under it; 2-10 of them lie on others (flat or slanted, at most 25 deg, tops at most 0.20 -> 0.30 m). Flat beams
  on the floor are in the raster; the others are boxes (in_raster false). `scan_top: true`; `cross_rule: false` (stepping on the
  beams is allowed, so the eval's "went round a 4x4" rule is off on these tiles).
First try (ACP, perfect maps, variant 0, routes 0-2, 2 seeds): wedge_field L0 6 / 6, L4 5 / 6, L9 6 / 6 (wedge side hits 2 -> 12
per route); beam_pile L0 6 / 6, L4 6 / 6, L9 5 / 6 (4x4 side hits 7-16 per route).

Update (user, 2026-11-26: "Give a up and down like ramp as well. 4x4s without anything underneath them as well"):
- `wedge_field`: the field's centre moved to x = 1.2 m; on its approach (route 0 and its reverse, and the turn route) an
  up-and-down ramp 1.4 m wide: a ridge (v0, v2) or up / short flat top / down (v1), 1.4-2.4 m long, 8-22 deg, 0.15 -> 0.40 m high.
- `beam_pile`: a share of the beams (0.15 -> 0.3) is laid across two others (bridges): raised, open space underneath (boxes,
  nothing in the raster under them). The previews now draw the beams as boxes (the old surface drawing showed a solid curtain
  under raised beams that is not in the model).
- `beam_pile` (user, 2026-11-26: "4x4 flat on floor and another one with one side on top of it to get extra height"): 30 -> 50 % of
  the beams lean with one end on a 4x4 lying flat (crossing it 55-90 deg, 32-45 % of their length from their centre) and the other
  end on the floor: slanted 4-15 deg, open space under the raised part. Bridges across two beams 10 -> 20 %.
  `preview_beam_pile.png`: level 4 from low and from above.

## Turns in place (user, 2026-11-26: "Add in place turns")

`../generator/addons/add_turns_in_place.py ../extended_v5` (run after the generators; it rewrites the four new types' json): every
route of stepping_stones, nosed_stairs, wedge_field and beam_pile gets a copy (`kind: "turn_in_place"`) with 1-2 stops at inner
waypoints where the robot turns on the spot to `face_deg` (travel direction +- 60 -> 180 deg by level) and stands 1 s:
`turns_in_place: [{"after_waypoint": k, "face_deg": a}]`. Routes now: stepping_stones 200, nosed_stairs 160, wedge_field 360,
beam_pile 300. Read by x2-perception eval/ladder.py (1 s stand facing face_deg within 20 deg) and ACP tools/import_extended_v5.py.

## Curved routes (user, 2026-11-26, sketches on the route browser: "add these kind of curved routes")

`../generator/addons/add_curved_routes.py ../extended_v5 5` (run last): up to 5 smooth, gamepad-like paths per tile on all 13 types,
2,190 in all: `curve_arc` 549, `curve_S` 419, `curve_U` 404, `curve_loop` 339, `curve_weave` 269, `curve_spiral` 210. A waypoint every
0.35 m; anchored on relief (stairs, wedges, 4x4s, blocks, beside furniture); kept only with 0.28 m to anything tall (0.20 m and
smaller curves in a second pass for corridors and rooms), no step above 0.26 m, start and end standable. The set now has 5,592 routes.

## real_stairs (user, 2026-11-26: a Gaussian-splat scan of a home stairwell, Google Maps screenshots and stair-design references)

Made by `../generator/addons/make_real_stairs.py ../extended_v5` (then add_turns_in_place.py and add_curved_routes.py). 130 tiles:
13 kinds x levels 0-9; 1,445 routes with the turn-in-place and curved ones. The scan and the photos are not in the set; the stairs
are generated from dimensions read off them (the scan `stairs1`: flights of about 7 risers, rise 0.15-0.17 m, run 0.25 m, 1.1 m
between walls, landings 1.1-1.3 m; the mesh is noisy, so these are to a few centimetres).
Kinds: `stairwell` (the scan), `grand_flare` (opera grand stair), `curved_base` (civic hall), `rough_concrete` (hillside alley),
`bleachers`, `trail_timber` (park trail, posts and cables), `roof_seams` (zinc roof), `code_good` (rise 15-18 cm, run 28-30.5 cm,
landing, baluster rails), `steep_bad` (rise to 25.5 cm on a 20-25.5 cm run, no landing, one odd riser), `open_riser_deck` (tread
boards with nothing under them), `patio_wide`, `spiral` (30 deg wedge treads round a post, up to 330 deg), `winder` (three wedge
treads at a quarter turn). Walls, rails, posts, cables, benches and open tread boards are boxes outside the floor raster.
First try (ACP, perfect maps, levels 2 and 6, first seven kinds, 4 walks each): all 4 / 4 except stairwell L6 3 / 4,
bleachers L2 3 / 4 and L6 2 / 4. The six later kinds are not yet tried.

## slopes (2026-11-27)
Ordinary sloping ground with no steps (`generator/addons/make_slopes.py`, seeds 800000 + 100 * level + variant): 50 tiles, five kinds per
level - `driveway` (flat ramp up to a pad and down at another slope, with a cross fall), `cross_slope` (a hillside walked along),
`rolling_hills` (6-10 soft humps), `mound` (one rounded hill with a shoulder), `berms` (2-4 rounded ridges across the path). Typical slope
4-7 deg at level 0 to 11-20 deg at level 9; the ground is in the floor raster and is zero at the tile edge. Each tile also has 2-6 bushes (label `bush`, not in the raster, 0.5-1.0 m tall) at least 0.75 m clear of the base routes: clutter for a camera to see. 810 routes: 280 straight
and diagonal, 280 turn-in-place copies, 250 curved.

## Prop colours: materials.json (user, 2026-11-28: "have texture for them as part of the map props itself")
`materials.json` gives the surface colour and a material name for every box / mesh label of the set (oak treads for
`stair_step`, a painted body for `stair_body`, lumber for the 4x4s, ...). Renderers read it instead of keeping their own table, and
must draw the boxes that are outside the raster (`box_in_raster` false, role > 0): the overhanging boards of nosed_stairs and
real_stairs exist only there. Written by `terrains/generator/addons/write_materials.py <set dir>`; edit the table in that script.
An entry may also carry an optional `texture` {`file`, `size_m`} (an image in the set and the metres one copy covers; `rgba` stays the
fallback): only extended_v5_train has such images so far (the garage stair's block wall); see its README and `render_example.py`.


## gauntlet: waypoints moved off the pillar gaps (2026-11-28)
The straight routes had a waypoint a fixed distance into the pillar section, which lay over a gap between pillars on 29 of 30
tiles (86 waypoints in 79 routes, straight and curved). A robot standing astride the gap was never counted as having reached it.
`terrains/generator/addons/fix_gauntlet_waypoints.py` moved them to the nearest pillar / deck top; the terrain is unchanged.
Gauntlet route scores from before this date are not comparable. Still there: 61 turn-in-place spots on pillars.

## nosed_stairs, open-sided tiles: no routes at the side edges (2026-11-28)
User: "make sure the routes for the open end stairs are not requested at the edges". On the 10 open-sided tiles (v2) the
diagonal route and its turn-in-place copies (20 routes) were moved to at least 0.25 m inside the flight's width, and 38 curved
routes that crossed a side face or ran along a side edge were removed (`terrains/generator/addons/fix_stair_edge_routes.py`;
route indices on those tiles shifted). The other stair kinds still have 85 routes at a side edge (counted, not changed).
