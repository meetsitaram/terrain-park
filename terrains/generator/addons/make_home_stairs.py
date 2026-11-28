"""The home stair with overhanging treads as a switchback, in the two sizes and two surroundings of garage_stairs (user,
2026-11-28: "do we also have the nose stairs similarly - i think that is also a u-shaped, with side rails ... we need similar
sets - with rails, wall - x2 scale and real world scale").

One tile type, `home_stairs`, for the TRAINING set only (extended_v5_train). Sources: the user's two photos of the stair
(2026-11-26: thick pale-oak tread slabs that stick out past the riser and past the open side, oak risers and skirt, a white
painted body under them, black round metal rails parallel to the pitch between thick square timber corner posts, white walls) and the numbers the
earlier generators read off the Gaussian-splat scan of the stairwell and those photos (make_real_stairs.py `stairwell` and
`home_nosed`, make_nosed_stairs.py). Nothing of the photos or the scan is in the set.

    python make_home_stairs.py ../../extended_v5_train       then write_materials.py ../../extended_v5_train

The stair: a flight of 7 risers, a landing, a walked U-turn to the left, a second flight of 7 risers back beside the first, a
top platform. Every tread, the landing and the platform carry a slab (5 cm) that overhangs the riser under it by 3 cm and both
sides of the flight by 3 cm: under each nosing there is an open slot, riser minus slab high and 3 cm deep (a toe swung too low
going up catches under it).

Four tiles (seeds 1100000 + 100 * level + variant, nothing is random):
  home_stairs_robot_scale_wall        L0 v0  every length x 0.684: riser 0.123 m, run 0.185 m. Walls as in the home (user:
                                             "white wall only on one side for the upper stairs section and one side wall
                                             under it and side of lower section"): one wall along the outer side of the
                                             second flight; the white body under the second flight is the first flight's
                                             inner side (no guard there); the first flight's outer side, the second
                                             flight's inner side and the landing's end are open, with the bar guard
  home_stairs_robot_scale_rails_only  L0 v1  no walls: bar guards on both sides of both flights and round the landing
  home_stairs_real_size_wall          L1 v0  riser 0.18 m, run 0.27 m, with the walls
  home_stairs_real_size_rails_only    L1 v1  real size, no walls

From the earlier generators (scan and photos, to a few centimetres): riser 0.18 m (home_nosed 0.165-0.20), run 0.27 m
(0.255-0.29), slab 0.05 m (0.045-0.055), nosing and side overhang 0.03 m (0.02-0.045), 7 risers a flight and 1.1 m between the
walls (the scan). Estimated here: landing and platform 1.10 m deep, 0.10 m between the flights, top rail 0.95 m above the
nosing line, five bars 0.15-0.79 m above it, all black round steel (user: "black round metal rails, but corners are thick 4x4
probably wooden posts"), 4x4 (8.9 cm) timber posts at the corners only (foot and head of each flight, landing and platform corners), walls
0.10 m thick to 1.2 m above the top. Whether the real stair is a U or an L, and where its walls are, is not on the photos.

Collision and raster (make_nosed_stairs.py's convention, with the solid boxes of this map):
  in the raster, role 0: `floor:home_oak` (the oak plank floor of the room: a 2 cm skin over the whole tile, its top flush with
    the ground at z = 0; the shared `ground` label is untouched - a renderer draws this box in place of its own floor);
    solid boxes: `stair_body:home` (white: the columns under the steps, the block under the second
    flight, the landing and the platform, all one slab below the walking surface) and `stair_body:home_riser` (oak: the top
    riser-high block of every step). `stair_zone`: a marker per flight, not geometry.
  not in the raster:
    stair_step:home         role 1  THE WALKING SURFACE: the slabs, full size with their overhang (one size for all treads)
    stair_side:home_wall    role 2  the walls
    stair_side:home_post, stair_side:home_handrail   role 2  the 4x4 corner posts; the black round top rail (box_shape 1)
    stair_side:home_panel   role 2  THE GUARD'S COLLISION SURFACE: 3 cm upright panels over the bar field (one per tread on the
                                    flights, one per span on the level); materials.json draws it almost clear
    stair_side:home_bar     role 2  the black bars (box_shape 1: cylinders along the box's own x), inside the panels:
                                    APPEARANCE ONLY in effect (meta `appearance_only_labels`)
  `height` is the body; `height_top` has the slabs and everything else; tiles carry `scan_top: true`.

Routes: as garage_stairs (0 up both flights, 1 the reverse, 2 / 3 first flight up / down, 4 / 5 second flight up / down), on
the centre lines.
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF
import make_garage_stairs as GS

r4 = MF.r4
SEED0 = 1100000
SIZES = GS.SIZES
KINDS = (("wall", True), ("rails_only", False))
L_STEP, L_BODY, L_RISER, L_ZONE, L_FLOOR = "stair_step:home", "stair_body:home", "stair_body:home_riser", "stair_zone", "floor:home_oak"
L_WALL, L_POST, L_RAIL, L_BAR, L_PANEL = ("stair_side:home_" + k for k in ("wall", "post", "handrail", "bar", "panel"))
LABELS = ["ground", L_FLOOR, L_STEP, L_BODY, L_RISER, L_ZONE, L_WALL, L_POST, L_RAIL, L_BAR, L_PANEL]
REAL = dict(rise=0.18, run=0.27, risers=7, width=1.10, gap=0.10, slab=0.05, nosing=0.03, side_overhang=0.03, handrail=0.95,
            handrail_radius=0.02, bars=(0.15, 0.31, 0.47, 0.63, 0.79), bar_radius=0.0125, post=0.089, post_above_rail=0.05,
            panel=0.03, guard_inset=0.05, wall_thick=0.10, wall_above_top=1.2)


def tile(level, v):
    size, s = SIZES[level]; kind, wall = KINDS[v]
    D = {k: (x * s if isinstance(x, float) else tuple(y * s for y in x) if isinstance(x, tuple) else x) for k, x in REAL.items()}
    rise, run, n, gap, W, tt, nose, side = D["rise"], D["run"], D["risers"], D["gap"], D["width"], D["slab"], D["nosing"], D["side_overhang"]
    Lg = W; e, HH, br = D["guard_inset"], D["handrail"], D["bar_radius"]
    FL = (n - 1) * run
    x0 = -(Lg + FL + Lg) / 2 + Lg; xe = x0 + FL
    ya, yb, Yh = -(W + gap) / 2, (W + gap) / 2, W + gap / 2
    za, zb = n * rise, 2 * n * rise
    B = GS.Build()
    B.solid(-4.0, 4.0, -4.0, 4.0, 0.0, L_FLOOR, z0=-0.02 * s)                        # the oak floor: a skin flush with the ground (z = 0), so `ground` stays as it is
    board = lambda xa, xb, y0, y1, z: B.boxes.append(((xa + xb) / 2, (y0 + y1) / 2, z - tt / 2, (xb - xa) / 2, (y1 - y0) / 2, tt / 2, 0.0, 0.0, L_STEP, 1, False, 0.0, 1.0, 0))
    # ---- body (in the raster): per step a white column and an oak riser block; slabs on top (not in the raster)
    B.solid(x0 - run, xe, yb - W / 2 - gap, yb + W / 2, za, L_BODY)                 # under flight 2
    for k in range(1, n + 1):
        for xa, yc, zf in ((x0 + (k - 1) * run, ya, 0.0), (xe - k * run, yb, za)):   # flight 1 going +x, flight 2 going -x
            top = zf + k * rise - tt; low = zf + max(0.0, (k - 1) * rise - tt)
            if low > zf:
                B.solid(xa, xa + run, yc - W / 2, yc + W / 2, low, L_BODY, z0=zf)
            B.solid(xa, xa + run, yc - W / 2, yc + W / 2, top, L_RISER, z0=low)
        if k < n:
            board(x0 + (k - 1) * run - nose, x0 + k * run, ya - W / 2 - side, ya + W / 2 + side, k * rise)
            board(xe - k * run, xe - (k - 1) * run + nose, yb - W / 2 - side, yb + W / 2 + side, za + k * rise)
    B.solid(xe + run, xe + Lg, -Yh, Yh, za - tt, L_BODY)                             # landing
    B.solid(xe, xe + run, ya + W / 2, Yh, za - tt, L_BODY)
    B.solid(x0 - Lg, x0 - run, yb - W / 2, yb + W / 2, zb - tt, L_BODY)              # top platform
    board(xe - nose, xe + Lg, -Yh - side, Yh + side, za)
    board(x0 - Lg, x0 + nose, yb - W / 2 - side, yb + W / 2 + side, zb)
    B.solid(x0, xe, ya - W / 2, ya + W / 2, za, L_ZONE); B.solid(x0, xe, yb - W / 2, yb + W / 2, zb, L_ZONE, z0=za)
    # ---- guards: 4x4 corner posts, a black round top rail, five black bars parallel to it, a clear panel as the collision surface
    Hp = HH + rise / 2 + D["post_above_rail"]
    hr = D["handrail_radius"]; z_lo, z_hi = D["bars"][0], D["bars"][-1]

    def post(x, y, ztop):
        B.upright(x, y, ztop - Hp, ztop, D["post"], D["post"], L_POST)

    def flight_guard(xa, d, z0, y):
        nl = lambda u: z0 + rise + u * rise / run
        X = lambda u: xa + d * u
        B.bar((X(0), nl(0) + HH - hr), (X(FL), nl(FL) + HH - hr), y, 2 * hr, 2 * hr, L_RAIL, shape=1)
        for o in D["bars"]:
            B.bar((X(0), nl(0) + o), (X(FL), nl(FL) + o), y, 2 * br, 2 * br, L_BAR, shape=1)
        post(X(0.5 * run), y, nl(0.5 * run) + HH + D["post_above_rail"])           # corner posts only: the foot (on the first tread) and the head
        post(X(FL + e), y, nl(FL) + HH + D["post_above_rail"])
        for k in range(1, n):
            um = (k - 0.5) * run
            B.upright(X(um), y, nl(um) + z_lo - rise / 2, nl(um) + z_hi + rise / 2, run, D["panel"], L_PANEL)

    def level_guard(a, b, z, mid=False):
        along_x = abs(a[1] - b[1]) < 1e-9; L = math.dist(a, b); c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2); yaw = 0.0 if along_x else math.pi / 2
        B.boxes.append((c[0], c[1], z + HH - hr, L / 2, hr, hr, yaw, 0.0, L_RAIL, 2, False, 0.0, 1.0, 1))
        for o in D["bars"]:
            B.boxes.append((c[0], c[1], z + o, L / 2, br, br, yaw, 0.0, L_BAR, 2, False, 0.0, 1.0, 1))
        B.upright(c[0], c[1], z + z_lo, z + z_hi, L, D["panel"], L_PANEL, yaw=yaw)
        post(b[0], b[1], z + HH + D["post_above_rail"])
        if mid:
            post(c[0], c[1], z + HH + D["post_above_rail"])

    y1o, y1i, y2i, y2o = ya - W / 2 + e, ya + W / 2 - e, yb - W / 2 + e, yb + W / 2 - e
    xl, xp = xe + Lg - e, x0 - Lg + e
    flight_guard(x0, +1, 0.0, y1o); flight_guard(xe, -1, za, y2i)
    level_guard((xe + e, y1o), (xl, y1o), za)                                        # landing, first flight's side
    level_guard((x0 - e, y2i), (xp, y2i), zb)                                        # platform, inner side
    level_guard((xp, y2i), (xp, y2o), zb)                                            # platform end
    level_guard((xl, y1o), (xl, y2o), za)                                            # landing end: open, guard only
    if wall:                                                                         # user: "white wall only on one side for the upper stairs section
        wt = D["wall_thick"]; wz = zb + D["wall_above_top"]; yw = Yh + side + wt / 2   # and one side wall under it and side of lower section"
        B.upright((x0 - Lg + xe + Lg) / 2, yw, 0.0, wz, FL + 2 * Lg, wt, L_WALL)     # along the outer side of the second flight (platform to landing)
        # the wall under the second flight, which is the first flight's inner side, is the white body block: no guard there
    else:
        flight_guard(x0, +1, 0.0, y1i); flight_guard(xe, -1, za, y2o)
        level_guard((xe + e, y2o), (xl, y2o), za); level_guard((x0 - e, y2o), (xp, y2o), zb)
    # ---- routes
    xs, xm, xt = x0 - 1.0, xe + Lg / 2, x0 - Lg / 2
    up = [(xs, ya), (xm, ya), (xm, yb), (xt, yb)]
    routes = [up, up[::-1], up[:2], up[:2][::-1], up[2:], up[2:][::-1]]
    h, ht = B.rasters()
    cnt = {}
    for b in B.boxes: cnt[b[8]] = cnt.get(b[8], 0) + 1
    sizes = sorted({(round(b[3], 4), round(b[4], 4), round(b[5], 4), b[13] if len(b) > 13 else 0) for b in B.boxes if b[8] not in ("ground", L_ZONE)})
    name = "%s_%s" % (size, kind)
    meta = dict(tile_id="home_stairs_" + name, variant_kind=name, wall=wall, texture_scale=s, scale=size, scale_factor=s, difficulty=round(rise / 0.20, 4),
                seed=SEED0 + 100 * level + v, scan_top=True,
                params={k: (r4(x) if isinstance(x, float) else [r4(y) for y in x] if isinstance(x, tuple) else x) for k, x in D.items()},
                appearance_only_labels=[L_BAR], collision_surface_label=L_PANEL, marker_labels=[L_ZONE],
                realised=dict(primitive_counts=cnt, distinct_box_sizes=len(sizes),
                              stairs=dict(kind=name, scale=size, rise=r4(rise), run=r4(run), risers_per_flight=n, width=r4(W), landing=[r4(Lg), r4(2 * Yh)],
                                          platform=[r4(Lg), r4(W)], landing_z=r4(za), top=r4(zb), handrail=r4(HH), turn="left", nosing=r4(nose),
                                          tread_thickness=r4(tt), side_overhang=r4(side), slot_under_nosing_m=[r4(rise - tt), r4(nose)],
                                          walls=["outer side of the second flight", "under the second flight = inner side of the first flight (the body)"] if wall else [],
                                          clear_between_posts=r4(W - 2 * e - D["post"]), clear_between_bars=r4(W - 2 * e - 2 * br))))
    return meta, h, ht, B.boxes, [], routes


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    MF.LEVELS = len(SIZES)                                             # level = size here (0 robot scale, 1 real size), not difficulty
    try:
        M = MF.write(out, "home_stairs", tile, LABELS, nvar=len(KINDS), seed0=SEED0)
    finally:
        MF.LEVELS = 10
    for m in M:
        print("  %-35s %s, %d boxes, %d distinct sizes" % (m["tile_id"], {k: v for k, v in m["realised"]["stairs"].items() if k in ("rise", "run", "width", "landing_z", "top", "nosing", "clear_between_posts")}, m["n_boxes"], m["realised"]["distinct_box_sizes"]))
