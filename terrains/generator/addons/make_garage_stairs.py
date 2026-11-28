"""Parking-garage stairs (user, 2026-11-28, photos of the concrete stair the Pico stair walks of data/2026-11-28_stairs were
recorded on: "those are parking garage stairs ... model the stairs accordingly including the textures ... include the side brick
wall as well ... get two stairs in the terrain map - one to fit the retargeted x2 steps and another the real size for training").

One tile type, `garage_stairs`, for the TRAINING set only (extended_v5_train). Nothing of the photos is in the set: the geometry
is generated from the dimensions read off them and the two tape measurements.

    python make_garage_stairs.py ../../extended_v5_train       then write_materials.py ../../extended_v5_train

The stair: a switchback. A flight of 9 risers (8 treads, the 9th riser lands on the landing) along a concrete-block wall, a
landing as deep as the base flight is wide, a walked U-turn to the left, and the second flight of 9 risers back beside the first,
its outer side open, up to a top platform. Poured concrete; a yellow anti-slip strip on every nosing and on the landing / top
edges; sage-green steel guards on both sides of both flights and on the open edges of the landing and the platform: square
posts, a top rail, a second rail under it, a bottom rail, vertical pickets between the bottom and the second rail, and a round
handrail on the walking side of every flight guard, with a short level return at both ends.

Four tiles (user, 2026-11-28: "have 4 sets - two at x2 retargetted scale, and 2 at real scale - one of each with bricks next
to the rails and one with just the side rails"); seeds 1000000 + 100 * level + variant, nothing is random:
  garage_stairs_robot_scale_wall        L0 v0  every length x 0.684 (the human-to-X2 ratio of the retarget): riser 0.123 m,
                                               tread 0.212 m - the stair the retargeted X2 stair clips are fitted to; the
                                               block wall beside the guard of the first flight, as photographed
  garage_stairs_robot_scale_rails_only  L0 v1  the same without the wall: guards on both sides of both flights
  garage_stairs_real_size_wall          L1 v0  riser 0.18 m, tread (nosing to nosing) 0.31 m, as measured; with the wall
  garage_stairs_real_size_rails_only    L1 v1  real size without the wall
All four: the wall (if any) on the right of the first flight, the turn to the left, flight width 1.30 m x scale.

What is measured and what is estimated (real size; see ../../extended_v5_train/README.md):
  measured   riser 0.18 m (7 in), tread 0.31 m nosing to nosing, 9 risers a flight, strip 0.10 m (4 in) deep, its front edge
             about 1.5 cm behind the nosing (the two tape photos in data/2026-11-28_stairs/photos)
  estimated  flight width 1.30 m, landing depth = that width, 0.10 m between the flights, guard 1.07 m (42 in) and handrail
             0.90 m above the nosing line, pickets every 0.115 m, posts every 4 treads, wall 0.20 m thick to 2.0 m above the
             landing (its lowest 1.0 m a smooth band), strip 3 mm proud of the tread

Collision and raster (the rules of this map: everything a foot can touch is a solid box; `height` agrees with the boxes that
are in_raster):
  in the raster, role 0, solid boxes from the floor up:
    floor:garage_concrete           the worn concrete floor: a 2 cm skin over the whole tile, top flush with the ground at
                                    z = 0 (the shared `ground` label is untouched; a renderer draws it in place of its floor)
    stair_step:garage               one column per tread (8 a flight, the same 8 sizes in both flights)
    stair_body:garage               the block under the second flight, the landing, the top platform
    stair_step:garage_nosing_strip  the yellow strips: 2 cm thick boxes sunk into the nosing, their top 3 mm (x scale) above
                                    the tread, so the first step up is riser + 3 mm and every other strip-to-strip step is
                                    exactly the riser
    stair_zone                      a marker of where each flight is (for an eval), not geometry: never collide or draw it
  not in the raster, role 2 (thin or open underneath):
    stair_side:garage_wall          the block courses of the wall (materials.json: the concrete_block texture; block size
                                    x the tile's `texture_scale`), on
    stair_side:garage_wall_base     the smooth concrete band under them (floor to 1.0 m x scale)
    stair_side:garage_post / _rail  posts (one size) and the three rails (sloping boxes on the flights)
    stair_side:garage_handrail      the round handrails (box_shape 1: a cylinder along the box's own x, sloping), their level
                                    returns, and the stubs that carry them (boxes)
    stair_side:garage_panel         THE GUARD'S COLLISION SURFACE: 2 cm thick upright panels that fill the picket field (one
                                    per tread on the flights, one per span on the level), so an arm cannot pass between
                                    pickets. materials.json draws it almost clear (alpha 0.10).
    stair_side:garage_picket        the pickets, one size, standing inside the panels: APPEARANCE ONLY in effect (a consumer
                                    that collides the panels may leave the pickets out; the tile meta lists them under
                                    `appearance_only_labels`). The format itself has no visual-only geometry: every box is
                                    collision unless the consumer skips its label.
  `height_top` has the tops of everything; tiles carry `scan_top: true` (as real_stairs).

Routes (6 a tile; every point on the centre line of a flight, the landing or the platform, never closer than 0.25 m to an edge):
  0 up both flights (floor, two waypoints around the landing turn, the platform)   1 the reverse
  2 first flight up   3 first flight down   4 second flight up   5 second flight down
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF

N, RES, C0 = MF.N, MF.RES, MF.C0
GX, GY = MF.GX, MF.GY
r4 = MF.r4
SEED0 = 1000000
ROBOT_SCALE = 0.684
SIZES = (("robot_scale", ROBOT_SCALE), ("real_size", 1.0))
KINDS = (("wall", True), ("rails_only", False))
L_STEP, L_BODY, L_STRIP, L_ZONE, L_FLOOR = "stair_step:garage", "stair_body:garage", "stair_step:garage_nosing_strip", "stair_zone", "floor:garage_concrete"
L_WALL, L_WBASE, L_POST, L_RAIL, L_PICKET, L_PANEL, L_HAND = ("stair_side:garage_" + k for k in ("wall", "wall_base", "post", "rail", "picket", "panel", "handrail"))
LABELS = ["ground", L_FLOOR, L_STEP, L_BODY, L_STRIP, L_ZONE, L_WALL, L_WBASE, L_POST, L_RAIL, L_PICKET, L_PANEL, L_HAND]
# real-size dimensions in metres (all multiplied by the tile's scale)
REAL = dict(rise=0.18, run=0.31, risers=9, width=1.30, gap=0.10, guard=1.07, handrail=0.90, rail_section=0.04, second_rail_drop=0.15,
            bottom_rail=0.10, post=0.05, picket=0.016, picket_pitch=0.115, panel=0.02, guard_inset=0.03, handrail_radius=0.02,
            handrail_offset=0.09, handrail_return=0.20, strip_depth=0.10, strip_setback=0.015, strip_margin=0.08, strip_proud=0.003,
            strip_thick=0.02, wall_thick=0.20, wall_above_landing=2.0, wall_base=1.0, post_every_treads=4)


class Build:
    def __init__(self):
        self.boxes = [(0.0, 0.0, -0.05, 4.0, 4.0, 0.05, 0.0, 0.0, "ground", 0, True)]

    def solid(self, x0, x1, y0, y1, z1, label, z0=0.0):
        """An upright box in the raster (role 0)."""
        self.boxes.append(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2, 0.0, 0.0, label, 0, True))

    def bar(self, a, b, y, w, t, label, shape=0):
        """A bar from a = (x, z) to b = (x, z) (centre line), at y, w wide, t thick; level or sloping. Not in the raster."""
        if a[0] > b[0]:
            a, b = b, a
        L = math.hypot(b[0] - a[0], b[1] - a[1]); p = math.atan2(b[1] - a[1], b[0] - a[0])
        self.boxes.append(((a[0] + b[0]) / 2, y, (a[1] + b[1]) / 2, L / 2, w / 2, t / 2, 0.0, p, label, 2, False, 0.0, 1.0, shape))

    def ybar(self, x, y0, y1, z, w, t, label):
        """A level bar along y (the same box as a bar along x, turned 90 deg, so equal lengths share a size)."""
        self.boxes.append((x, (y0 + y1) / 2, z, abs(y1 - y0) / 2, w / 2, t / 2, math.pi / 2, 0.0, label, 2, False, 0.0, 1.0, 0))

    def upright(self, x, y, z0, z1, sx, sy, label, yaw=0.0):
        self.boxes.append((x, y, (z0 + z1) / 2, sx / 2, sy / 2, (z1 - z0) / 2, yaw, 0.0, label, 2, False, 0.0, 1.0, 0))

    def rasters(self):
        h = np.zeros((N, N), np.float32); ht = None
        for inr in (True, False):
            if not inr:
                ht = h.copy()
            for b in self.boxes[1:]:
                if b[10] != inr or b[8] == L_ZONE:
                    continue
                hx, hy = (b[4], b[3]) if abs(math.sin(b[6])) > 0.5 else (b[3], b[4])
                p = b[7]; ex = hx * math.cos(p) + b[5] * abs(math.sin(p))
                m = (np.abs(GX - b[0]) <= max(ex, RES / 2)) & (np.abs(GY - b[1]) <= max(hy, RES / 2)) if not inr else \
                    (GX >= b[0] - hx - 1e-6) & (GX < b[0] + hx - 1e-6) & (GY >= b[1] - hy - 1e-6) & (GY < b[1] + hy - 1e-6)
                top = b[2] + b[5] if abs(p) < 1e-9 else b[2] + np.tan(p) * (GX[m] - b[0]) + b[5] / math.cos(p)
                tgt = h if inr else ht
                tgt[m] = np.maximum(tgt[m], top)
        return h, ht


def tile(level, v):
    size, s = SIZES[level]; kind, wall = KINDS[v]; wf, mirror = 1.0, False
    D = {k: (x * s if isinstance(x, float) else x) for k, x in REAL.items()}
    rise, run, n, gap = D["rise"], D["run"], D["risers"], D["gap"]
    W = D["width"] * wf; Lg = D["width"]                             # landing and platform as deep as the base flight is wide
    HG, HH, rs, e = D["guard"], D["handrail"], D["rail_section"], D["guard_inset"]
    FL = (n - 1) * run                                                 # first riser to the last nosing
    x0 = -(Lg + FL + Lg) / 2 + Lg; xe = x0 + FL                        # first riser of flight 1; landing edge
    ya, yb, Yh = -(W + gap) / 2, (W + gap) / 2, W + gap / 2            # flight centre lines; half width of the landing
    za, zb = n * rise, 2 * n * rise
    B = Build()
    B.solid(-4.0, 4.0, -4.0, 4.0, 0.0, L_FLOOR, z0=-0.02 * s)                        # the garage floor: a skin flush with the ground (z = 0); `ground` stays as it is
    # ---- concrete (in the raster)
    for k in range(1, n):                                              # flight 1 going +x, flight 2 going -x on its base block
        B.solid(x0 + (k - 1) * run, x0 + k * run, ya - W / 2, ya + W / 2, k * rise, L_STEP)
        B.solid(xe - k * run, xe - (k - 1) * run, yb - W / 2, yb + W / 2, za + k * rise, L_STEP, z0=za)
    B.solid(x0, xe, yb - W / 2 - gap, yb + W / 2, za, L_BODY)           # under flight 2 (and the slot between the flights)
    B.solid(xe, xe + Lg, -Yh, Yh, za, L_BODY)                           # landing
    B.solid(x0 - Lg, x0, yb - W / 2, yb + W / 2, zb, L_BODY)            # top platform
    B.solid(x0, xe, ya - W / 2, ya + W / 2, za, L_ZONE); B.solid(x0, xe, yb - W / 2, yb + W / 2, zb, L_ZONE, z0=za)
    sw, sd, sb, sp, st = W - 2 * D["strip_margin"], D["strip_depth"], D["strip_setback"], D["strip_proud"], D["strip_thick"]
    for k in range(1, n + 1):                                          # strips on every nosing, the landing and platform edges included
        xa = x0 + (k - 1) * run + sb; B.solid(xa, xa + sd, ya - sw / 2, ya + sw / 2, k * rise + sp, L_STRIP, z0=k * rise + sp - st)
        xb = xe - (k - 1) * run - sb; B.solid(xb - sd, xb, yb - sw / 2, yb + sw / 2, za + k * rise + sp, L_STRIP, z0=za + k * rise + sp - st)
    # ---- guards
    Hp = HG + rise / 2                                                 # one post size: flight posts stand on the middle of a tread
    z_top, z_2nd, z_bot = HG - rs / 2, HG - D["second_rail_drop"] - rs / 2, D["bottom_rail"]   # rail centre lines above the nosing line / floor
    pk, pp, pt = D["picket"], D["picket_pitch"], D["panel"]
    hr, ho, hret = D["handrail_radius"], D["handrail_offset"], D["handrail_return"]

    def post(x, y, ztop):
        B.upright(x, y, ztop - Hp, ztop, D["post"], D["post"], L_POST)

    def flight_guard(xa, d, z0, y, yin):
        """Guard along a flight: first riser at xa, going d = +1 / -1, floor z0 at its foot; handrail toward yin (+1 / -1)."""
        nose = lambda u: z0 + rise + u * rise / run                    # the nosing line
        X = lambda u: xa + d * u
        for o in (z_top, z_2nd, z_bot):
            B.bar((X(0), nose(0) + o), (X(FL), nose(FL) + o), y, rs, rs, L_RAIL)
        ks = sorted(set(range(1, n, D["post_every_treads"])))
        for k in ks:
            post(X((k - 0.5) * run), y, nose((k - 0.5) * run) + HG)
        post(X(FL + e), y, nose(FL) + HG)                              # on the landing / platform, shared with its guard
        pu = [(k - 0.5) * run for k in ks]
        i = 0
        while pp / 2 + i * pp < FL:
            u = pp / 2 + i * pp; i += 1
            if min(abs(u - q) for q in pu) > D["post"] / 2 + pk:
                B.upright(X(u), y, nose(u) + z_bot, nose(u) + z_2nd, pk, pk, L_PICKET)
        for k in range(1, n):                                          # the collision surface: one upright panel per tread
            um = (k - 0.5) * run
            B.upright(X(um), y, nose(um) + z_bot - rise / 2, nose(um) + z_2nd + rise / 2, run, pt, L_PANEL)
        yh = y + yin * ho
        B.bar((X(0), nose(0) + HH), (X(FL), nose(FL) + HH), yh, 2 * hr, 2 * hr, L_HAND, shape=1)
        B.bar((X(-hret), nose(0) + HH), (X(0), nose(0) + HH), yh, 2 * hr, 2 * hr, L_HAND, shape=1)
        B.bar((X(FL), nose(FL) + HH), (X(FL + hret), nose(FL) + HH), yh, 2 * hr, 2 * hr, L_HAND, shape=1)
        for k in ks + [n - 1]:                                         # stubs from the guard to the handrail
            u = (k - 0.5) * run
            B.upright(X(u), y + yin * ho / 2, nose(u) + HH - hr / 2, nose(u) + HH + hr / 2, hr, ho, L_HAND)

    def level_guard(a, b, z, mid=False):
        """Guard on a level edge from a to b (plan points, along x or along y), floor z. Posts at b (and the middle)."""
        along_x = abs(a[1] - b[1]) < 1e-9; L = math.dist(a, b)
        for o in (z_top, z_2nd, z_bot):
            if along_x:
                B.bar((a[0], z + o), (b[0], z + o), a[1], rs, rs, L_RAIL)
            else:
                B.ybar(a[0], a[1], b[1], z + o, rs, rs, L_RAIL)
        c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        B.upright(c[0], c[1], z + z_bot, z + z_2nd, L, pt, L_PANEL, yaw=0.0 if along_x else math.pi / 2)
        post(b[0], b[1], z + HG)
        if mid:
            post(c[0], c[1], z + HG)
        m = max(1, int(round(L / pp)))
        for i in range(1, m):
            q = (a[0] + (b[0] - a[0]) * i / m, a[1] + (b[1] - a[1]) * i / m)
            if not (mid and math.dist(q, c) < D["post"] / 2 + pk):
                B.upright(q[0], q[1], z + z_bot, z + z_2nd, pk, pk, L_PICKET)

    y1o, y1i, y2i, y2o = ya - W / 2 + e, ya + W / 2 - e, yb - W / 2 + e, yb + W / 2 - e
    flight_guard(x0, +1, 0.0, y1o, +1); flight_guard(x0, +1, 0.0, y1i, -1)
    flight_guard(xe, -1, za, y2i, +1); flight_guard(xe, -1, za, y2o, -1)
    xl, xp = xe + Lg - e, x0 - Lg + e
    level_guard((xe + e, y1o), (xl, y1o), za); level_guard((xe + e, y2o), (xl, y2o), za)       # landing sides
    level_guard((xl, y1o), (xl, y2o), za, mid=True)                                             # landing end
    post(xl, y1o, za + HG)
    level_guard((x0 - e, y2o), (xp, y2o), zb); level_guard((x0 - e, y2i), (xp, y2i), zb)        # platform sides
    for o in (z_top, z_2nd, z_bot):                                                              # platform end: the side spans' size
        B.ybar(xp, yb - (Lg - 2 * e) / 2, yb + (Lg - 2 * e) / 2, zb + o, rs, rs, L_RAIL)
    B.upright(xp, yb, zb + z_bot, zb + z_2nd, Lg - 2 * e, pt, L_PANEL, yaw=math.pi / 2)
    m = max(1, int(round((W - 2 * e) / pp)))
    for i in range(1, m):
        B.upright(xp, y2i + (y2o - y2i) * i / m, zb + z_bot, zb + z_2nd, pk, pk, L_PICKET)
    if wall:                                                           # block wall along flight 1's outer side and its landing
        wt = D["wall_thick"]
        B.upright((x0 + xe + Lg) / 2, ya - W / 2 - wt / 2, 0.0, D["wall_base"], FL + Lg, wt, L_WBASE)        # smooth concrete band
        B.upright((x0 + xe + Lg) / 2, ya - W / 2 - wt / 2, D["wall_base"], za + D["wall_above_landing"], FL + Lg, wt, L_WALL)   # block courses
    # ---- routes (centre lines; the landing turn is walked through two waypoints)
    xs, xm, xt = x0 - 1.0, xe + Lg / 2, x0 - Lg / 2
    up = [(xs, ya), (xm, ya), (xm, yb), (xt, yb)]
    routes = [up, up[::-1], up[:2], up[:2][::-1], up[2:], up[2:][::-1]]
    boxes = B.boxes
    if mirror:
        boxes = [b[:1] + (-b[1],) + b[2:6] + (-b[6],) + b[7:] for b in boxes]
        routes = [[(x, -y) for x, y in R] for R in routes]
        B.boxes = boxes
    h, ht = B.rasters()
    cnt = {}
    for b in boxes: cnt[b[8]] = cnt.get(b[8], 0) + 1
    sizes = sorted({(round(b[3], 4), round(b[4], 4), round(b[5], 4), b[13] if len(b) > 13 else 0) for b in boxes if b[8] not in ("ground", L_ZONE)})
    meta = dict(tile_id="garage_stairs_%s_%s" % (size, kind), variant_kind="%s_%s" % (size, kind), wall=wall, texture_scale=s, scale=size, scale_factor=s, difficulty=round(rise / 0.20, 4), seed=SEED0 + 100 * level + v, scan_top=True,
                params={k: (r4(x) if isinstance(x, float) else x) for k, x in D.items()},
                appearance_only_labels=[L_PICKET], collision_surface_label=L_PANEL, marker_labels=[L_ZONE],
                realised=dict(primitive_counts=cnt, distinct_box_sizes=len(sizes),
                              stairs=dict(kind="%s_%s" % (size, kind), scale=size, rise=r4(rise), run=r4(run), risers_per_flight=n, width=r4(W), landing=[r4(Lg), r4(2 * Yh)],
                                          platform=[r4(Lg), r4(W)], landing_z=r4(za), top=r4(zb), guard=r4(HG), handrail=r4(HH), turn="right" if mirror else "left",
                                          wall=("left" if mirror else "right") if wall else None, wall_top=r4(za + D["wall_above_landing"]) if wall else None,
                                          clear_between_handrails=r4(W - 2 * (e + ho + hr)))))
    return meta, h, ht, boxes, [], routes


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    MF.LEVELS = len(SIZES)                                             # level = size here (0 robot scale, 1 real size), not difficulty
    try:
        M = MF.write(out, "garage_stairs", tile, LABELS, nvar=len(KINDS), seed0=SEED0)
    finally:
        MF.LEVELS = 10
    for m in M:
        print("  %-37s %-11s %-23s %s, %d boxes, %d distinct sizes" % (m["tile_id"], m["scale"], m["variant_kind"],
              {k: v for k, v in m["realised"]["stairs"].items() if k in ("rise", "run", "width", "landing_z", "top", "turn", "wall")}, m["n_boxes"], m["realised"]["distinct_box_sizes"]))
