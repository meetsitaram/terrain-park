"""Messy areas of loose parts (user, 2026-11-26, pictures of a yard of tiles, pavers and blocks and of a hall of timber offcuts:
"create these kind of messy area section - lose parts that can roll or move around - add real weights").

Tile type `loose_debris`: a 4.4 x 4.4 m area in the middle of the tile strewn with objects that are NOT fixed: each is a box
(or a cylinder that rolls) with its real mass, lying on the floor or on the pieces under it. In the files they are boxes with
`in_raster` false, label `loose:<what>`, and three extra arrays: `box_mass` (kg; 0 = fixed), `box_friction`, `box_shape`
(0 box, 1 cylinder along the box's own x). The floor raster is flat; `height_top` has the pieces as they start. A simulator
gives each its own free body (x2-perception eval/x2.py does); where that is not possible they can be used as fixed bumps.
Four kinds per level (seeds 600000 + 100 * level + variant), 22 -> 80 pieces by level:
  v0 tile_yard    floor tiles (20-45 cm, 8-12 mm, 2,300 kg/m3: a 30 cm tile is 2 kg) singly and in stacks of 2-8, shards,
                  laminate planks (850 kg/m3)
  v1 paver_yard   concrete pavers (20 x 10 x 6 cm 2.6 kg, 30 x 30 x 5, 40 x 20 x 8), bricks (2.7 kg), hollow blocks (39 x 19 x 19 cm,
                  13 kg), in rows, stacks and singly
  v2 timber_yard  offcuts of 2x4, 4x4, 4x6 and 6x6 (0.2-1.8 m, 500 kg/m3: 1.8 m of 4x4 is 7 kg), short blocks, round posts that roll
  v3 mixed        all of these, with pipes and round posts that roll (radius 3-8 cm, 0.3-1.2 m)
A piece is put down flat at the height of the highest thing under its footprint, so pieces overlap and overhang; they settle
(tilt, slide, roll) when the simulation starts and when the robot steps on or kicks them.

    python make_debris.py ../../extended_v5      then add_turns_in_place.py and add_curved_routes.py (types: loose_debris)
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF

lerp, r4, GX, GY = MF.lerp, MF.r4, MF.GX, MF.GY
N = 400
KINDS = ("tile_yard", "paver_yard", "timber_yard", "mixed")
WHAT = ["tile", "shard", "plank", "paver", "brick", "block", "timber", "offcut", "pipe", "post"]
LABELS = ["ground"] + ["loose:" + w for w in WHAT]
AREA = 2.2                                                # half side of the strewn area
# what: (density kg/m3 or None, friction)
MAT = dict(tile=(2300, 0.6), shard=(2300, 0.6), plank=(850, 0.5), paver=(2200, 0.8), brick=(1900, 0.8), block=(923, 0.8), timber=(500, 0.6),
           offcut=(500, 0.6), pipe=(None, 0.4), post=(600, 0.6))


def piece(what, rng):
    """(sx, sy, sz, shape) of one piece, lying flat (cylinders along x)."""
    U = rng.uniform
    if what == "tile":
        a = U(0.20, 0.45); return a, a * rng.choice((1.0, 1.0, 0.5)), U(0.008, 0.012), 0
    if what == "shard": return U(0.05, 0.15), U(0.04, 0.12), U(0.008, 0.012), 0
    if what == "plank": return U(0.6, 1.2), U(0.12, 0.20), U(0.008, 0.012), 0
    if what == "paver": return [(0.20, 0.10, 0.06), (0.30, 0.30, 0.05), (0.40, 0.20, 0.08)][int(rng.integers(3))] + (0,)
    if what == "brick": return 0.215, 0.1025, 0.065, 0
    if what == "block": return 0.39, 0.19, 0.19, 0
    if what == "timber":
        w, h = [(0.089, 0.038), (0.089, 0.089), (0.14, 0.089), (0.14, 0.14)][int(rng.integers(4))]; return U(0.5, 1.8), w, h, 0
    if what == "offcut":
        w, h = [(0.089, 0.089), (0.14, 0.089), (0.14, 0.14)][int(rng.integers(3))]; return U(0.10, 0.35), w, h, 0
    if what == "pipe": r = U(0.03, 0.06); return U(0.4, 1.2), 2 * r, 2 * r, 1
    r = U(0.04, 0.08); return U(0.3, 1.0), 2 * r, 2 * r, 1                      # round post


def mass_of(what, sx, sy, sz, shape):
    rho = MAT[what][0]
    if what == "pipe":                                                          # PVC pressure pipe, 8 mm wall, 1,400 kg/m3
        r = sy / 2; return 1400 * math.pi * (r * r - (r - 0.008) ** 2) * sx
    return rho * (math.pi * (sy / 2) ** 2 * sx if shape else sx * sy * sz)


def tile(level, v):
    kind = KINDS[v]; d = level / 9; rng = np.random.default_rng(600000 + 100 * level + v)
    n_target = int(round(lerp(22, 80, d)))
    mix = dict(tile_yard=dict(tile=0.55, shard=0.25, plank=0.20), paver_yard=dict(paver=0.5, brick=0.25, block=0.25), timber_yard=dict(timber=0.55, offcut=0.35, post=0.10),
               mixed=dict(tile=0.15, shard=0.08, plank=0.07, paver=0.15, brick=0.08, block=0.08, timber=0.17, offcut=0.10, pipe=0.06, post=0.06))[kind]
    names, probs = list(mix), np.array(list(mix.values())) / sum(mix.values())
    top = np.zeros((N, N), np.float32); boxes = [(0.0, 0.0, -0.05, 4.0, 4.0, 0.05, 0.0, 0.0, "ground", 0, True)]
    count = {}; total = 0.0

    def put(what, x, y, yaw, size):
        nonlocal total
        sx, sy, sz, shape = size
        c, s = math.cos(yaw), math.sin(yaw); u = (GX - x) * c + (GY - y) * s; w = -(GX - x) * s + (GY - y) * c
        m = (np.abs(u) <= sx / 2) & (np.abs(w) <= sy / 2)
        if not m.any(): return None
        z0 = float(top[m].max()) + 0.003
        if z0 + sz > lerp(0.30, 0.45, d): return None                           # keep the heap low: two to three pieces
        top[m] = z0 + sz
        mass = mass_of(what, sx, sy, sz, shape)
        boxes.append((x, y, z0 + sz / 2, sx / 2, sy / 2, sz / 2, yaw, 0.0, "loose:" + what, 1, False, mass, MAT[what][1], shape))
        count[what] = count.get(what, 0) + 1; total += mass
        return z0 + sz

    tries = 0
    while len(boxes) - 1 < n_target and tries < 2000:
        tries += 1
        what = str(rng.choice(names, p=probs)); x, y, yaw = rng.uniform(-AREA, AREA), rng.uniform(-AREA, AREA), rng.uniform(0, math.pi)
        size = piece(what, rng)
        if what in ("tile", "paver", "brick") and rng.random() < 0.35:          # a stack, each piece shifted and turned a little
            for k in range(int(rng.integers(2, 9 if what == "tile" else 5))):
                if len(boxes) - 1 >= n_target or put(what, x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02), yaw + rng.uniform(-0.12, 0.12), size) is None: break
        else:
            put(what, x, y, yaw, size)
    h = np.zeros((N, N), np.float32)
    E = AREA + 1.2
    routes = [[(-E, 0.0), (0.0, 0.0), (E, 0.0)], [(0.0, -E), (0.0, 0.0), (0.0, E)], [(-E * 0.8, -E * 0.8), (0.0, 0.0), (E * 0.8, E * 0.8)], [(-E, 1.0), (0.5, 0.8), (0.8, -E)]]
    routes += [routes[0][::-1], routes[1][::-1]]
    masses = [b[11] for b in boxes[1:]]
    meta = dict(variant_kind=kind, scan_top=True, cross_rule=False, loose=True,
                params=dict(pieces=n_target, area_m=2 * AREA, heap_max_m=r4(lerp(0.30, 0.45, d)), densities_kg_m3={k: v[0] for k, v in MAT.items()}, friction={k: v[1] for k, v in MAT.items()}),
                realised=dict(primitive_counts=dict(ground=1, **{"loose:" + k: v for k, v in count.items()}), pieces=len(boxes) - 1, total_mass_kg=r4(total),
                              lightest_kg=r4(min(masses)), heaviest_kg=r4(max(masses)), highest_m=r4(top.max()), rolling=count.get("pipe", 0) + count.get("post", 0)))
    return meta, h, top, boxes, [], routes


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    M = MF.write(out, "loose_debris", tile, LABELS, nvar=len(KINDS), seed0=600000)
    for m in M:
        if m["level"] in (0, 5, 9):
            r = m["realised"]; print("  L%d %-12s %2d pieces, %5.1f kg in all (%.2f-%.1f kg each), highest %.2f m, rolling %d  %s" % (
                m["level"], m["variant_kind"], r["pieces"], r["total_mass_kg"], r["lightest_kg"], r["heaviest_kg"], r["highest_m"], r["rolling"],
                {k[6:]: v for k, v in r["primitive_counts"].items() if k != "ground"}))
