"""SUPERSEDED 2026-11-27 by make_stepping_stones_v2.py (the user: "more like a laid path, not even gaps big enough for the foot
to get stuck in there"). Kept for the copy step (extended_v4k -> extended_v5) and as the record of the first design.

Stepping stones over a drop (user, 2026-11-26): "blocks placed near enough to take steps by the robot but so high above
floor that any small mistakes can be fatal for the robot as it falls deep down and fail - this demands really high quality model".

One new tile type, `stepping_stones`, in the extended_v1 format (README there), written next to a copy of extended_v4k:

    python make_stepping_stones.py ../../extended_v4k ../../extended_v5      # extended_v5 = extended_v4k + stepping_stones

Tile (8 x 8 m, frame as extended_v1): the whole tile is a pit (floor z = 0). A start platform (x -3.9 .. -2.4) and an end
platform (x 2.4 .. 3.9), both 1.6 m wide, stand at the deck height H; between them a path of square-topped pillars ("stones")
at about H, separated by open gaps down to the pit floor. Everything is in the floor raster (pillars rest on the pit floor).
Five variants per level (user, 2026-11-26, after the first three: "Not just gaps but also add height variation to climb up
and go down with winding turns"):
  v0 single_file    one line of stones, small sideways offsets
  v1 two_rows       a left and a right row, staggered like footprints (one foot per row)
  v2 zigzag         one line that swings sideways from stone to stone (sideways steps)
  v3 winding        a path that turns from stone to stone (S and U bends), moderate ups and downs
  v4 winding_climb  winding, in runs of 2-5 stones that climb and then go down (up to 0.22 m a stone at level 9)
v0-v2 also step up and down from stone to stone (0 at level 0, up to 0.15 m at level 9); the end platform stands at the
height of the last stone. Routes: start platform -> stone centres -> end platform, and the reverse.
Seeds 100000 + 100 * level + variant.

The X2 sole's contact points span 0.205 m (x -0.065 .. 0.139) by 0.12 m (y +-0.06); at level 9 a stone top is 0.30 x 0.26 m.
"""
import json
import math
import pathlib
import shutil
import sys

import numpy as np

LEVELS, TILE, RES, N = 10, 8.0, 0.02, 400
C0 = -TILE / 2 + RES / 2
KINDS = ("single_file", "two_rows", "zigzag", "winding", "winding_climb")
LABELS = ["ground", "platform", "stone"]
X_START, X_END = -2.4, 2.4                              # platform edges facing the stones
PLAT_W = 1.6


def lerp(a, b, d):
    return a + (b - a) * d


def params(d):
    r = lambda x: round(float(x), 4)
    return dict(drop_m=r(lerp(0.40, 1.20, d)), stone_len_m=r(lerp(0.55, 0.30, d)), stone_wid_m=r(lerp(0.55, 0.26, d)),
                size_jitter=0.10, gap_m=r(lerp(0.05, 0.20, d)), gap_jitter_m=0.03, top_jitter_m=r(lerp(0.0, 0.10, d)),
                yaw_jitter_deg=r(lerp(0.0, 20.0, d)), lateral_jitter_m=r(lerp(0.0, 0.10, d)),
                two_rows_half_spacing_m=r(lerp(0.12, 0.16, d)), zigzag_swing_m=r(lerp(0.06, 0.20, d)),
                step_updown_m=r(lerp(0.0, 0.15, d)), winding_step_m=r(lerp(0.02, 0.12, d)), climb_step_m=r(lerp(0.06, 0.22, d)),
                climb_run_stones=[2, 5], turn_max_deg=r(lerp(15.0, 40.0, d)), top_range_m=[-0.35, 0.45])


def updown(n, step, H, rng, runs=False):
    """Stone top heights: a walk of up / down steps around the deck height H (runs: 2-5 steps the same way, a climb then a
    descent), kept between H - 0.35 and H + 0.45 m and at least 0.30 m above the pit floor."""
    lo, hi = max(0.30, H - 0.35), H + 0.45
    tops, z, sgn, left = [], H, 1, 0
    for k in range(n):
        if runs:
            if left == 0:
                sgn, left = -sgn if k else (1 if rng.random() < 0.6 else -1), int(rng.integers(2, 6))
            dz = sgn * step * rng.uniform(0.7, 1.0); left -= 1
        else:
            dz = rng.uniform(-1, 1) * step
        if not lo <= z + dz <= hi:
            dz, sgn = -dz, -sgn
        z = float(np.clip(z + dz, lo, hi)); tops.append(z)
    return tops


def winding(d, rng, climb):
    """A path of stones from the start platform's edge that turns from stone to stone, kept inside the tile and off itself;
    ends with a 1.0 x 1.0 m platform. Returns stones, end platform."""
    p = params(d)
    H = p["drop_m"]
    for attempt in range(200):
        x, y, hd, out = X_START, 0.0, 0.0, []
        for k in range(22):
            sx = p["stone_len_m"] * rng.uniform(1 - p["size_jitter"], 1 + p["size_jitter"])
            sy = p["stone_wid_m"] * rng.uniform(1 - p["size_jitter"], 1 + p["size_jitter"])
            if k:
                hd += math.radians(rng.uniform(-1, 1) * p["turn_max_deg"])
                cx_, cy_ = x + 0.6 * math.cos(hd), y + 0.6 * math.sin(hd)
                if abs(cy_) > 2.6 or cx_ > 3.0 or cx_ < -1.9:            # steer back toward the middle of the tile
                    hd += math.copysign(math.radians(p["turn_max_deg"]), math.sin(math.atan2(-y, 1.5 - x) - hd))
            g = max(0.04, p["gap_m"] + rng.uniform(-1, 1) * p["gap_jitter_m"])
            prev = out[-1][2] / 2 if out else 0.0
            x, y = x + (prev + g + sx / 2) * math.cos(hd), y + (prev + g + sx / 2) * math.sin(hd)
            yaw = hd + math.radians(rng.uniform(-1, 1) * p["yaw_jitter_deg"] * 0.5)
            if abs(x) > 3.4 or abs(y) > 3.4 or any(math.hypot(x - q[0], y - q[1]) < 0.75 for q in out[:-2]) or (x < X_START + 0.3 and abs(y) < PLAT_W / 2 + 0.3):
                break
            out.append((x, y, sx, sy, yaw, 0.0))
        ok = False
        while len(out) >= 9 and not ok:                   # drop stones from the end until the end platform fits
            hd = out[-1][4] if len(out) < 2 else math.atan2(out[-1][1] - out[-2][1], out[-1][0] - out[-2][0])
            ex = out[-1][0] + (out[-1][2] / 2 + p["gap_m"] + 0.5) * math.cos(hd)
            ey = out[-1][1] + (out[-1][2] / 2 + p["gap_m"] + 0.5) * math.sin(hd)
            ok = max(abs(ex), abs(ey)) <= 3.4 and not any(math.hypot(ex - q[0], ey - q[1]) < 0.9 for q in out[:-1]) \
                and not (ex < X_START + 0.6 and abs(ey) < PLAT_W / 2 + 0.6)
            if not ok:
                out.pop()
        if not ok:
            continue
        tops = updown(len(out), p["climb_step_m"] if climb else p["winding_step_m"], H, rng, runs=climb)
        out = [(q[0], q[1], q[2], q[3], q[4], t) for q, t in zip(out, tops)]
        return out, (ex, ey, 1.0, 1.0, hd, tops[-1])
    raise RuntimeError("no winding path")


def stones_for(kind, d, rng):
    p = params(d)
    H = p["drop_m"]
    out = []                                             # (cx, cy, sx, sy, yaw, top)
    def one(x_lo, y):
        sx = p["stone_len_m"] * rng.uniform(1 - p["size_jitter"], 1 + p["size_jitter"])
        sy = p["stone_wid_m"] * rng.uniform(1 - p["size_jitter"], 1 + p["size_jitter"])
        yaw = math.radians(rng.uniform(-1, 1) * p["yaw_jitter_deg"])
        ex = abs(sx / 2 * math.cos(yaw)) + abs(sy / 2 * math.sin(yaw))     # half extent along x after the turn
        top = H + rng.uniform(-1, 1) * p["top_jitter_m"]
        return (x_lo + ex, y, sx, sy, yaw, top), ex
    gap = lambda: max(0.04, p["gap_m"] + rng.uniform(-1, 1) * p["gap_jitter_m"])
    if kind == "two_rows":
        for side, x0 in ((1, X_START + gap()), (-1, X_START + gap() + p["stone_len_m"] * 0.5)):
            x = x0
            while True:
                y = side * p["two_rows_half_spacing_m"] + rng.uniform(-1, 1) * p["lateral_jitter_m"] * 0.5
                s, ex = one(x, y)
                if s[0] + ex > X_END - 0.04:
                    break
                out.append(s)
                x = s[0] + ex + gap()
        return sorted(out, key=lambda s: s[0])
    x, k = X_START + gap(), 0
    while True:
        if kind == "zigzag":
            y = (1 if k % 2 else -1) * p["zigzag_swing_m"] + rng.uniform(-1, 1) * p["lateral_jitter_m"] * 0.5
        else:
            y = rng.uniform(-1, 1) * p["lateral_jitter_m"]
        s, ex = one(x, y)
        if s[0] + ex > X_END - 0.04:
            break
        out.append(s)
        x = s[0] + ex + gap()
        k += 1
    return out


def raster(boxes):
    xs = C0 + RES * np.arange(N)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    h = np.zeros((N, N), np.float32)
    for (cx, cy, sx, sy, yaw, top) in boxes:
        c, s = math.cos(yaw), math.sin(yaw)
        u = (X - cx) * c + (Y - cy) * s
        v = -(X - cx) * s + (Y - cy) * c
        m = (np.abs(u) <= sx / 2) & (np.abs(v) <= sy / 2)
        h[m] = np.maximum(h[m], top)
    return h


def tile(level, variant):
    d = level / (LEVELS - 1)
    kind = KINDS[variant]
    seed = 100000 + 100 * level + variant
    rng = np.random.default_rng(seed)
    p = params(d)
    H = p["drop_m"]
    plats = [((-3.9 + X_START) / 2, 0.0, X_START + 3.9, PLAT_W, 0.0, H), ((3.9 + X_END) / 2, 0.0, 3.9 - X_END, PLAT_W, 0.0, H)]
    if kind.startswith("winding"):
        stones, endp = winding(d, rng, kind == "winding_climb")
        plats[1] = endp
    else:
        stones = stones_for(kind, d, rng)
        if kind == "two_rows":                           # one height per pair along the walk: tops follow x
            tz = updown(len(stones) // 2 + 2, p["step_updown_m"], H, rng)
            stones = [(*q[:5], tz[min(len(tz) - 1, k // 2)]) for k, q in enumerate(stones)]
        else:
            stones = [(*q[:5], t) for q, t in zip(stones, updown(len(stones), p["step_updown_m"], H, rng))]
        e = plats[1]; plats[1] = (*e[:5], stones[-1][5])
    h = raster(plats + stones)
    # route: start on the start platform, every stone centre, end on the end platform (and the reverse)
    end = (plats[1][0], plats[1][1]) if kind.startswith("winding") else (3.2, 0.0)
    pts = [(-3.2, 0.0)] + [(q[0], q[1]) for q in stones] + [end]
    if kind == "two_rows":                               # the route's centre line between the rows
        pts = [(-3.2, 0.0), (X_START - 0.2, 0.0), (X_END + 0.2, 0.0), (3.2, 0.0)]
    def route(P, idx):
        P = [tuple(map(float, q)) for q in P]
        yaw = math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0])
        L = float(sum(math.dist(a, b) for a, b in zip(P[:-1], P[1:])))
        zs = [float(h[int(round((x - C0) / RES)), int(round((y - C0) / RES))]) for x, y in P]
        return dict(source_index=idx, start=[P[0][0], P[0][1], yaw], waypoints=[list(q) for q in P[1:]], target=list(P[-1]),
                    length_m=round(L, 3), z=zs, clearance_m=[9.99] * len(P), min_clearance_along_route_m=9.99)
    routes = [route(pts, 0), route(pts[::-1], 1)]
    gaps = [round(float(math.dist(a[:2], b[:2]) - a[2] / 2 - b[2] / 2), 3) for a, b in zip(stones[:-1], stones[1:])] if kind != "two_rows" else []
    steps = [round(float(b[5] - a[5]), 3) for a, b in zip([(0, 0, 0, 0, 0, H)] + stones, stones)]
    boxes = [(0.0, 0.0, TILE, TILE, 0.0, 0.0, 0)] + [(*q, 1) for q in plats] + [(*q, 2) for q in stones]
    meta = dict(tile_id="stepping_stones_L%d_v%d" % (level, variant), type="stepping_stones", level=level, difficulty=round(d, 4), seed=seed,
                variant=variant, variant_kind=kind, size_m=[TILE, TILE], resolution_m=RES, shape=[N, N], origin=[0.0, 0.0, 0.0],
                cell0_center=[C0, C0], params=p,
                realised=dict(primitive_counts=dict(ground=1, platform=2, stone=len(stones)), drop_m=H,
                              stone_tops_m=[round(float(s[5]), 3) for s in stones], stone_sizes_m=[[round(s[2], 3), round(s[3], 3)] for s in stones],
                              gaps_m=gaps, height_steps_m=steps, max_step_m=round(max(map(abs, steps)), 3), min_stone_top_m=[round(min(s[2] for s in stones), 3), round(min(s[3] for s in stones), 3)]),
                n_boxes=len(boxes), n_meshes=0, floor_height_range_m=[0.0, round(float(h.max()), 4)], top_height_max_m=round(float(h.max()), 4),
                spawns=[dict(x=-3.2, y=0.0, yaw=0.0, z=round(H, 4), clearance_m=9.99, floor_range_r20_m=0.0, source="generator",
                             note="start platform, facing the stones", clearance_props_m=1000.0)],
                spawns_rejected=[], routes=routes, targets=[list(pts[-1])], raw_targets_unchecked=[])
    return meta, h, boxes


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():                              # extended_v4k unchanged
        if f.is_file():
            shutil.copy2(f, out / f.name)
    metas, hs, B = [], [], []
    box_start = [0]
    for level in range(LEVELS):
        for v in range(len(KINDS)):
            m, h, boxes = tile(level, v)
            m["npz"], m["index"] = "stepping_stones.npz", len(metas)
            metas.append(m); hs.append(h); B += boxes; box_start.append(len(B))
    B = np.array(B, np.float64)
    cx, cy, sx, sy, yaw, top, lab = B.T
    ground = lab == 0
    cz = np.where(ground, -0.05, top / 2); hz = np.where(ground, 0.05, top / 2)
    quat = np.stack((np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)), 1)
    H = np.stack(hs)
    np.savez_compressed(out / "stepping_stones.npz",
        height=H, height_top=H, obstacle_mask=np.zeros(H.shape, bool),
        tile_level=np.array([m["level"] for m in metas], np.int32), tile_difficulty=np.array([m["difficulty"] for m in metas]),
        tile_seed=np.array([m["seed"] for m in metas], np.int32), tile_variant=np.array([m["variant"] for m in metas], np.int32),
        tile_id=np.array([m["tile_id"] for m in metas]), resolution=np.float32(RES), size=np.array([TILE, TILE], np.float32),
        cell0_center=np.array([C0, C0], np.float32), labels=np.array(LABELS),
        box_start=np.array(box_start, np.int32), box_center=np.stack((cx, cy, cz), 1).astype(np.float32),
        box_half=np.stack((sx / 2, sy / 2, hz), 1).astype(np.float32), box_quat=quat.astype(np.float32), box_yaw=yaw.astype(np.float32),
        box_upright=np.ones(len(B), bool), box_role=np.zeros(len(B), np.uint8), box_in_raster=np.ones(len(B), bool),
        box_label=lab.astype(np.int16), box_gen_group=(lab > 0).astype(np.uint8),
        mesh_start=np.zeros(len(metas) + 1, np.int32), mesh_vert_start=np.zeros(1, np.int32), mesh_face_start=np.zeros(1, np.int32),
        mesh_vertices=np.zeros((0, 3), np.float32), mesh_faces=np.zeros((0, 3), np.int32), mesh_role=np.zeros(0, np.uint8),
        mesh_in_raster=np.zeros(0, bool), mesh_label=np.zeros(0, np.int16), mesh_gen_group=np.zeros(0, np.uint8),
        mesh_aabb_center=np.zeros((0, 3), np.float32), mesh_aabb_half=np.zeros((0, 3), np.float32))
    json.dump(dict(type="stepping_stones", npz="stepping_stones.npz", n_tiles=len(metas), labels=LABELS, tiles=metas),
              open(out / "stepping_stones.json", "w"), indent=1)
    print("%d stepping_stones tiles, %d routes -> %s" % (len(metas), sum(len(m["routes"]) for m in metas), out))
    for m in metas:
        r = m["realised"]
        if m["level"] in (0, 4, 9):
            print("L%d %-13s drop %.2f m, %2d stones, smallest top %s m, gaps %s, largest up/down step %.2f m, tops %.2f-%.2f m" % (
                m["level"], m["variant_kind"], r["drop_m"], r["primitive_counts"]["stone"], r["min_stone_top_m"],
                ("%.2f-%.2f" % (min(r["gaps_m"]), max(r["gaps_m"]))) if r["gaps_m"] else "-", r["max_step_m"], min(r["stone_tops_m"]), max(r["stone_tops_m"])))


if __name__ == "__main__":
    main(*sys.argv[1:3])
