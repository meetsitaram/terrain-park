"""Stairs with overhanging treads (user, 2026-11-26, photos of a home stair: "add these kind of stairs as well to our extended
terrain map - there is an extended edge where robot can easily trip").

Each tread is a solid board (2.5 -> 4.5 cm thick) that sticks out past the riser below it (nosing 1.5 -> 4.5 cm) and, on open
sides, past the stringer (0 -> 4 cm). Under the nosing there is an open slot as tall as the riser minus the board, as deep as
the nosing: a toe swung too low going up catches under it, a heel placed too far back going down rolls off its edge.

A height raster cannot hold an overhang, so the tile is split as the extended_v1 format allows:
  floor raster (`height`, in_raster boxes): the stair body under the boards (each step's block, its top one board below the
    tread top, its front at the riser face) and the pit-free ground at z = 0;
  boxes not in the raster (role 1, label `stair_step`): the boards, full size, with their overhang. Collision = raster + these.
  `height_top`: the boards' top surfaces included (what a scan of the true top sees); tiles carry `scan_top: true` so the eval
  reads the height scan from `height_top` (eval/ladder.py).

    python make_nosed_stairs.py ../../extended_v5      # writes nosed_stairs.npz / .json into the set (run after make_stepping_stones.py)

Three variants per level (seeds 200000 + 100 * level + variant):
  v0 over_and_down  flight up, 1.2 m landing (its front edge overhangs too), flight down
  v1 up_to_deck     one flight up to a deck to the tile edge; routes up, down (the reverse) and up from 30-45 deg off-axis
  v2 open_side      as v0 with the side overhang on both sides and narrower (0.8 -> 0.7 m wide at the top levels); routes
                    straight and diagonal across the treads
By level (0 -> 9): rise 0.10 -> 0.20 m, run (riser face to riser face) 0.32 -> 0.24 m, 3 -> 8 steps a flight, width 1.4 -> 0.8 m.
"""
import json
import math
import pathlib
import sys

import numpy as np

LEVELS, TILE, RES, N = 10, 8.0, 0.02, 400
C0 = -TILE / 2 + RES / 2
KINDS = ("over_and_down", "up_to_deck", "open_side")
LABELS = ["ground", "stair_body", "stair_step"]


def lerp(a, b, d):
    return a + (b - a) * d


def params(d):
    r = lambda x: round(float(x), 4)
    return dict(rise_m=[r(lerp(0.10, 0.17, d)), r(lerp(0.12, 0.20, d))], run_m=[r(lerp(0.30, 0.24, d)), r(lerp(0.34, 0.27, d))],
                nosing_m=[r(lerp(0.015, 0.030, d)), r(lerp(0.025, 0.045, d))], tread_thickness_m=[r(lerp(0.025, 0.035, d)), r(lerp(0.030, 0.045, d))],
                side_overhang_m=[0.0, r(lerp(0.01, 0.04, d))], steps=[int(round(lerp(3, 6, d))), int(round(lerp(4, 8, d)))],
                width_m=[r(lerp(1.2, 0.8, d)), r(lerp(1.4, 1.0, d))], landing_m=1.2)


def tile(level, variant):
    d = level / (LEVELS - 1)
    kind = KINDS[variant]
    seed = 200000 + 100 * level + variant
    rng = np.random.default_rng(seed)
    p = params(d)
    U = lambda k: float(rng.uniform(*p[k]))
    rise, run, nose, tt = U("rise_m"), U("run_m"), U("nosing_m"), U("tread_thickness_m")
    n = int(rng.integers(p["steps"][0], p["steps"][1] + 1))
    W = U("width_m") if kind != "open_side" else min(U("width_m"), lerp(0.9, 0.7, d))
    side = U("side_overhang_m") if kind != "open_side" else p["side_overhang_m"][1]
    L = p["landing_m"]
    body, boards = [], []                       # body: (x0, x1, y0, y1, top) raster blocks; boards: (x0, x1, y0, y1, z0, z1)
    span = n * run + (L if kind != "up_to_deck" else 0.0) + (n * run if kind != "up_to_deck" else 0.0)
    x0 = -span / 2 if kind != "up_to_deck" else -1.4 - n * run / 2
    y0, y1 = -W / 2, W / 2
    def step_up(k, xa, xb):                     # step k (1..n) going +x: riser face at xa, tread to xb
        top = k * rise
        body.append((xa, xb, y0, y1, top - tt))
        boards.append((xa - nose, xb, y0 - side, y1 + side, top - tt, top))
    def step_down(k, xa, xb):                   # step k (1..n) going down toward +x: riser face (facing +x) at xb
        top = k * rise
        body.append((xa, xb, y0, y1, top - tt))
        boards.append((xa, xb + nose, y0 - side, y1 + side, top - tt, top))
    xs_up = [x0 + i * run for i in range(n)]
    for k, xa in enumerate(xs_up, 1):
        xb = xa + run if k < n else xa + (L if kind != "up_to_deck" else 3.9 - xa)
        step_up(k, xa, xb)
    if kind != "up_to_deck":
        xl = xs_up[-1] + L                      # far edge of the landing
        a_, b_, c_, e_, z0_, z1_ = boards[-1]; boards[-1] = (a_, b_ + nose, c_, e_, z0_, z1_)   # the landing overhangs the flight down too
        for i in range(n):
            k = n - 1 - i                       # top of this step = k * rise (k = n-1 .. 0; 0 = floor, no board)
            if k == 0:
                break
            step_down(k, xl + i * run, xl + (i + 1) * run)
    # raster: stair body
    xs = C0 + RES * np.arange(N)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    h = np.zeros((N, N), np.float32)
    for (a, b, c, e, top) in body:
        m = (X >= a) & (X < b) & (Y >= c) & (Y <= e)
        h[m] = np.maximum(h[m], top)
    ht = h.copy()
    for (a, b, c, e, z0, z1) in boards:
        m = (X >= a) & (X < b) & (Y >= c) & (Y <= e)
        ht[m] = np.maximum(ht[m], z1)
    # routes (start on the floor, 1.0 m before the first nosing)
    xa0, xend = x0 - nose - 1.0, (xs_up[-1] + L + (n - 1) * run + nose + 1.0) if kind != "up_to_deck" else 3.3
    xend = min(xend, 3.6)
    zz = lambda x, y: float(ht[int(np.clip(round((x - C0) / RES), 0, N - 1)), int(np.clip(round((y - C0) / RES), 0, N - 1))])
    def route(P, idx):
        P = [tuple(map(float, q)) for q in P]
        yaw = math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0])
        Ls = float(sum(math.dist(a, b) for a, b in zip(P[:-1], P[1:])))
        return dict(source_index=idx, start=[P[0][0], P[0][1], yaw], waypoints=[list(q) for q in P[1:]], target=list(P[-1]),
                    length_m=round(Ls, 3), z=[zz(*q) for q in P], clearance_m=[9.99] * len(P), min_clearance_along_route_m=9.99)
    mid = (xs_up[-1] + xs_up[-1] + L) / 2 if kind != "up_to_deck" else 2.6
    straight = [(max(-3.6, xa0), 0.0), (mid, 0.0), (xend, 0.0)]
    routes = [route(straight, 0), route(straight[::-1], 1)]
    if kind == "up_to_deck":                   # up from off-axis: start to the side, reach the first step at 30-45 deg
        a = math.radians(rng.uniform(30, 45)) * rng.choice((-1, 1))
        s = (x0 - 1.2 * math.cos(a), -1.2 * math.sin(a) * 1.0)
        routes.append(route([s, (x0 + 0.5 * n * run, 0.0), (2.6, 0.0)], 2))
    if kind == "open_side":                    # diagonal across the treads, from one side to the other
        e = max(0.05, W / 2 - 0.25)            # never within 25 cm of an open side edge, and onto the flight from its foot (user, 2026-11-28)
        routes.append(route([(max(-3.6, xa0), -e), (x0 + n * run * 0.5, -e / 2), (mid, e), (xend, e)], 2))
    # boxes: ground, body blocks (in raster), boards (not in raster)
    B = [(0.0, 0.0, -0.05, TILE / 2, TILE / 2, 0.05, 0, True, 0)]
    for (a, b, c, e, top) in body:
        B.append(((a + b) / 2, (c + e) / 2, top / 2, (b - a) / 2, (e - c) / 2, top / 2, 1, True, 0))
    for (a, b, c, e, z0, z1) in boards:
        B.append(((a + b) / 2, (c + e) / 2, (z0 + z1) / 2, (b - a) / 2, (e - c) / 2, (z1 - z0) / 2, 2, False, 1))
    meta = dict(tile_id="nosed_stairs_L%d_v%d" % (level, variant), type="nosed_stairs", level=level, difficulty=round(d, 4), seed=seed,
                variant=variant, variant_kind=kind, size_m=[TILE, TILE], resolution_m=RES, shape=[N, N], origin=[0.0, 0.0, 0.0],
                cell0_center=[C0, C0], params=p, scan_top=True,
                realised=dict(primitive_counts=dict(ground=1, stair_body=len(body), stair_step=len(boards)),
                              stairs=dict(kind=kind, rise=round(rise, 4), run=round(run, 4), width=round(W, 3), steps=n, nosing=round(nose, 4),
                                          tread_thickness=round(tt, 4), side_overhang=round(side, 4), slot_under_nosing_m=[round(rise - tt, 3), round(nose, 3)])),
                n_boxes=len(B), n_meshes=0, floor_height_range_m=[0.0, round(float(h.max()), 4)], top_height_max_m=round(float(ht.max()), 4),
                spawns=[dict(x=straight[0][0], y=0.0, yaw=0.0, z=0.0, clearance_m=9.99, floor_range_r20_m=0.0, source="generator",
                             note="floor, facing the stair", clearance_props_m=1000.0)],
                spawns_rejected=[], routes=routes, targets=[list(straight[-1])], raw_targets_unchecked=[])
    return meta, h, ht, B


def main(out):
    out = pathlib.Path(out)
    metas, hs, hts, B, box_start = [], [], [], [], [0]
    for level in range(LEVELS):
        for v in range(len(KINDS)):
            m, h, ht, boxes = tile(level, v)
            m["npz"], m["index"] = "nosed_stairs.npz", len(metas)
            metas.append(m); hs.append(h); hts.append(ht); B += boxes; box_start.append(len(B))
    A = np.array([b[:6] for b in B], np.float64)
    lab = np.array([b[6] for b in B], np.int16); inr = np.array([b[7] for b in B], bool); role = np.array([b[8] for b in B], np.uint8)
    H, HT = np.stack(hs), np.stack(hts)
    obst = np.zeros(H.shape, bool)
    np.savez_compressed(out / "nosed_stairs.npz",
        height=H, height_top=HT, obstacle_mask=obst,
        tile_level=np.array([m["level"] for m in metas], np.int32), tile_difficulty=np.array([m["difficulty"] for m in metas]),
        tile_seed=np.array([m["seed"] for m in metas], np.int32), tile_variant=np.array([m["variant"] for m in metas], np.int32),
        tile_id=np.array([m["tile_id"] for m in metas]), resolution=np.float32(RES), size=np.array([TILE, TILE], np.float32),
        cell0_center=np.array([C0, C0], np.float32), labels=np.array(LABELS),
        box_start=np.array(box_start, np.int32), box_center=A[:, :3].astype(np.float32), box_half=A[:, 3:6].astype(np.float32),
        box_quat=np.tile(np.array([1, 0, 0, 0], np.float32), (len(B), 1)), box_yaw=np.zeros(len(B), np.float32),
        box_upright=np.ones(len(B), bool), box_role=role, box_in_raster=inr, box_label=lab, box_gen_group=(lab > 0).astype(np.uint8),
        mesh_start=np.zeros(len(metas) + 1, np.int32), mesh_vert_start=np.zeros(1, np.int32), mesh_face_start=np.zeros(1, np.int32),
        mesh_vertices=np.zeros((0, 3), np.float32), mesh_faces=np.zeros((0, 3), np.int32), mesh_role=np.zeros(0, np.uint8),
        mesh_in_raster=np.zeros(0, bool), mesh_label=np.zeros(0, np.int16), mesh_gen_group=np.zeros(0, np.uint8),
        mesh_aabb_center=np.zeros((0, 3), np.float32), mesh_aabb_half=np.zeros((0, 3), np.float32))
    json.dump(dict(type="nosed_stairs", npz="nosed_stairs.npz", n_tiles=len(metas), labels=LABELS, tiles=metas), open(out / "nosed_stairs.json", "w"), indent=1)
    print("%d nosed_stairs tiles, %d routes -> %s" % (len(metas), sum(len(m["routes"]) for m in metas), out))
    for m in metas:
        if m["level"] in (0, 4, 9):
            s = m["realised"]["stairs"]
            print("L%d %-13s rise %.3f run %.3f steps %d width %.2f nosing %.3f board %.3f side %.3f slot under the nosing %s m" % (
                m["level"], s["kind"], s["rise"], s["run"], s["steps"], s["width"], s["nosing"], s["tread_thickness"], s["side_overhang"], s["slot_under_nosing_m"]))


if __name__ == "__main__":
    main(sys.argv[1])
