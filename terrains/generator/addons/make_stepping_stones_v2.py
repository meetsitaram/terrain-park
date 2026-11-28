"""Stepping stones, second design (user, 2026-11-27, with pictures of other teams' courses: "this is more like a laid path, not
even gaps big enough for the foot to get stuck in there. look at how some other teams set their stepping stones for training").

The first design (make_stepping_stones.py) is one file of 0.55 m stones 5 cm apart at level 0 (20 cm at level 9): a paved path.
Published settings: BeamDojo (G1): stone 0.8 -> 0.2 m, largest distance 0.1 + 0.05 x level (to 0.5 m), heights +-0.05 m, 2 m wide
lanes and an 8 x 8 m "stones everywhere" field; UniPoint: size 0.60 -> 0.35, spacing 0.10 -> 0.50 m; STEP: width 0.25-0.50,
spacing 0.10-0.35, pit 0.3-0.5 m; Walking with Terrain Reconstruction: stone 0.5 -> 0.2 m, gap 0.175 -> 0.25 m.
Here (type `stepping_stones`, replacing the first design: user, 2026-11-27, "Replace the old stepping stones with the new
design -- do it"; same tile format; pit floor z = 0, everything in the floor raster; tile meta `pit_depth_m`):
  level 0 (added 2026-11-27, user: "sure - go ahead"): an easy rung, 0.70 m stones with 0.05 m gaps (kinds' sizes x 1.4);
  open gap between stones (edge to edge) 0.10 m at level 1 -> 0.35 m at level 9 (+-0.02): from level 0 a foot (0.205 x 0.12 m)
  fits into the gaps; stone top 0.50 -> 0.22 m; pit depth 0.6 -> 1.2 m (never under 0.6 m: the eval fails a walk whose foot
  touches the pit floor, and that rule must not teach "stones only" on ordinary ground with stones under a foot high: user,
  2026-11-27); start and end decks 1.6 m wide at the stones' height.
Five kinds per level (seeds 900000 + 100 * level + variant):
  v0 pillar_grid   a lane of square pillars in a regular grid, three across, tops at different heights (to +-0.08 m)
  v1 scattered     stones placed at random over a 2 m wide lane (a sure line of steps through them, others around it), small turns
  v2 planks        boards across the way with open gaps between them (0.30 -> 0.14 m deep, 1.2 m wide), heights to +-0.05 m
  v3 footprints    one stone per step, left and right in turn (sideways offset 0.12 -> 0.20 m), each just larger than a foot
  v4 winding_climb a line of stones that turns (to 35 deg a stone) and climbs and descends in runs (to 0.15 m a stone)

    python make_stepping_stones_v2.py ../../extended_v5      then add_turns_in_place.py (curved routes do not apply: gaps)
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF

lerp, r4, GX, GY = MF.lerp, MF.r4, MF.GX, MF.GY
N = 400
KINDS = ("pillar_grid", "scattered", "planks", "footprints", "winding_climb")
LABELS = ["ground", "platform", "stone"]
XS, XE, PW = -2.6, 2.6, 1.6


# Training ladder (user, 2026-11-28, on renders of falls at levels 3 / 6 / 9: "Those are no way level 1. They are difficult to
# master at such early stages"; then: "For these like 20 levels of difficulty to succeed. They are the hardest and success here is
# indicator of how well this architecture can work at the most difficult terrain levels"): with --ladder, TWENTY rungs (levels
# 0-19). Rungs 0-5: flat regular grids of big stones, 0.70 -> 0.50 m, open gaps 0.05 -> 0.10 m, for every kind. From rung 6 each
# layout ramps on its own scale (0 at its first rung, 1 at rung 19): pillar grid from 6 (tops vary), winding climb 6, planks 8,
# scattered 10, footprints 12; a kind not started yet is a pillar grid at the rung's scale. Rung 19 = level 9 of the default set.
# The pit stays 0.6 m or deeper. Written to a separate folder (extended_v5_train): the route eval keeps the default set.
LADDER = "--ladder" in sys.argv
FOOTPRINT_FIX = LADDER or "--footprint-fix" in sys.argv     # the eval set keeps its routes until the user decides (held-out course)
RUNGS = 20 if LADDER else 10
START = dict(pillar_grid=6, winding_climb=6, planks=8, scattered=10, footprints=12)


def tile(level, v):
    kind = KINDS[v]; rng = np.random.default_rng(900000 + 100 * level + v); U = rng.uniform
    if LADDER:
        if level <= 5:
            kind, d, E = "pillar_grid", 0.0, 1.0
            s0, g0 = 0.70 - 0.04 * level, 0.05 + 0.01 * level
        else:
            if level < START[kind]:
                kind = "pillar_grid"
            d = (level - START[kind] + 1) / (19 - START[kind] + 1)
            E = lerp(1.4, 1.0, d); g0 = lerp(0.10, 0.35, d); s0 = lerp(0.50, 0.22, d)
        H = lerp(0.6, 1.2, d)
    else:
        # level 0 is an easy first rung (user, 2026-11-27: "sure - go ahead"): 0.70 m stones, 0.05 m gaps, the kinds' own sizes x 1.4;
        # levels 1-9 span what levels 0-9 were (gap 0.10 -> 0.35 m, stone 0.50 -> 0.22 m). The pit stays 0.6 m or deeper.
        d = 0.0 if level == 0 else (level - 1) / 8; E = 1.4 if level == 0 else 1.0
        H = lerp(0.6, 1.2, d); g0 = 0.05 if level == 0 else lerp(0.10, 0.35, d); s0 = 0.70 if level == 0 else lerp(0.50, 0.22, d)
    gap = lambda: g0 + U(-0.02, 0.02)
    h = np.zeros((N, N), np.float32); boxes = [(0.0, 0.0, -0.05, 4.0, 4.0, 0.05, 0.0, 0.0, "ground", 0, True)]; stones = []

    def put(cx, cy, sx, sy, top, yaw=0.0, label="stone"):
        u = (GX - cx) * math.cos(yaw) + (GY - cy) * math.sin(yaw); w = -(GX - cx) * math.sin(yaw) + (GY - cy) * math.cos(yaw)
        ins = (np.abs(u) <= sx / 2) & (np.abs(w) <= sy / 2); h[ins] = np.maximum(h[ins], np.float32(top))
        boxes.append((cx, cy, top / 2, sx / 2, sy / 2, top / 2, yaw, 0.0, label, 0, True))
        if label == "stone": stones.append((cx, cy, sx, sy, top, yaw))

    path = []                                                    # the sure line of steps: stone centres in walking order
    if kind == "pillar_grid":
        hv = lerp(0.0, 0.08, d); pitch = s0 + g0; nx = int((XE - XS - g0) // pitch); x_first = XS + g0 + s0 / 2 + ((XE - XS - g0) - nx * pitch) / 2
        for i in range(nx):
            for j in (-1, 0, 1):
                put(x_first + i * pitch, j * pitch, s0, s0, H + U(-hv, hv))
            path.append((x_first + i * pitch, 0.0))
        alt = [(x_first + i * pitch, (1 if (i // 2) % 2 == 0 else -1) * pitch if i % 2 else 0.0) for i in range(nx)]
    elif kind == "scattered":
        x = XS; y = 0.0; hv = lerp(0.0, 0.05, d)
        while True:
            s = s0 * U(0.9, 1.15); g = gap(); x += g + s / 2 if not path else 0.0
            if path:
                ang = U(-1, 1) * math.radians(lerp(10, 30, d)); step = path[-1][2] / 2 + g + s / 2
                x = path[-1][0] + step * math.cos(ang); y = float(np.clip(path[-1][1] + step * math.sin(ang), -0.7, 0.7))
            if x + s / 2 > XE - g0 * 0.6: break
            put(x, y, s, s, H + U(-hv, hv), U(-1, 1) * math.radians(lerp(0, 20, d))); path.append((x, y, s))
        for _ in range(400):                                     # more stones around the line: wrong choices and other ways across
            s = s0 * U(0.85, 1.2); cx, cy = U(XS + g0 + s, XE - g0 - s), U(-1.0, 1.0)
            if all(max(abs(cx - q[0]), abs(cy - q[1])) > (s + max(q[2], q[3])) / 2 + 0.08 for q in stones):
                put(cx, cy, s, s, H + U(-hv, hv), U(-1, 1) * math.radians(lerp(0, 20, d)))
            if len(stones) > len(path) * 2.2: break
        path = [(p[0], p[1]) for p in path]; alt = None
    elif kind == "planks":
        p0 = lerp(0.30, 0.14, d) * E; hv = lerp(0.0, 0.05, d); x = XS
        while True:
            p = p0 * U(0.9, 1.15); x += gap() + p / 2
            if x + p / 2 > XE - g0 * 0.6: break
            put(x, 0.0, p, 1.2, H + U(-hv, hv)); path.append((x, 0.0)); x += p / 2
        alt = [(q[0], 0.35 * (1 if k % 4 < 2 else -1)) for k, q in enumerate(path)]
    elif kind == "footprints":
        sx, sy = lerp(0.36, 0.24, d) * E, lerp(0.30, 0.18, d) * E; off = lerp(0.12, 0.20, d); hv = lerp(0.0, 0.05, d); x = XS; k = 0
        while True:
            x += gap() * 0.75 + sx / 2
            if x + sx / 2 > XE - g0 * 0.5: break
            yp = (1 if k % 2 == 0 else -1) * (off + sy / 2 - 0.06)
            # the waypoint is the pad's centre (2026-11-28: it was (x, 0), in the slot between the two pad rows at pit height - no
            # walk could ever count it; the robot spun beside it and stepped into the slot: 0 / 12 at level 0)
            put(x, yp, sx, sy, H + U(-hv, hv)); path.append((x, yp) if FOOTPRINT_FIX else (x, 0.0)); x += sx / 2 - sx * 0.35; k += 1
        alt = None
    else:
        x, y, hd, top = XS, 0.0, 0.0, H; turn = math.radians(lerp(12, 35, d)); dz = lerp(0.04, 0.15, d); run, sg = 0, 1
        while True:
            s = s0 * U(0.95, 1.1); g = gap()
            if path:
                hd = float(np.clip(hd + U(-turn, turn), -1.1, 1.1)); hd = hd if abs(y) < 1.0 else -math.copysign(abs(hd), y)
                st = path[-1][2] / 2 + g + s / 2; x, y = path[-1][0] + st * math.cos(hd), path[-1][1] + st * math.sin(hd)
                if run <= 0: run, sg = int(rng.integers(2, 5)), -sg
                top = float(np.clip(top + sg * dz * U(0.6, 1.0), H - 0.3, H + 0.4)); run -= 1
            else:
                x += g + s / 2
            if x + s / 2 > XE - g0 * 0.6: break
            put(x, y, s, s, top, hd); path.append((x, y, s))
        last_top = top; path = [(p[0], p[1]) for p in path]; alt = None
    end_top = stones[-1][4] if kind == "winding_climb" else H
    ye = path[-1][1] if kind in ("winding_climb", "scattered") else 0.0
    # the end platform starts one nominal gap after the last stone (2026-11-27: it started at XE whatever the stones reached, so every
    # tile ended with a 0.2-0.65 m jump, at level 0 too: the robots never passed level 0)
    # from the route's own first / last stone (2026-11-27: the furthest stone near the line was a side stone on scattered tiles)
    ext = lambda q, sg: q[0] + sg * (q[2] / 2 * abs(math.cos(q[5])) + q[3] / 2 * abs(math.sin(q[5])))
    on_path = lambda pt: min(stones, key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]))
    x_end = min(ext(on_path(path[-1]), 1) + g0, XE) if stones and path else XE
    x_st = max(ext(on_path(path[0]), -1) - g0, XS) if stones and path else XS   # the start platform: one nominal gap before the first stone
    put((x_st - 3.9) / 2, 0.0, x_st + 3.9, PW, H, label="platform"); put((x_end + 3.9) / 2, ye, 3.9 - x_end, PW, end_top, label="platform")
    a, b = (-3.5, 0.0), (3.5, ye)
    routes = [[a] + path + [b], [b] + path[::-1] + [a]]
    if alt: routes += [[a] + alt + [b], [b] + alt[::-1] + [a]]
    gaps = []
    S = sorted(stones, key=lambda q: q[0])
    for p, q in zip(path[:-1], path[1:]): gaps.append(r4(math.dist(p, q)))
    real = dict(kind=kind, drop_m=r4(H), stones=len(stones), stone_top_m=[r4(min(q[2] for q in stones)), r4(min(q[3] for q in stones))],
                open_gap_m=r4(g0), step_centre_to_centre_m=[r4(min(gaps)), r4(max(gaps))] if gaps else [], top_spread_m=r4(max(q[4] for q in stones) - min(q[4] for q in stones)))
    meta = dict(variant_kind=KINDS[v], layout=kind, scan_top=True, pit_depth_m=r4(H), params=dict(level_scale=r4(d), gap_m=r4(g0), stone_m=r4(s0), drop_m=r4(H)),
                realised=dict(primitive_counts=dict(stone=len(stones), platform=2), drop_m=r4(H), min_stone_top_m=real["stone_top_m"], stepping_stones=real))
    # check (2026-11-27: platforms at fixed x left a 0.2-0.65 m jump at a tile's start or end, level 0 too, unseen for a day): along
    # every route, the open gap from the platform to the first stone and from the last stone to the platform is the nominal gap
    # (+ 6 cm: jitter, cells). Footprints are staggered left / right of the route line, so their line crosses the pit: not measured.
    if kind != "footprints":
        xs = GX[:, 0]
        for r in routes:
            pts = np.array(r, float)[:, :2]
            seg = np.concatenate([a_ + (b_ - a_) * np.linspace(0, 1, max(2, int(np.linalg.norm(b_ - a_) / 0.01)))[:, None] for a_, b_ in zip(pts[:-1], pts[1:])])
            ii = np.clip(np.searchsorted(xs, seg[:, 0]), 0, N - 1); jj = np.clip(np.searchsorted(xs, seg[:, 1]), 0, N - 1)
            low = h[ii, jj] < 0.1
            runs, c = [], 0
            for lo in low:
                if lo: c += 1
                elif c: runs.append(c * 0.01); c = 0
            if runs and max(runs[0], runs[-1]) > g0 + 0.06:
                raise AssertionError("L%d %s: %.2f m open gap at a platform (nominal %.2f m)" % (level, kind, max(runs[0], runs[-1]), g0))
    return meta, h, h.copy(), boxes, [], routes


if __name__ == "__main__":
    MF.LEVELS = RUNGS
    M = MF.write(pathlib.Path([a for a in sys.argv[1:] if not a.startswith("--")][0]), "stepping_stones", tile, LABELS, nvar=len(KINDS), seed0=900000)
    for m in M:
        if m["level"] in (0, 5, 6, 9, 12, 19) and (m["level"] < 6 and m["variant"] == 0 or m["level"] >= 6):
            r = m["realised"]["stepping_stones"]; print("  L%d %-14s pit %.2f m, %2d stones, smallest top %.2f x %.2f m, open gap %.2f m, step %s m, tops differ by %.2f m" % (m["level"], r["kind"], r["drop_m"], r["stones"], *r["stone_top_m"], r["open_gap_m"], r["step_centre_to_centre_m"], r["top_spread_m"]))
