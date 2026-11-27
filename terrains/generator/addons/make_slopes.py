"""Ordinary sloping ground (user, 2026-11-27: "we dont have a lot of normal slopy areas like driveway (flat slopped ramps) or small
rounded (less steep) hills kind of places that we see in outdoor parks").

Tile type `slopes`: smooth ground with no steps in the floor raster (plus 2-6 bushes per tile beside the routes), zero at the tile's edge so tiles join level.
Five kinds per level (seeds 800000 + 100 * level + variant); by level (0 -> 9) slopes grow from about 4 to 16-20 deg:
  v0 driveway       a flat sloped ramp 3 m wide up to a level pad and down the far side at another slope, with a cross fall
                    (drainage) and grass banks at the sides
  v1 cross_slope    a hillside to walk ALONG: the ground falls to one side the whole way, with a gentle rise and fall along the path
  v2 rolling_hills  six to ten soft rounded humps of different sizes, as a park lawn
  v3 mound          one rounded hill with a smaller shoulder: over the top, around the side, and diagonally
  v4 berms          long rounded ridges across the path, one after another (two to four), with level ground between

    python make_slopes.py ../../extended_v5      then add_turns_in_place.py and add_curved_routes.py (type slopes)
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF

lerp, r4, GX, GY = MF.lerp, MF.r4, MF.GX, MF.GY
N = 400
KINDS = ("driveway", "cross_slope", "rolling_hills", "mound", "berms")
LABELS = ["ground", "bush"]
EDGE = np.clip((3.9 - np.maximum(np.abs(GX), np.abs(GY))) / 0.9, 0, 1)          # 1 inside, falling to 0 over the last 0.9 m
EDGE = EDGE * EDGE * (3 - 2 * EDGE)


def smooth(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def tile(level, v):
    kind = KINDS[v]; d = level / 9; rng = np.random.default_rng(800000 + 100 * level + v); U = rng.uniform
    tan = lambda deg: math.tan(math.radians(deg))
    if kind == "driveway":
        s1, s2, cross = U(lerp(4, 10, d), lerp(6, 16, d)), U(lerp(4, 10, d), lerp(6, 18, d)), U(0.5, lerp(1.5, 6, d)) * rng.choice((-1, 1)); W = 3.0
        H = min(lerp(0.35, 1.0, d), 2.4 * tan(s1)); L1, L2 = H / tan(s1), H / tan(s2); pad = max(0.8, 6.6 - L1 - L2); pad = min(pad, 2.0)
        x0 = -(L1 + pad + L2) / 2
        prof = np.where(GX < x0 + L1, (GX - x0) * tan(s1), np.where(GX < x0 + L1 + pad, H, H - (GX - x0 - L1 - pad) * tan(s2)))
        prof = np.clip(prof, 0, H)
        on = np.abs(GY) <= W / 2
        slab = np.maximum(prof + tan(cross) * GY * (prof / max(H, 1e-6)), 0)
        bank = np.maximum(prof - 0.02 - 0.5 * (np.abs(GY) - W / 2), 0)                  # grass banks falling away at 27 deg
        h = np.where(on, slab, bank) * EDGE
        real = dict(up_deg=r4(s1), down_deg=r4(s2), cross_fall_deg=r4(cross), pad_height=r4(H), pad_length=r4(pad), width=W)
        E = 3.6; routes = [[(-E, 0.0), (0.0, 0.0), (E, 0.0)], [(-E, 0.9), (x0 + L1 + pad / 2, 0.9), (x0 + L1 + pad / 2, -0.9), (E, -0.9)], [(-E, -1.0), (0.0, 0.3), (E, 1.0)]]
    elif kind == "cross_slope":
        cs, along = U(lerp(4, 9, d), lerp(7, 18, d)) * rng.choice((-1, 1)), U(1.0, lerp(3, 8, d))
        fx = smooth((3.8 - np.abs(GX)) / 2.0) * smooth((3.9 - np.abs(GY)) / 0.6)      # walk on over 2 m at each end; a bank at the high side
        h = np.maximum(abs(tan(cs)) * (np.sign(cs) * GY + 1.8), 0) + 0.75 * tan(along) * (1 - np.cos(math.pi * (GX + 4) / 4)) * 0.5
        h = h * fx
        real = dict(cross_slope_deg=r4(cs), along_deg=r4(along), fall_across_lane_m=r4(abs(tan(cs)) * 1.0))
        routes = [[(-3.6, 0.0), (0.0, 0.0), (3.6, 0.0)], [(-3.6, -1.2), (0.0, -1.2), (3.6, -1.2)], [(-3.6, 1.2), (0.0, 1.2), (3.6, 1.2)], [(-3.4, -1.8), (0.0, 0.0), (3.4, 1.8)]]
    elif kind == "rolling_hills":
        n = int(rng.integers(6, 11)); h = np.zeros((N, N))
        for _ in range(n):
            cx, cy, sg, a = U(-3, 3), U(-3, 3), U(0.7, 1.5), U(0.08, lerp(0.18, 0.55, d))
            h += a * np.exp(-((GX - cx) ** 2 + (GY - cy) ** 2) / (2 * sg * sg))
        h = h * EDGE
        real = dict(humps=n)
        routes = [[(-3.6, 0.0), (0.0, 0.0), (3.6, 0.0)], [(0.0, -3.6), (0.0, 0.0), (0.0, 3.6)], [(-3.3, -3.3), (0.0, 0.0), (3.3, 3.3)], [(-3.6, 1.5), (-0.5, 1.5), (0.8, -1.2), (3.6, -1.5)]]
    elif kind == "mound":
        Hm, R = U(lerp(0.25, 0.6, d), lerp(0.4, 1.1, d)), U(2.4, 3.2); Hm = min(Hm, 0.257 * R * lerp(0.6, 1.0, d));   # steepest 13-22 deg
        cx, cy = U(-0.4, 0.4), U(-0.4, 0.4)
        r = np.hypot(GX - cx, GY - cy); h = Hm * 0.5 * (1 + np.cos(math.pi * np.clip(r / R, 0, 1)))
        a2, R2, c2 = Hm * U(0.3, 0.5), U(1.0, 1.5), (cx + U(1.2, 1.8) * rng.choice((-1, 1)), cy + U(-1.5, 1.5))
        r2 = np.hypot(GX - c2[0], GY - c2[1]); h = np.maximum(h, 0) + a2 * 0.5 * (1 + np.cos(math.pi * np.clip(r2 / R2, 0, 1)))
        h = h * EDGE
        real = dict(height=r4(Hm), radius=r4(R))
        routes = [[(-3.6, cy), (cx, cy), (3.6, cy)], [(-3.6, cy + R * 0.55), (cx, cy + R * 0.55), (3.6, cy + R * 0.55)], [(-3.3, -3.3), (cx, cy), (3.3, 3.3)], [(cx, -3.6), (cx, cy), (cx, 3.6)]]
    else:
        n = int(rng.integers(2, 5)); h = np.zeros((N, N)); xs = np.linspace(-2.4, 2.4, n) + U(-0.2, 0.2, n); hs = []
        for xc in xs:
            a, w, yaw = U(lerp(0.12, 0.25, d), lerp(0.2, 0.55, d)), U(0.7, 1.2), U(-0.25, 0.25)
            a = min(a, 0.297 * w * lerp(0.55, 1.0, d))                    # steepest 14-25 deg
            u = (GX - xc) * math.cos(yaw) + GY * math.sin(yaw)
            h = np.maximum(h, a * 0.5 * (1 + np.cos(math.pi * np.clip(u / w, -1, 1)))); hs.append(r4(a))
        h = h * EDGE
        real = dict(berms=n, heights=hs)
        routes = [[(-3.6, 0.0), (0.0, 0.0), (3.6, 0.0)], [(-3.6, -1.5), (0.0, 0.0), (3.6, 1.5)], [(-3.6, 1.2), (3.6, 1.2)]]
    h = np.round(h, 3).astype(np.float32)                       # 1 mm steps: the file packs to a fifth of the size
    gy, gx = np.gradient(h, 0.02); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    real.update(kind=kind, max_height=r4(h.max()), slope_deg_p50=r4(np.percentile(sl[h > 0.02], 50)) if (h > 0.02).any() else 0.0, slope_deg_max=r4(np.percentile(sl, 99.5)))
    routes = routes + [routes[0][::-1], routes[1][::-1]]
    # bushes (user, 2026-11-27: "add some bushes etc here and there that can act as real world noise/disturbances to the terrain"):
    # 2-6 per tile, 0.5-1.0 m tall and 0.5-1.2 m across, standing on the ground at least 0.75 m clear of every base route and
    # off the driveway's slab. Not in the floor raster: a camera sees them, the top surface and the curved routes keep clear.
    line = np.concatenate([np.linspace(a_, b_, max(2, int(math.dist(a_, b_) / 0.1))) for P in routes[:-2] for a_, b_ in zip(P[:-1], P[1:])])
    ht = h.copy(); boxes = [(0.0, 0.0, -0.05, 4.0, 4.0, 0.05, 0.0, 0.0, "ground", 0, True)]; bushes = []
    nb = int(rng.integers(2, 7))
    for _ in range(200):
        if len(bushes) >= nb:
            break
        bx, by, rx_, ry_, hz = U(-3.3, 3.3), U(-3.3, 3.3), U(0.25, 0.6), U(0.25, 0.6), U(0.25, 0.5); rmax = max(rx_, ry_)
        if np.hypot(line[:, 0] - bx, line[:, 1] - by).min() < 0.75 + rmax or (kind == "driveway" and abs(by) < 1.6 + rmax):
            continue
        if any(math.hypot(bx - q[0], by - q[1]) < rmax + q[2] + 0.3 for q in bushes):
            continue
        zg = float(h[int(round((bx - MF.C0) / 0.02)), int(round((by - MF.C0) / 0.02))]); yaw = U(0, math.pi)
        boxes.append((bx, by, zg + hz * 0.8, rx_, ry_, hz, yaw, 0.0, "bush", 2, False)); bushes.append((bx, by, rmax))
        u = (GX - bx) * math.cos(yaw) + (GY - by) * math.sin(yaw); v = -(GX - bx) * math.sin(yaw) + (GY - by) * math.cos(yaw)
        ins = (u / rx_) ** 2 + (v / ry_) ** 2 <= 1.0
        ht[ins] = np.maximum(ht[ins], np.float32(zg + 1.8 * hz))
    real["bushes"] = len(bushes)
    meta = dict(variant_kind=kind, params=dict(level_scale=r4(d)), realised=dict(primitive_counts=dict(ground=1), slopes=real))
    meta["realised"]["primitive_counts"]["bush"] = len(bushes)
    return meta, h, ht, boxes, [], routes


if __name__ == "__main__":
    M = MF.write(pathlib.Path(sys.argv[1]), "slopes", tile, LABELS, nvar=len(KINDS), seed0=800000)
    for m in M:
        if m["level"] in (0, 4, 9):
            r = m["realised"]["slopes"]; print("  L%d %-13s height %.2f m, slope typical %.0f deg, steepest %.0f deg  %s" % (m["level"], r["kind"], r["max_height"], r["slope_deg_p50"], r["slope_deg_max"], {k: v for k, v in r.items() if k not in ("kind", "max_height", "slope_deg_p50", "slope_deg_max")}))
