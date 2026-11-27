"""Two cluttered areas for extended_v5 (user, 2026-11-26):
  "10ft by 10ft of wedges of various heights and slopes all together with some gaps in the middle that can trap the feet if
   stepping there"                                                             -> tile type `wedge_field`
  "another 8x8 of 4X4s of different lengths 2ft to 6ft scattered around not just flat in floor but also tossed around on each
   others as well at some places"                                              -> tile type `beam_pile`

    python make_fields.py ../../extended_v5        # writes wedge_field.* and beam_pile.* into the set

wedge_field: a 3.05 x 3.05 m (10 ft) square in the middle of the 8 x 8 m tile, packed with wedges in a grid of cells (0.9 ->
0.55 m) with random orientation (0 / 90 / 180 / 270 deg) and profile: full wedge (up to a vertical back face), ramp to a plateau
(vertical back face), or ridge (up and down). Height 0.05-0.12 -> 0.10-0.25 m, slope 8-15 -> 15-30 deg. Between cells a gap
of 1 -> 3 cm, and on some cell boundaries (1 -> 8 of them) a trap gap of 5 -> 12 cm, the floor at its bottom. All in the floor
raster (meshes labelled `wedge`, role 0, as extended_v1's wedges). Routes: across the middle in both directions, the diagonal,
and one with a turn inside the field.

beam_pile: a 2.44 x 2.44 m (8 ft) square with 6 -> 18 4x4s (0.089 m square), 0.61-1.83 m (2-6 ft) long, any yaw. Each beam is
laid on what is already there: its bottom line is the upper hull of the floor and the beams under it, on the edge that spans its
centre (so it rests where it would come to rest, ignoring roll). Beams that end up on the floor are in the floor raster
(role 1, as extended_v1's flat beams); beams lying on other beams, flat or slanted, are boxes with in_raster false (role 1,
label `beam`, a pitched quaternion). A share of the beams (0.3 -> 0.5; user, 2026-11-26: "4x4 flat on floor and another one with one side on top of it to get
extra height") leans with one end on a 4x4 lying flat and the other end on the floor; 0.1 -> 0.2 bridge two beams; a share (0.1 -> 0.5) of the rest is aimed at the pile (dropped across one already there). A beam whose resting pose would
reach above 0.20 -> 0.30 m (two to three 4x4s) or tilt more than 25 deg is redrawn (40 tries, then left out).
`height_top` has every beam's top; tiles carry `scan_top: true`. Routes: through the middle in four directions and a diagonal.

Seeds: wedge_field 300000 + 100 * level + variant, beam_pile 400000 + 100 * level + variant; three variants per level.
"""
import json
import math
import pathlib
import sys

import numpy as np

LEVELS, TILE, RES, N = 10, 8.0, 0.02, 400
C0 = -TILE / 2 + RES / 2
XS = C0 + RES * np.arange(N)
GX, GY = np.meshgrid(XS, XS, indexing="ij")
BEAM = 0.089


def lerp(a, b, d):
    return a + (b - a) * d


def r4(x):
    return round(float(x), 4)


# ------------------------------------------------------------------ wedge field
def wedge_params(d):
    return dict(field_m=3.05, cell_m=r4(lerp(0.9, 0.55, d)), height_m=[r4(lerp(0.05, 0.10, d)), r4(lerp(0.12, 0.25, d))],
                slope_deg=[r4(lerp(8, 15, d)), r4(lerp(15, 30, d))], gap_m=[r4(lerp(0.01, 0.02, d)), r4(lerp(0.02, 0.03, d))],
                trap_gaps=[int(round(lerp(1, 4, d))), int(round(lerp(2, 8, d)))], trap_gap_m=[r4(lerp(0.05, 0.08, d)), r4(lerp(0.08, 0.12, d))],
                profiles=["wedge", "ramp_plateau", "ridge"], hump_length_m=[r4(lerp(1.4, 1.8, d)), r4(lerp(1.8, 2.4, d))],
                hump_slope_deg=[r4(lerp(8, 14, d)), r4(lerp(12, 22, d))], hump_height_m=r4(lerp(0.15, 0.40, d)))


def profile_poly(kind, L, H, slope):
    """(u, z) polygon of the cross-section along the slope, u from 0 to L, counter-clockwise, floor at z = 0."""
    t = math.tan(math.radians(slope))
    if kind == "ridge":
        H = min(H, L / 2 * t)
        return [(0, 0), (L, 0), (L / 2, H)], H
    H = min(H, L * t)
    u1 = H / t
    if kind == "ramp_plateau" and u1 < L - 0.05:
        return [(0, 0), (L, 0), (L, H), (u1, H)], H
    return [(0, 0), (L, 0), (L, H)], H


def prism(poly, W, origin, yaw):
    """Extrude the (u, z) polygon across v in [-W/2, W/2]; place with u along yaw from origin (the u = 0, v = 0 point)."""
    c, s = math.cos(yaw), math.sin(yaw)
    n = len(poly)
    V = []
    for vside in (-W / 2, W / 2):
        for (u, z) in poly:
            V.append((origin[0] + u * c - vside * s, origin[1] + u * s + vside * c, z))
    F = []
    for k in range(1, n - 1):                                   # caps (fan)
        F.append((0, k + 1, k)); F.append((n, n + k, n + k + 1))
    for k in range(n):                                          # sides
        a, b = k, (k + 1) % n
        F.append((a, b, n + b)); F.append((a, n + b, n + a))
    return np.array(V, np.float32), np.array(F, np.int32)


def wedge_tile(level, variant):
    d = level / (LEVELS - 1)
    seed = 300000 + 100 * level + variant
    rng = np.random.default_rng(seed)
    p = wedge_params(d)
    F = p["field_m"]
    n = max(3, int(round(F / p["cell_m"])))
    # boundaries between cells: normal gaps, some trap gaps
    def bounds():
        g = rng.uniform(*p["gap_m"], n + 1)
        return g
    gx, gy = bounds(), bounds()
    traps = int(rng.integers(p["trap_gaps"][0], p["trap_gaps"][1] + 1))
    trap_list = []
    for _ in range(traps):                                      # widen one inner boundary over a stretch of 1-3 cells
        if rng.random() < 0.5:
            k = int(rng.integers(1, n)); gx[k] = rng.uniform(*p["trap_gap_m"]); trap_list.append(("x", k, r4(gx[k])))
        else:
            k = int(rng.integers(1, n)); gy[k] = rng.uniform(*p["trap_gap_m"]); trap_list.append(("y", k, r4(gy[k])))
    cw = (F - gx.sum()) / n; ch = (F - gy.sum()) / n
    XC = 1.2                                                    # field centre: x = 1.2 m, the up-and-down ramp before it
    xs0 = [XC - F / 2 + gx[: i + 1].sum() + i * cw for i in range(n)]
    ys0 = [-F / 2 + gy[: j + 1].sum() + j * ch for j in range(n)]
    h = np.zeros((N, N), np.float32)
    meshes, wedges = [], []
    for i in range(n):
        for j in range(n):
            x0, y0 = xs0[i], ys0[j]
            q = int(rng.integers(0, 4)); yaw = q * math.pi / 2
            kind = str(rng.choice(p["profiles"], p=[0.45, 0.30, 0.25]))
            H, sl = rng.uniform(*p["height_m"]), rng.uniform(*p["slope_deg"])
            L, W = (cw, ch) if q % 2 == 0 else (ch, cw)
            poly, H = profile_poly(kind, L, H, sl)
            # origin = the cell corner the slope starts from
            cx, cy = x0 + cw / 2, y0 + ch / 2
            c, s = math.cos(yaw), math.sin(yaw)
            origin = (cx - L / 2 * c, cy - L / 2 * s)
            V, Fc = prism(poly, W, origin, yaw)
            meshes.append((V, Fc))
            # raster: top of the profile at each cell centre inside the footprint
            u = (GX - origin[0]) * c + (GY - origin[1]) * s
            v = -(GX - origin[0]) * s + (GY - origin[1]) * c
            m = (u >= 0) & (u <= L) & (np.abs(v) <= W / 2)
            P = poly + [poly[0]]
            # upper boundary of the convex profile as a function of u
            uu = u[m]; zz = np.zeros_like(uu)
            for (a, b) in zip(P[:-1], P[1:]):
                if a[1] == 0 and b[1] == 0:
                    continue
                lo, hi = min(a[0], b[0]), max(a[0], b[0])
                if hi - lo < 1e-9:
                    continue
                sel = (uu >= lo) & (uu <= hi)
                zz[sel] = np.maximum(zz[sel], a[1] + (b[1] - a[1]) * (uu[sel] - a[0]) / (b[0] - a[0]))
            h[m] = np.maximum(h[m], zz)
            wedges.append(dict(kind=kind, height=r4(H), slope=r4(sl), yaw_deg=q * 90))
    # the up-and-down ramp on the approach (user, 2026-11-26: "Give a up and down like ramp as well"): a ridge (v0, v2) or up, a
    # short flat top and down (v1), 1.4 m wide, its far foot 0.3 m before the field
    Lh = rng.uniform(*p["hump_length_m"]); sl = rng.uniform(*p["hump_slope_deg"]); t_ = math.tan(math.radians(sl))
    if variant == 1:
        Hh = min(p["hump_height_m"], (Lh - 0.4) / 2 * t_); u1 = Hh / t_
        hp = [(0, 0), (Lh, 0), (Lh - u1, Hh), (u1, Hh)]
    else:
        Hh = min(p["hump_height_m"], Lh / 2 * t_); u1 = Hh / t_
        hp = [(0, 0), (Lh, 0), (Lh - u1, Hh), (u1, Hh)] if u1 < Lh / 2 - 0.01 else [(0, 0), (Lh, 0), (Lh / 2, Hh)]
    hx0 = XC - F / 2 - 0.3 - Lh
    V, Fc = prism(hp, 1.4, (hx0, 0.0), 0.0); meshes.append((V, Fc))
    uu = GX - hx0; mh = (uu >= 0) & (uu <= Lh) & (np.abs(GY) <= 0.7)
    zz = np.minimum(np.minimum(uu[mh], Lh - uu[mh]) * t_, Hh)
    h[mh] = np.maximum(h[mh], zz)
    meta = dict(params=p, realised=dict(primitive_counts=dict(ground=1, wedge=len(meshes)), cells=n, cell_m=[r4(cw), r4(ch)],
                                        hump=dict(kind="flat_top" if variant == 1 else "ridge", length=r4(Lh), height=r4(Hh), slope=r4(sl)),
                                        trap_gaps=trap_list, wedges=wedges, max_height_m=r4(h.max())))
    E = F / 2 + 1.0
    x_start = max(-3.6, hx0 - 0.6)
    routes = [[(x_start, 0.0), (hx0 + Lh / 2, 0.0), (XC, 0.0), (min(3.6, XC + E), 0.0)], [(XC, -E), (XC, 0.0), (XC, E)],
              [(XC - E * 0.7, -E * 0.8), (XC, 0.0), (min(3.6, XC + E * 0.7), E * 0.8)], [(x_start, -0.3), (hx0 + Lh / 2, -0.3), (XC + 0.4, -0.4), (XC + 0.4, E)]]
    routes += [r[::-1] for r in routes[:2]]
    return meta, h, h.copy(), [(0.0, 0.0, -0.05, TILE / 2, TILE / 2, 0.05, 0.0, 0.0, "ground", 0, True)], meshes, routes


# ------------------------------------------------------------------ beam pile
def pile_params(d):
    return dict(area_m=2.44, n_beams=[int(round(lerp(6, 10, d))), int(round(lerp(9, 18, d)))], length_m=[0.61, 1.83], beam_m=BEAM,
                aimed_share=r4(lerp(0.1, 0.5, d)), max_top_m=r4(lerp(0.20, 0.30, d)), max_pitch_deg=25.0, bridge_share=r4(lerp(0.1, 0.2, d)), lean_share=r4(lerp(0.3, 0.5, d)))


def pile_tile(level, variant):
    d = level / (LEVELS - 1)
    seed = 400000 + 100 * level + variant
    rng = np.random.default_rng(seed)
    p = pile_params(d)
    A = p["area_m"] / 2
    R1 = 0.01                                                  # support map at 1 cm over the area (+ margin)
    xs = np.arange(-A - 1.0, A + 1.0, R1); TOP = np.zeros((len(xs), len(xs)))
    def top_at(x, y):
        i = np.clip(np.round((x - xs[0]) / R1).astype(int), 0, len(xs) - 1); j = np.clip(np.round((y - xs[0]) / R1).astype(int), 0, len(xs) - 1)
        return TOP[i, j]
    beams = []
    nb = int(rng.integers(p["n_beams"][0], p["n_beams"][1] + 1))
    for k in range(nb):
        for attempt in range(40):
            L = rng.uniform(*p["length_m"]); yaw = rng.uniform(0, math.pi)
            flat = [b for b in beams if not b["lifted"]]
            if flat and rng.random() < p["lean_share"]:              # one end on a 4x4 lying flat, the other end on the floor
                b = flat[int(rng.integers(len(flat)))]
                ca, sa = math.cos(b["yaw"]), math.sin(b["yaw"])
                a_ = rng.uniform(-0.4, 0.4) * b["L"]                 # where on the flat beam the end rests
                px, py = b["x"] + a_ * ca, b["y"] + a_ * sa
                yaw = b["yaw"] + rng.choice((-1, 1)) * rng.uniform(math.radians(55), math.radians(90))
                off = rng.uniform(0.32, 0.45) * L                    # the crossing near one end of the new beam
                cx, cy = px + off * math.cos(yaw), py + off * math.sin(yaw)
            elif len(beams) >= 2 and rng.random() < p["bridge_share"]:   # laid across two beams: open space under it
                b1, b2 = rng.choice(len(beams), 2, replace=False); b1, b2 = beams[int(b1)], beams[int(b2)]
                dx, dy = b2["x"] - b1["x"], b2["y"] - b1["y"]; dd = math.hypot(dx, dy)
                if not 0.3 < dd < 1.5:
                    continue
                yaw = math.atan2(dy, dx) + rng.uniform(-0.2, 0.2); L = min(1.83, dd + rng.uniform(0.3, 0.6))
                cx, cy = (b1["x"] + b2["x"]) / 2, (b1["y"] + b2["y"]) / 2
            elif beams and rng.random() < p["aimed_share"]:          # dropped across a beam already there
                b = beams[int(rng.integers(len(beams)))]
                yaw = b["yaw"] + rng.choice((-1, 1)) * rng.uniform(math.radians(35), math.radians(90))
                off = rng.uniform(-0.6, 0.6) * L / 2
                cx, cy = b["x"] - off * math.cos(yaw) + rng.uniform(-0.2, 0.2), b["y"] - off * math.sin(yaw) + rng.uniform(-0.2, 0.2)
            else:
                cx, cy = rng.uniform(-A + 0.2, A - 0.2), rng.uniform(-A + 0.2, A - 0.2)
            cx, cy = float(np.clip(cx, -A, A)), float(np.clip(cy, -A, A))
            c, s = math.cos(yaw), math.sin(yaw)
            ts = np.linspace(-L / 2, L / 2, 61)
            sup = np.zeros_like(ts)
            for w in (-BEAM / 2, 0.0, BEAM / 2):                     # supports under the beam's width
                sup = np.maximum(sup, top_at(cx + ts * c - w * s, cy + ts * s + w * c))
            # upper hull of (t, sup); the edge spanning t = 0 is where the beam rests
            pts = list(zip(ts, sup)); hull = []
            for q in pts:
                while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0])) >= 0:
                    hull.pop()
                hull.append(q)
            for a_, b_ in zip(hull[:-1], hull[1:]):
                if a_[0] <= 0 <= b_[0]:
                    break
            slope = (b_[1] - a_[1]) / max(b_[0] - a_[0], 1e-9); z0 = a_[1] + slope * (0 - a_[0])
            pitch = math.atan(slope)
            if abs(math.degrees(pitch)) <= p["max_pitch_deg"] and z0 + abs(slope) * L / 2 + BEAM <= p["max_top_m"]:
                break
        else:
            continue                                       # no resting place low enough: leave this beam out
        lifted = z0 > 0.005 or abs(slope) > 0.005
        zc = z0 + BEAM / 2 / math.cos(pitch)
        beams.append(dict(x=cx, y=cy, yaw=yaw, L=L, pitch=pitch, zc=zc, lifted=bool(lifted)))
        # this beam's top into the support map
        tt = np.linspace(-L / 2, L / 2, int(L / 0.01) + 1)
        for w in np.linspace(-BEAM / 2, BEAM / 2, 10):
            xx, yy = cx + tt * c - w * s, cy + tt * s + w * c
            i = np.clip(np.round((xx - xs[0]) / R1).astype(int), 0, len(xs) - 1); j = np.clip(np.round((yy - xs[0]) / R1).astype(int), 0, len(xs) - 1)
            TOP[i, j] = np.maximum(TOP[i, j], z0 + tt * slope + BEAM / math.cos(pitch))
    h = np.zeros((N, N), np.float32); ht = np.zeros((N, N), np.float32)
    boxes = [(0.0, 0.0, -0.05, TILE / 2, TILE / 2, 0.05, 0.0, 0.0, "ground", 0, True)]
    for b in beams:
        c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
        u = (GX - b["x"]) * c + (GY - b["y"]) * s; v = -(GX - b["x"]) * s + (GY - b["y"]) * c
        m = (np.abs(u) <= b["L"] / 2) & (np.abs(v) <= BEAM / 2)
        topz = b["zc"] + BEAM / 2 / math.cos(b["pitch"]) + u[m] * math.tan(b["pitch"])
        ht[m] = np.maximum(ht[m], topz)
        if not b["lifted"]:
            h[m] = np.maximum(h[m], topz)
        boxes.append((b["x"], b["y"], b["zc"], b["L"] / 2, BEAM / 2, BEAM / 2, b["yaw"], b["pitch"], "beam", 1, not b["lifted"]))
    meta = dict(params=p, scan_top=True, cross_rule=False,   # beams may be stepped on, not only over (eval/ladder.py)
                realised=dict(primitive_counts=dict(ground=1, beam=len(beams)), lifted=sum(b["lifted"] for b in beams),
                              max_top_m=r4(ht.max()), beams=[dict(length=r4(b["L"]), yaw_deg=r4(math.degrees(b["yaw"])), pitch_deg=r4(math.degrees(b["pitch"])),
                                                                  lifted=b["lifted"], top_m=r4(b["zc"] + BEAM / 2)) for b in beams]))
    E = A + 1.2
    routes = [[(-E, 0.0), (0.0, 0.0), (E, 0.0)], [(0.0, -E), (0.0, 0.0), (0.0, E)], [(-E * 0.8, -E * 0.8), (0.0, 0.0), (E * 0.8, E * 0.8)]]
    routes += [r[::-1] for r in routes[:2]]
    return meta, h, ht, boxes, [], routes


# ------------------------------------------------------------------ writing
def quat(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(-pitch / 2), math.sin(-pitch / 2)
    # yaw about z, then pitch about the beam's own y (nose up for positive slope along +x)
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


def write(out, ttype, maker, labels, nvar=3, seed0=None):
    metas, H, HT, B, M, bs, ms = [], [], [], [], [], [0], [0]
    for level in range(LEVELS):
        for v in range(nvar):
            meta, h, ht, boxes, meshes, routes = maker(level, v)
            tid = "%s_L%d_v%d" % (ttype, level, v)
            zz = lambda x, y: float(ht[int(np.clip(round((x - C0) / RES), 0, N - 1)), int(np.clip(round((y - C0) / RES), 0, N - 1))])
            R = []
            for k, P in enumerate(routes):
                yaw = math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0])
                R.append(dict(source_index=k, start=[P[0][0], P[0][1], yaw], waypoints=[list(q) for q in P[1:]], target=list(P[-1]),
                              length_m=round(float(sum(math.dist(a, b) for a, b in zip(P[:-1], P[1:]))), 3), z=[zz(*q) for q in P],
                              clearance_m=[9.99] * len(P), min_clearance_along_route_m=9.99))
            m = dict(tile_id=tid, type=ttype, level=level, difficulty=round(level / 9, 4), seed=(seed0 if seed0 is not None else (300000 if ttype == "wedge_field" else 400000)) + 100 * level + v,
                     variant=v, variant_kind=None, size_m=[TILE, TILE], resolution_m=RES, shape=[N, N], origin=[0.0, 0.0, 0.0], cell0_center=[C0, C0],
                     n_boxes=len(boxes), n_meshes=len(meshes), floor_height_range_m=[0.0, r4(h.max())], top_height_max_m=r4(ht.max()),
                     spawns=[dict(x=R[0]["start"][0], y=R[0]["start"][1], yaw=R[0]["start"][2], z=0.0, clearance_m=9.99, floor_range_r20_m=0.0,
                                  source="generator", note="route 0 start", clearance_props_m=1000.0)],
                     spawns_rejected=[], routes=R, targets=[r["target"] for r in R], raw_targets_unchecked=[], npz=ttype + ".npz", index=len(metas))
            m.update(meta)
            metas.append(m); H.append(h); HT.append(ht); B += boxes; M += meshes; bs.append(len(B)); ms.append(len(M))
    Bc = np.array([b[:3] for b in B], np.float32); Bh = np.array([b[3:6] for b in B], np.float32)
    Bq = np.array([quat(b[6], b[7]) for b in B], np.float32)
    vs = np.cumsum([0] + [len(m[0]) for m in M]).astype(np.int32); fs = np.cumsum([0] + [len(m[1]) for m in M]).astype(np.int32)
    Vall = np.concatenate([m[0] for m in M]) if M else np.zeros((0, 3), np.float32)
    Fall = np.concatenate([m[1] for m in M]) if M else np.zeros((0, 3), np.int32)
    aabb_c = np.array([(m[0].min(0) + m[0].max(0)) / 2 for m in M], np.float32).reshape(-1, 3)
    aabb_h = np.array([(m[0].max(0) - m[0].min(0)) / 2 for m in M], np.float32).reshape(-1, 3)
    np.savez_compressed(out / (ttype + ".npz"),
        height=np.stack(H), height_top=np.stack(HT), obstacle_mask=np.zeros((len(H), N, N), bool),
        tile_level=np.array([m["level"] for m in metas], np.int32), tile_difficulty=np.array([m["difficulty"] for m in metas]),
        tile_seed=np.array([m["seed"] for m in metas], np.int32), tile_variant=np.array([m["variant"] for m in metas], np.int32),
        tile_id=np.array([m["tile_id"] for m in metas]), resolution=np.float32(RES), size=np.array([TILE, TILE], np.float32),
        cell0_center=np.array([C0, C0], np.float32), labels=np.array(labels),
        box_start=np.array(bs, np.int32), box_center=Bc, box_half=Bh, box_quat=Bq, box_yaw=np.array([b[6] for b in B], np.float32),
        box_upright=np.array([abs(b[7]) < 1e-6 for b in B]), box_role=np.array([b[9] for b in B], np.uint8),
        box_in_raster=np.array([b[10] for b in B]), box_label=np.array([labels.index(b[8]) for b in B], np.int16),
        box_gen_group=np.array([b[8] != "ground" for b in B], np.uint8),
        # loose objects (make_debris.py): mass in kg (0 = fixed), sliding friction, shape (0 box, 1 cylinder along the box's own x)
        box_mass=np.array([b[11] if len(b) > 11 else 0.0 for b in B], np.float32), box_friction=np.array([b[12] if len(b) > 12 else 1.0 for b in B], np.float32),
        box_shape=np.array([b[13] if len(b) > 13 else 0 for b in B], np.uint8),
        mesh_start=np.array(ms, np.int32), mesh_vert_start=vs, mesh_face_start=fs, mesh_vertices=Vall, mesh_faces=Fall,
        mesh_role=np.zeros(len(M), np.uint8), mesh_in_raster=np.ones(len(M), bool), mesh_label=np.full(len(M), labels.index("wedge") if "wedge" in labels else 0, np.int16),
        mesh_gen_group=np.ones(len(M), np.uint8), mesh_aabb_center=aabb_c, mesh_aabb_half=aabb_h)
    json.dump(dict(type=ttype, npz=ttype + ".npz", n_tiles=len(metas), labels=labels, tiles=metas), open(out / (ttype + ".json"), "w"), indent=1)
    print("%d %s tiles, %d routes" % (len(metas), ttype, sum(len(m["routes"]) for m in metas)))
    return metas


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    W = write(out, "wedge_field", wedge_tile, ["ground", "wedge"])
    for m in W:
        if m["level"] in (0, 4, 9) and m["variant"] == 0:
            r = m["realised"]; print("  L%d: %d x %d cells of %.2f m, %d wedges, max %.2f m, trap gaps %s" % (m["level"], r["cells"], r["cells"], r["cell_m"][0], len(r["wedges"]), r["max_height_m"], [t[2] for t in r["trap_gaps"]]))
    P = write(out, "beam_pile", pile_tile, ["ground", "beam"])
    for m in P:
        if m["level"] in (0, 4, 9) and m["variant"] == 0:
            r = m["realised"]; print("  L%d: %d beams, %d lifted, highest top %.2f m" % (m["level"], len(r["beams"]), r["lifted"], r["max_top_m"]))
