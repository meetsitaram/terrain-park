"""A chained obstacle course in one tile (user, 2026-11-26, a picture of a robot crossing beams, stairs, pillars, a ramp, wedges and
round shapes in one go: "I want this one as well").

Tile type `gauntlet`: one lane (1.4 -> 1.1 m wide by level) along x, seven parts with no flat ground between them:
  crossed 4x4s on the floor -> stairs up to a deck (0.5 -> 1.2 m) -> pillars of uneven height with gaps, the drop to the floor
  between them -> a short deck -> a ramp down -> faceted wedge planes tilting left and right -> round logs and domes on the floor.
Everything is fixed and in the floor raster (round shapes as their true profile at 2 cm). Three seeds per level
(700000 + 100 * level + variant). Routes: along the lane and back.

    python make_gauntlet.py ../../extended_v5      then add_turns_in_place.py and add_curved_routes.py (type gauntlet)
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF

lerp, r4, GX, GY = MF.lerp, MF.r4, MF.GX, MF.GY
N = 400
LABELS = ["ground", "stair_zone", "crossed_4x4", "step", "pillar", "deck"]   # stair_zone: an invisible marker of where the course is (for the eval), not geometry
# The 4x4s, stair steps, pillars and the short deck are also listed as boxes (in_raster True: the raster is unchanged), each from the
# floor up to its top as the raster has it, so a simulator can make them solid (2026-11-28: in a 4 cm height field their edges are
# one-cell slopes and feet sink > 5 cm into them; x2-perception docs/TROUBLESHOOTING_SIM.md). Ramp, wedge planes, logs and domes stay
# raster-only (smooth shapes).


def _tile(level, v, hcap):
    d = level / 9; rng = np.random.default_rng(700000 + 100 * level + v); U = rng.uniform
    P = dict(lane_m=r4(lerp(1.4, 1.1, d)), deck_m=[r4(lerp(0.45, 0.9, d)), r4(lerp(0.6, 1.2, d))], rise_m=[r4(lerp(0.12, 0.16, d)), r4(lerp(0.15, 0.20, d))], run_m=[0.24, 0.30],
             pillar_m=[r4(lerp(0.40, 0.24, d)), r4(lerp(0.50, 0.32, d))], pillar_gap_m=[0.03, r4(lerp(0.08, 0.20, d))], pillar_step_m=r4(lerp(0.03, 0.16, d)),
             ramp_deg=[r4(lerp(10, 18, d)), r4(lerp(14, 28, d))], wedge_tilt_deg=[r4(lerp(5, 12, d)), r4(lerp(10, 24, d))], round_radius_m=[0.06, r4(lerp(0.10, 0.20, d))],
             beams=[int(round(lerp(3, 5, d))), int(round(lerp(4, 8, d)))])
    W = P["lane_m"]; h = np.zeros((N, N), np.float32); lane = np.abs(GY) <= W / 2
    solid = []                                          # (cx, cy, cz, hx, hy, hz, yaw, pitch, label, role, in_raster)
    col = lambda x0, x1, y0, y1, top, lab, yaw=0.0: solid.append(((x0 + x1) / 2, (y0 + y1) / 2, top / 2, (x1 - x0) / 2, (y1 - y0) / 2, top / 2, yaw, 0.0, lab, 0, True))
    x = -3.5
    # 1 crossed 4x4s
    nb = int(rng.integers(P["beams"][0], P["beams"][1] + 1)); B = 0.089
    for k in range(nb):
        cx, cy, yaw, L = U(x + 0.1, x + 0.9), U(-W / 3, W / 3), U(0.3, 2.8), U(0.9, 1.8)
        c, s = math.cos(yaw), math.sin(yaw); u = (GX - cx) * c + (GY - cy) * s; w = -(GX - cx) * s + (GY - cy) * c
        m = (np.abs(u) <= L / 2) & (np.abs(w) <= B / 2)
        if not m.any():
            continue
        base = float(h[m].max()) if k >= 2 and rng.random() < 0.5 * d + 0.2 else 0.0      # some lie on the ones under them
        h[m] = np.maximum(h[m], min(base, 2 * B) + B)
        top = min(base, 2 * B) + B; solid.append((cx, cy, top / 2, L / 2, B / 2, top / 2, yaw, 0.0, "crossed_4x4", 0, True))
    x += 1.0
    # 2 stairs up
    H, rise, run = U(*P["deck_m"]), U(*P["rise_m"]), U(*P["run_m"]); H = min(H, hcap); n = max(2, int(round(H / rise))); rise = H / n
    while n * run > 1.7: run -= 0.01
    for k in range(1, n + 1):
        m = lane & (GX >= x + (k - 1) * run) & (GX < x + n * run + 0.5); h[m] = np.maximum(h[m], k * rise)
        col(x + (k - 1) * run, x + n * run + 0.5, -W / 2, W / 2, k * rise, "step")
    xs0 = x; x += n * run + 0.5
    # 3 pillars over the drop
    xp0 = x; tops = []; pc = []; z = H
    while x < xp0 + lerp(1.2, 1.7, d):
        s_ = U(*P["pillar_m"]); g = U(*P["pillar_gap_m"]); ny = max(1, int(W // (s_ + 0.03)))
        for j in range(ny):
            zt = float(np.clip(z + U(-1, 1) * P["pillar_step_m"], 0.3, H + 0.3))
            y0 = -W / 2 + j * (W / ny) + 0.015
            m = (GX >= x + g) & (GX < x + g + s_) & (GY >= y0) & (GY < y0 + W / ny - 0.03); h[m] = zt; tops.append(r4(zt))
            col(x + g, x + g + s_, y0, y0 + W / ny - 0.03, zt, "pillar")
            pc.append((x + g + s_ / 2, y0 + (W / ny - 0.03) / 2))
        x += g + s_
    x += U(*P["pillar_gap_m"])
    # 4 short deck, 5 ramp down
    m = lane & (GX >= x) & (GX < x + 0.35); h[m] = H; col(x, x + 0.35, -W / 2, W / 2, H, "deck"); x += 0.35
    t = math.tan(math.radians(U(*P["ramp_deg"]))); t_drawn = t; zend = U(0.25, 0.4) * min(1.0, H / 0.6); Lr = (H - zend) / t
    Lr = min(Lr, 3.2 - x - 1.5) if 3.2 - x - 1.5 > 0.6 else max(0.6, 3.6 - x - 1.4); t = (H - zend) / Lr
    m = lane & (GX >= x) & (GX < x + Lr); h[m] = np.maximum(H - t * (GX[m] - x), 0); x += Lr
    # 6 faceted wedge planes: each slab falls along x and tilts to one side
    nw = 2 if 3.75 - x > 1.5 else 1; Lw = min(0.55, (3.75 - x - 0.75) / nw); zc = zend
    for k in range(nw):
        tilt = math.tan(math.radians(U(*P["wedge_tilt_deg"]))) * (1 if k % 2 == 0 else -1); zn = zc * (0.45 if k < nw - 1 else 0.0) + 0.06
        m = lane & (GX >= x) & (GX < x + Lw)
        h[m] = np.maximum(zc + (zn - zc) * (GX[m] - x) / Lw + tilt * GY[m], 0.0); x += Lw; zc = zn
    # 7 round logs (across the lane) and domes
    xr0 = x; k = 0
    while x < 3.75:
        r = U(*P["round_radius_m"])
        if k % 2 == 0:                                      # a log lying across: a half-round ridge
            m = lane & (np.abs(GX - (x + r)) <= r); h[m] = np.maximum(h[m], np.sqrt(np.maximum(r * r - (GX[m] - x - r) ** 2, 0)))
        else:                                               # two or three domes side by side
            for cy in np.linspace(-W / 2 + r, W / 2 - r, 2 if W < 1.25 else 3) + U(-0.05, 0.05):
                dd = (GX - (x + r)) ** 2 + (GY - cy) ** 2; m = dd <= r * r; h[m] = np.maximum(h[m], np.sqrt(np.maximum(r * r - dd[m], 0)))
        x += 2 * r + U(0.0, 0.08); k += 1
    boxes = [(0.0, 0.0, -0.05, 4.0, 4.0, 0.05, 0.0, 0.0, "ground", 0, True), ((xs0 + xr0) / 2, 0.0, H / 2, (xr0 - xs0) / 2, W / 2, H / 2, 0.0, 0.0, "stair_zone", 0, True)] + solid
    # the waypoint among the pillars is a pillar centre: a point over a gap can never be reached at standing height (2026-11-28)
    pts = [(-3.75, 0.0), (xs0 - 0.1, 0.0), (xp0 - 0.25, 0.0), min(pc, key=lambda c: (c[0] - xp0 - 1.0) ** 2 + c[1] ** 2), (xr0 - 0.3, 0.0), (3.85, 0.0)]
    meta = dict(variant_kind=None, params=P, realised=dict(primitive_counts=dict(ground=1), deck_m=r4(H), stairs=dict(rise=r4(rise), run=r4(run), steps=n),
                pillar_tops_m=[min(tops), max(tops)], pillars=len(tops), ramp_deg=r4(math.degrees(math.atan(t))), ramp_deg_drawn=r4(math.degrees(math.atan(t_drawn))), beams=nb))
    return meta, h, h.copy(), boxes, [], [pts, pts[::-1]]



def tile(level, v):
    """The ramp is never steeper than the angle drawn for the level (10-14 deg at level 0, 18-28 deg at level 9). When the lane
    is too short for the deck's height at that angle, the deck (and with it the stairs and pillars) is built lower, 6 % at a time,
    with the same random draws. Before 2026-11-28 the ramp's length was clamped instead and its slope reached 56 deg (user:
    "that is massively steep for the robot")."""
    hcap = 9.9
    for _ in range(40):
        out = _tile(level, v, hcap)
        r = out[0]["realised"]
        if r["ramp_deg"] <= r["ramp_deg_drawn"] + 0.5:
            return out
        hcap = min(hcap, r["deck_m"]) * 0.94
    raise RuntimeError("gauntlet L%d v%d: the ramp does not fit" % (level, v))


if __name__ == "__main__":
    M = MF.write(pathlib.Path(sys.argv[1]), "gauntlet", tile, LABELS, nvar=3, seed0=700000)
    for m in M:
        if m["level"] in (0, 5, 9) and m["variant"] == 0:
            r = m["realised"]; print("  L%d deck %.2f m, %d risers of %.2f, %d pillars %s m, ramp %.0f deg, %d 4x4s" % (m["level"], r["deck_m"], r["stairs"]["steps"], r["stairs"]["rise"], r["pillars"], r["pillar_tops_m"], r["ramp_deg"], r["beams"]))
