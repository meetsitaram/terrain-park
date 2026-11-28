"""Stairs modelled on real places (user, 2026-11-26: a Gaussian-splat scan of a home stairwell and Google Maps screenshots:
"build those kind of stairs and add them to our terrain map ... use that as reference and create clean stairs along with side
rails, so we dont need to include those splats in our repo").

One tile type, `real_stairs`, thirteen kinds per level (seeds 500000 + 100 * level + variant). Nothing of the scan or the photos is
in the set: the geometry is generated from the dimensions read off them.
  v0 stairwell       the scanned home stairwell (stairs1: flights of 7 risers, rise 0.15-0.17 m, run 0.25 m, 1.1 m between walls,
                     landings 1.1-1.3 m): a flight between walls, a landing, the return flight beside it, wall handrails
  v1 grand_flare     an opera-house grand stair: a wide central flight whose lowest steps flare out with bowed fronts, a
                     landing, flights to the left and right; solid balustrades
  v2 curved_base     a civic-hall stair: a very wide flight on a fan of rounded steps, iron rails on posts
  v3 rough_concrete  a hillside alley stair: every riser and tread a different size, worn sloping treads, a bend, curb walls
  v4 bleachers       stadium seating: tiers with an aisle of half steps, bench planks on both sides, a rail in the aisle
  v5 trail_timber    a park trail: long gravel treads sloping uphill behind timber risers, a winding line, banks falling
                     away at the sides, posts with two cables on both sides
  v6 roof_seams      a zinc roof: pitched planes meeting at a ridge and in valleys, raised seams every 0.6 m down the slope
                     and battens across it
Second batch (user, 2026-11-26: "some more good and bad stairs along with different types like spiral, patio stairs"), from
stair-design references (rise 150-180 mm, run 280-305 mm, landing after 10-12 risers; the "bad" 255 x 255 mm stair):
  v7  code_good       a comfortable regulation stair: two flights in line with a landing between, baluster rails
  v8  steep_bad       a steep narrow flight with no landing (rise up to 0.255 m on a 0.20-0.255 m run) and one odd riser
  v9  open_riser_deck deck stairs from a concrete pad: tread boards with nothing under them between two stringers, deck rail
  v10 patio_wide      two to four broad low steps wrapping two sides of a patio deck
  v11 spiral          wedge treads around a centre post (up to 330 deg, 30 deg a tread), outer rail, a landing at the top
  v12 winder          a space-saving quarter turn: three wedge treads at the corner in place of a landing
  v13 home_nosed     the user's own home stair (photos, 2026-11-27: "I don't see any stair section similar to these"): thick tread
                     slabs (4.5-5.5 cm) that stick out past the riser AND past the open side (2.5 -> 4.5 cm), closed risers, a
                     quarter turn at a square landing, a wall on the outer side and three slanted rail bars on the open side
By level (0 -> 9) risers, slopes and irregularity grow and widths shrink (each kind's ranges: `params`).
Floor raster: stair bodies, treads, banks, roof. Boxes not in the raster: walls, balustrades, rails, posts, cables, benches
(tall or open underneath). `height_top` has their tops. A `stair_step` box (in the raster) marks each flight for the eval.

    python make_real_stairs.py ../../extended_v5      then add_turns_in_place.py and add_curved_routes.py
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_fields as MF

N, RES, C0 = 400, 0.02, -3.99
GX, GY = MF.GX, MF.GY
KINDS = ("stairwell", "grand_flare", "curved_base", "rough_concrete", "bleachers", "trail_timber", "roof_seams",
         "code_good", "steep_bad", "open_riser_deck", "patio_wide", "spiral", "winder", "home_nosed")
LABELS = ["ground", "stair_step", "stair_zone", "wall", "rail", "post", "bench", "tread"]   # stair_zone: an invisible marker of where a flight is (for the eval), not geometry
lerp = MF.lerp
r4 = MF.r4


class Tile:
    def __init__(self):
        self.h = np.zeros((N, N), np.float32); self.boxes = [(0.0, 0.0, -0.05, 4.0, 4.0, 0.05, 0.0, 0.0, "ground", 0, True)]
        self.top = []                                      # (mask, z) of things not in the raster, for height_top

    def uv(self, p, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return (GX - p[0]) * c + (GY - p[1]) * s, -(GX - p[0]) * s + (GY - p[1]) * c

    def solid(self, p, yaw, u0, u1, w, z):
        """The raster column u0..u1 x w (along yaw from p), floor to z, also as a box (in_raster True: the raster is unchanged), so
        a simulator can make it solid (2026-11-28: in a 4 cm height field a riser edge is a one-cell slope and feet sink > 5 cm into
        it; x2-perception docs/TROUBLESHOOTING_SIM.md). Only rectangles: bowed, wedge and sloping treads stay raster-only."""
        if z > 0.005 and u1 > u0:
            q = off(p, yaw, (u0 + u1) / 2, 0.0)
            self.boxes.append((q[0], q[1], z / 2, (u1 - u0) / 2, w / 2, z / 2, yaw, 0.0, "tread", 0, True))

    def slab(self, p, yaw, u0, u1, w, z):
        u, v = self.uv(p, yaw); m = (u >= u0) & (u < u1) & (np.abs(v) <= w / 2)
        self.h[m] = np.maximum(self.h[m], z); self.solid(p, yaw, u0, u1, w, z)

    def flight(self, p, yaw, n, rise, run, w, z0, flare=0.0, bulge=0.0, nb=0, tail=0.0):
        """n risers going up along yaw from p (the first riser's middle). The lowest nb steps are wider by up to `flare` and
        their fronts bow out by up to `bulge` (a parabola across the width). `tail`: the top tread runs on this far."""
        u, v = self.uv(p, yaw)
        for k in range(1, n + 1):
            f = max(0.0, 1 - (k - 1) / nb) if nb else 0.0
            wk = w + flare * f
            front = (k - 1) * run - bulge * f * np.clip(1 - (2 * v / wk) ** 2, 0, 1)
            m = (u >= front) & (u < n * run + tail) & (np.abs(v) <= wk / 2)
            self.h[m] = np.maximum(self.h[m], z0 + k * rise)
            if not (bulge and f):                          # a straight front: a box
                self.solid(p, yaw, (k - 1) * run, n * run + tail, wk, z0 + k * rise)
        c, s = math.cos(yaw), math.sin(yaw); L = n * run
        self.boxes.append((p[0] + c * L / 2, p[1] + s * L / 2, z0 + n * rise / 2, L / 2, w / 2, n * rise / 2, yaw, 0.0, "stair_zone", 0, True))
        return (p[0] + c * L, p[1] + s * L), z0 + n * rise

    def steps(self, p, yaw, rises, runs, w, z0, tail=0.0):
        """A flight whose risers and treads are given one by one (uneven stairs)."""
        u, v = self.uv(p, yaw); z, x = z0, 0.0; L = sum(runs)
        for r_, g_ in zip(rises, runs):
            z += r_; m = (u >= x) & (u < L + tail) & (np.abs(v) <= w / 2); self.h[m] = np.maximum(self.h[m], z); self.solid(p, yaw, x, L + tail, w, z); x += g_
        c, s = math.cos(yaw), math.sin(yaw)
        self.boxes.append((p[0] + c * L / 2, p[1] + s * L / 2, (z0 + z) / 2, L / 2, w / 2, (z - z0) / 2, yaw, 0.0, "stair_zone", 0, True))
        return (p[0] + c * L, p[1] + s * L), z

    def board(self, p, yaw, u0, u1, w, z, thick=0.04):
        """A tread board with open space under it (not in the raster; the eval scores it as a stair)."""
        a, b = off(p, yaw, u0, 0.0), off(p, yaw, u1, 0.0)
        self.box(a, b, w, z - thick, z, "stair_step", role=1)

    def rail(self, a, b, za, zb, hgt=0.93, every=1.0):
        """A handrail from a (ground za) to b (ground zb) on posts."""
        self.box(a, b, 0.05, za + hgt - 0.05, za + hgt, "rail", z1b=zb + hgt)
        n = max(1, int(round(math.dist(a, b) / every)))
        for k in range(n + 1):
            q = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
            self.post(q, za + (zb - za) * k / n, hgt - 0.05, 0.05)

    def box(self, a, b, thick, z0, z1, label, role=2, z1b=None):
        """A box from a to b (plan), `thick` wide, bottom z0, top z1 (z1b at b: a sloping rail or cable). Not in the raster."""
        L = math.dist(a, b); yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        if z1b is None or abs(z1b - z1) < 1e-6:
            self.boxes.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (z0 + z1) / 2, L / 2, thick / 2, (z1 - z0) / 2, yaw, 0.0, label, role, False))
            u, v = self.uv(a, yaw); self.top.append(((u >= 0) & (u <= L) & (np.abs(v) <= thick / 2), z1))
        else:                                              # sloping bar of section (z1 - z0)
            pitch = math.atan2(z1b - z1, L); t = z1 - z0
            self.boxes.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (z1 + z1b) / 2 - t / 2, math.hypot(L, z1b - z1) / 2, thick / 2, t / 2, yaw, pitch, label, role, False))
            u, v = self.uv(a, yaw); m = (u >= 0) & (u <= L) & (np.abs(v) <= thick / 2)
            self.top.append((m, z1 + (z1b - z1) * np.clip(u / L, 0, 1)))

    def post(self, p, z0, hgt, size=0.06):
        self.box((p[0] - size / 2, p[1]), (p[0] + size / 2, p[1]), size, z0, z0 + hgt, "post")

    def height_at(self, x, y):
        return float(self.h[int(np.clip(round((x - C0) / RES), 0, N - 1)), int(np.clip(round((y - C0) / RES), 0, N - 1))])

    def finish(self):
        ht = self.h.copy()
        for m, z in self.top:
            zz = z[m] if isinstance(z, np.ndarray) else z
            ht[m] = np.maximum(ht[m], zz)
        return self.h, ht


def off(p, yaw, du, dv):
    return (p[0] + du * math.cos(yaw) - dv * math.sin(yaw), p[1] + du * math.sin(yaw) + dv * math.cos(yaw))


def stairwell(d, rng):
    P = dict(rise_m=[r4(lerp(0.14, 0.17, d)), r4(lerp(0.16, 0.20, d))], run_m=[r4(lerp(0.27, 0.23, d)), r4(lerp(0.30, 0.25, d))],
             risers=[int(round(lerp(4, 7, d))), int(round(lerp(6, 8, d)))], width_m=[r4(lerp(1.2, 0.95, d)), r4(lerp(1.3, 1.1, d))], landing_m=[1.1, 1.3])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W, Lg = U("rise_m"), U("run_m"), U("width_m"), U("landing_m"); n = int(rng.integers(P["risers"][0], P["risers"][1] + 1))
    g = 0.06; ya, yb = -(W / 2 + g), W / 2 + g; x0 = -1.6 - n * run / 2
    (xe, _), za = T.flight((x0, ya), 0.0, n, rise, run, W, 0.0)
    T.slab((xe, 0.0), 0.0, 0.0, Lg, 2 * W + 2 * g, za)                                  # landing across both flights
    (_, _), zb = T.flight((xe, yb), math.pi, n, rise, run, W, za)
    T.slab((x0, yb), math.pi, 0.0, min(1.6, x0 + 3.9), W, zb)                            # upper floor
    wh = 1.0
    T.box((x0 - 0.02, 0.0), (xe, 0.0), 2 * g, 0.0, zb + wh, "wall")                      # wall between the flights
    T.box((x0, ya - W / 2 - 0.05), (xe + Lg + 0.05, ya - W / 2 - 0.05), 0.10, 0.0, za + wh + n * rise * 0.3, "wall")
    T.box((x0 - min(1.6, x0 + 3.9), yb + W / 2 + 0.05), (xe + Lg + 0.05, yb + W / 2 + 0.05), 0.10, 0.0, zb + wh, "wall")
    T.box((xe + Lg + 0.05, ya - W / 2), (xe + Lg + 0.05, yb + W / 2), 0.10, 0.0, zb + wh, "wall")
    T.box((x0 - min(1.6, x0 + 3.9), yb - W / 2 - 0.02), (x0 - 0.05, yb - W / 2 - 0.02), 0.06, zb, zb + wh, "rail")   # guard at the upper floor's open edge
    T.box((x0, ya + W / 2 - 0.06), (xe, ya + W / 2 - 0.06), 0.05, 0.86, 0.90, "rail", z1b=za + 0.90)   # handrails on the middle wall
    T.box((xe, yb - W / 2 + 0.06), (x0, yb - W / 2 + 0.06), 0.05, za + 0.86, za + 0.90, "rail", z1b=zb + 0.90)
    xs, xu = max(-3.6, x0 - 1.0), x0 - min(1.6, x0 + 3.9) + 0.5
    R = [[(xs, ya), (xe + Lg / 2, ya), (xe + Lg / 2, yb), (xu, yb)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), risers_per_flight=n, landing=r4(Lg), top=r4(zb)), R + [R[0][::-1]]


def grand_flare(d, rng):
    P = dict(rise_m=[r4(lerp(0.12, 0.15, d)), r4(lerp(0.14, 0.18, d))], run_m=[r4(lerp(0.36, 0.29, d)), r4(lerp(0.40, 0.32, d))],
             centre_risers=[int(round(lerp(4, 7, d))), int(round(lerp(6, 10, d)))], side_risers=[int(round(lerp(2, 4, d))), int(round(lerp(3, 6, d)))],
             centre_width_m=[r4(lerp(2.6, 2.0, d)), r4(lerp(3.0, 2.4, d))], flare_m=[0.8, 1.4], bow_m=[0.3, 0.6])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W = U("rise_m"), U("run_m"), U("centre_width_m"); n1 = int(rng.integers(P["centre_risers"][0], P["centre_risers"][1] + 1))
    n2 = int(rng.integers(P["side_risers"][0], P["side_risers"][1] + 1)); ws = 1.3; nb = min(4, n1 - 1)
    x0 = -1.9 - n1 * run / 2 + 0.6
    (xe, _), z1 = T.flight((x0, 0.0), 0.0, n1, rise, run, W, 0.0, flare=U("flare_m"), bulge=U("bow_m"), nb=nb)
    Ld = 1.5; T.slab((xe, 0.0), 0.0, 0.0, Ld, W, z1)
    xm = xe + Ld / 2
    tops = []
    for sgn in (1, -1):
        (px, py), z2 = T.flight((xm, sgn * W / 2), sgn * math.pi / 2, n2, rise, run, ws, z1)
        T.slab((px, py), sgn * math.pi / 2, 0.0, 1.3, ws, z2); tops.append((px, py + sgn * 0.65))
        for e in (-1, 1):                                                                # balustrades of the side flight
            T.box((xm + e * (ws / 2 + 0.07), sgn * W / 2), (xm + e * (ws / 2 + 0.07), py + sgn * 1.3), 0.14, 0.0, z2 + 0.95, "wall")
        T.box((xm - ws / 2, py + sgn * 1.37), (xm + ws / 2, py + sgn * 1.37), 0.14, 0.0, z2 + 0.95, "wall")
    for sgn in (1, -1):                                                                  # balustrades of the central flight, above the flared steps
        T.box((x0 + nb * run, sgn * (W / 2 + 0.07)), (xm - ws / 2 - 0.14, sgn * (W / 2 + 0.07)), 0.14, 0.0, z1 + 0.95, "wall")
    T.box((xe + Ld + 0.07, -W / 2 - 0.14), (xe + Ld + 0.07, W / 2 + 0.14), 0.14, 0.0, z1 + 0.95, "wall")
    xs = max(-3.6, x0 - 1.4)
    R = [[(xs, 0.0), (xm - 0.2, 0.0), (xm, tops[0][1] - 0.3)], [(xs, -0.8), (xm - 0.2, -0.2), (xm, tops[1][1] + 0.3)], [(xm, tops[0][1] - 0.3), (xm, 0.0), (xm, tops[1][1] + 0.3)]]
    return T, P, dict(rise=r4(rise), run=r4(run), centre_width=r4(W), centre_risers=n1, side_risers=n2, top=r4(z1 + n2 * rise)), R + [R[0][::-1], R[1][::-1]]


def curved_base(d, rng):
    P = dict(rise_m=[r4(lerp(0.12, 0.15, d)), r4(lerp(0.14, 0.18, d))], run_m=[r4(lerp(0.34, 0.28, d)), r4(lerp(0.38, 0.30, d))],
             risers=[int(round(lerp(6, 10, d))), int(round(lerp(8, 14, d)))], width_m=[r4(lerp(2.8, 2.2, d)), r4(lerp(3.2, 2.6, d))], fan_steps=[4, 6], fan_bow_m=[0.7, 1.1], fan_flare_m=[1.2, 1.8])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W = U("rise_m"), U("run_m"), U("width_m"); n = int(rng.integers(P["risers"][0], P["risers"][1] + 1)); nb = int(rng.integers(4, 7))
    x0 = -1.4
    while x0 + n * run > 2.7: n -= 1
    (xe, _), z = T.flight((x0, 0.0), 0.0, n, rise, run, W, 0.0, flare=U("fan_flare_m"), bulge=U("fan_bow_m"), nb=min(nb, n - 2), tail=3.9 - (x0 + n * run))
    nbb = min(nb, n - 2)
    for sgn in (1, -1):                                                                  # iron rail on posts from above the fan to the top
        y = sgn * (W / 2 - 0.05); a, b = (x0 + nbb * run, y), (xe, y)
        T.box(a, b, 0.05, nbb * rise + 0.88, nbb * rise + 0.93, "rail", z1b=z + 0.93)
        for k in range(nbb, n + 1, 3):
            T.post((x0 + k * run, y), k * rise, 0.9, 0.05)
        T.box((xe, sgn * (W / 2 + 0.05)), (3.85, sgn * (W / 2 + 0.05)), 0.08, z, z + 0.95, "rail")
    xs = -3.5
    R = [[(xs, 0.0), (x0 + n * run / 2, 0.0), (min(3.3, xe + 1.0), 0.0)], [(xs + 0.4, -1.9), (x0 + nbb * run, -0.5), (min(3.3, xe + 1.0), 0.4)], [(xs + 0.4, 1.7), (x0 + nbb * run, 0.6), (min(3.3, xe + 1.0), -0.3)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), risers=n, fan_steps=nbb, top=r4(z)), R + [R[0][::-1], R[1][::-1]]


def rough_concrete(d, rng):
    P = dict(rise_m=[r4(lerp(0.10, 0.12, d)), r4(lerp(0.17, 0.25, d))], run_m=[r4(lerp(0.30, 0.22, d)), r4(lerp(0.60, 0.50, d))], steps=[int(round(lerp(6, 10, d))), int(round(lerp(9, 15, d)))],
             width_m=[r4(lerp(1.3, 0.9, d)), r4(lerp(1.6, 1.3, d))], tread_tilt_deg=r4(lerp(1.0, 5.0, d)), bend_deg=[r4(lerp(10, 25, d)), r4(lerp(25, 50, d))], curb_m=[0.3, 1.1])
    T = Tile(); n = int(rng.integers(P["steps"][0], P["steps"][1] + 1))
    bend = math.radians(rng.uniform(*P["bend_deg"])) * rng.choice((-1, 1)); kb = n // 2
    p, yaw, z = (-2.6, -bend * 1.2), 0.0, 0.0; pts = [(-3.5, p[1])]; steps = []; tilt = math.tan(math.radians(P["tread_tilt_deg"]))
    for k in range(n):
        if k == kb: yaw += bend
        rise, run, w = rng.uniform(*P["rise_m"]), rng.uniform(*P["run_m"]), rng.uniform(*P["width_m"])
        if not (abs(p[0] + run * math.cos(yaw)) < 3.0 and abs(p[1] + run * math.sin(yaw)) < 3.0): break
        z += rise; u, v = T.uv(p, yaw); m = (u >= 0) & (u < 4.5) & (np.abs(v) <= w / 2)
        a, b = rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)                        # worn tread: tilted along and across
        surf = z + a * np.clip(u, 0, run) + b * v
        T.h[m] = np.maximum(T.h[m], surf[m]); steps.append((r4(rise), r4(run), r4(w)))
        for sgn in (1, -1):                                                              # curb walls of uneven height
            ch = rng.uniform(*P["curb_m"]); T.box(off(p, yaw, 0.0, sgn * (w / 2 + 0.12)), off(p, yaw, run + 0.02, sgn * (w / 2 + 0.12)), 0.24, 0.0, z + ch, "wall")
        pts.append(off(p, yaw, run / 2, 0.0)); p = off(p, yaw, run, 0.0)
    T.slab(p, yaw, 0.0, 1.2, 1.5, z); end = off(p, yaw, 0.7, 0.0)                         # top landing
    u, v = T.uv(p, yaw); keep = (u < 1.2) | (np.abs(v) > 2.0)                             # cut the treads' run-on beyond the landing
    cut = (u >= 1.2) & (np.abs(v) <= 2.0); T.h[cut] = 0.0
    q0 = off((-2.6, -bend * 1.2), 0.0, 0.0, 0.0)
    T.boxes.append(((q0[0] + p[0]) / 2, (q0[1] + p[1]) / 2, z / 2, math.dist(q0, p) / 2 + 0.3, 1.0, z / 2, math.atan2(p[1] - q0[1], p[0] - q0[0]), 0.0, "stair_zone", 0, True))
    R = [pts + [end]]
    return T, P, dict(steps=len(steps), rise_min_max=[min(s[0] for s in steps), max(s[0] for s in steps)], run_min_max=[min(s[1] for s in steps), max(s[1] for s in steps)],
                      bend_deg=r4(math.degrees(bend)), top=r4(z)), R + [R[0][::-1]]


def bleachers(d, rng):
    P = dict(tier_rise_m=[r4(lerp(0.20, 0.30, d)), r4(lerp(0.26, 0.40, d))], tier_depth_m=[r4(lerp(0.85, 0.72, d)), r4(lerp(0.90, 0.78, d))], tiers=[int(round(lerp(4, 6, d))), int(round(lerp(5, 8, d)))],
             aisle_m=[r4(lerp(1.4, 1.1, d)), r4(lerp(1.5, 1.2, d))], seat_height_m=0.43, seat_depth_m=0.25, half_step_above_rise_m=0.22, aisle_rail_from_level=5)
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    R_, D, A = U("tier_rise_m"), U("tier_depth_m"), U("aisle_m"); n = int(rng.integers(P["tiers"][0], P["tiers"][1] + 1)); x0 = -2.2
    while x0 + n * D > 3.2: n -= 1
    for k in range(1, n + 1):                                                            # tiers across the whole width
        T.slab((x0 + (k - 1) * D, 0.0), 0.0, 0.0, 3.9 - (x0 + (k - 1) * D), 6.4, k * R_)
        if R_ > P["half_step_above_rise_m"]:                                             # the aisle's half step
            T.slab((x0 + (k - 1) * D - D / 2, 0.0), 0.0, 0.0, D / 2 + 0.01, A, (k - 0.5) * R_)
        for sgn in (1, -1):                                                              # bench plank, open underneath
            a = (x0 + (k - 1) * D + D - 0.34, sgn * (A / 2 + 0.05)); b = (a[0], sgn * 3.15)
            T.box(a, b, P["seat_depth_m"], k * R_ + P["seat_height_m"] - 0.05, k * R_ + P["seat_height_m"], "bench")
    T.boxes.append((x0 + n * D / 2, 0.0, n * R_ / 2, n * D / 2, A / 2, n * R_ / 2, 0.0, 0.0, "stair_zone", 0, True))
    rail = d * 9 >= P["aisle_rail_from_level"] - 0.01
    if rail:                                                                             # rail segments on the aisle's centre line, a gap at every third tier
        for k in range(1, n, 3):
            a, b = (x0 + (k - 1) * D + 0.1, 0.0), (x0 + (k + 1) * D - 0.1, 0.0)
            T.box(a, b, 0.05, k * R_ + 0.80, k * R_ + 0.85, "rail", z1b=(k + 2) * R_ + 0.85)
            T.post(a, T.height_at(*a), 0.85, 0.05); T.post(b, T.height_at(*b), 0.85, 0.05)
    ya = A / 4 if rail else 0.0; km = max(2, n // 2); xr = x0 + (km - 1) * D + (D - 0.34 - 0.125) / 2
    xs, xt = -3.5, min(3.5, x0 + n * D + 0.2 if x0 + n * D + 0.5 < 3.6 else x0 + (n - 0.5) * D)
    R = [[(xs, ya), (x0 + n * D / 2, ya), (xt, ya)], [(xs, -ya), (xr, -ya), (xr, -2.6)], [(xr, 2.6), (xr, ya), (xt, ya)]]
    return T, P, dict(tier_rise=r4(R_), tier_depth=r4(D), tiers=n, aisle=r4(A), half_steps=bool(R_ > P["half_step_above_rise_m"]), aisle_rail=bool(rail), top=r4(n * R_)), R + [R[0][::-1], R[1][::-1]]


def trail_timber(d, rng):
    P = dict(riser_m=[0.10, r4(lerp(0.14, 0.22, d))], tread_m=[r4(lerp(1.2, 0.55, d)), r4(lerp(1.6, 0.95, d))], tread_slope_deg=[2.0, r4(lerp(4.0, 9.0, d))],
             turn_per_step_deg=r4(lerp(4.0, 14.0, d)), width_m=[r4(lerp(1.5, 1.1, d)), r4(lerp(1.8, 1.4, d))], bank_slope=0.6, post_spacing_m=1.7, cable_heights_m=[0.45, 0.85])
    T = Tile(); w = float(rng.uniform(*P["width_m"]))
    p, yaw, z = (-3.0, float(rng.uniform(-1.5, 1.5))), 0.0, 0.0; pts = [(-3.6, p[1])]; treads = []; side = {1: [], -1: []}; s_acc = 0.0
    T.slab((-3.9, p[1]), 0.0, 0.0, 0.9, w, 0.0)
    for k in range(40):
        yaw += math.radians(rng.uniform(-1, 1) * P["turn_per_step_deg"]) - 0.08 * math.copysign(1, p[1]) * (abs(p[1]) > 1.8) - 0.5 * yaw * (abs(yaw) > 1.0)
        L, r, sl = rng.uniform(*P["tread_m"]), rng.uniform(*P["riser_m"]), math.tan(math.radians(rng.uniform(*P["tread_slope_deg"])))
        e = off(p, yaw, L, 0.0)
        if abs(e[0]) > 3.2 or abs(e[1]) > 3.2: break
        u, v = T.uv(p, yaw); surf = z + r + sl * np.clip(u, 0, L + 0.3)
        m = (u >= 0) & (u < L + 0.3) & (np.abs(v) <= w / 2); T.h[m] = np.maximum(T.h[m], surf[m])
        bank = surf - 0.15 - P["bank_slope"] * np.maximum(0, np.abs(v) - w / 2)             # the hillside falling away beside the path
        mb = (u >= -0.2) & (u < L + 0.5) & (np.abs(v) > w / 2); T.h[mb] = np.maximum(T.h[mb], np.maximum(bank[mb], 0))
        treads.append((r4(r), r4(L), r4(math.degrees(math.atan(sl)))))
        for sgn in (1, -1):
            if not side[sgn] or s_acc >= P["post_spacing_m"] or k == 0:
                side[sgn].append(off(p, yaw, 0.1, sgn * (w / 2 + 0.12)))
        if s_acc >= P["post_spacing_m"]: s_acc = 0.0
        s_acc += L; pts.append(off(p, yaw, L / 2, 0.0)); z = z + r + sl * L; p = e
    T.slab(p, yaw, 0.0, 0.9, w, z); end = off(p, yaw, 0.5, 0.0)
    for sgn in (1, -1):
        side[sgn].append(off(p, yaw, 0.6, sgn * (w / 2 + 0.12)))
        zs = [T.height_at(*q) for q in side[sgn]]
        for q, zq in zip(side[sgn], zs): T.post(q, zq, 1.0, 0.12)
        for (a, za), (b, zb) in zip(zip(side[sgn][:-1], zs[:-1]), zip(side[sgn][1:], zs[1:])):
            for ch in P["cable_heights_m"]:
                T.box(a, b, 0.02, za + ch - 0.02, za + ch, "rail", z1b=zb + ch)
    T.boxes.append(((pts[0][0] + p[0]) / 2, (pts[0][1] + p[1]) / 2, z / 2, 3.2, 3.2, z / 2, 0.0, 0.0, "stair_zone", 0, True))
    R = [pts + [end]]
    return T, P, dict(steps=len(treads), riser_min_max=[min(t[0] for t in treads), max(t[0] for t in treads)], tread_min_max=[min(t[1] for t in treads), max(t[1] for t in treads)],
                      width=r4(w), top=r4(z)), R + [R[0][::-1]]


def roof_seams(d, rng):
    P = dict(pitch_deg=[r4(lerp(6, 16, d)), r4(lerp(10, 26, d))], seam_spacing_m=[0.55, 0.65], seam_m=[0.03, r4(lerp(0.04, 0.06, d))], batten_spacing_m=[1.2, 1.6], batten_m=[0.04, r4(lerp(0.05, 0.08, d))])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    s1, s2 = math.tan(math.radians(U("pitch_deg"))), math.tan(math.radians(U("pitch_deg"))); half = 2.7; yv = float(rng.uniform(0.2, 1.2))
    A = s1 * (half - np.abs(GX))                                                          # ridge along y at x = 0
    B = s2 * (GY - yv)                                                                    # a second plane rising toward +y: valleys where it meets A
    z = np.maximum(np.maximum(A, B), 0.0); z[(np.abs(GX) > half) | (np.abs(GY) > 3.2)] = 0.0
    z = np.minimum(z, 1.8); on = z > 0.01
    sp, sh, bp, bh = U("seam_spacing_m"), U("seam_m"), U("batten_spacing_m"), U("batten_m")
    onA = on & (A >= B); onB = on & (B > A)
    seam = (onA & (np.mod(GY + 5, sp) < 0.05)) | (onB & (np.mod(GX + 5, sp) < 0.05))    # standing seams run down each plane's slope
    batt = (onA & (np.mod(np.abs(GX) + 0.3, bp) < 0.06)) | (onB & (np.mod(GY + 0.2, bp) < 0.06))
    z = z + sh * seam + bh * batt * (~seam)
    T.h = z.astype(np.float32)
    R = [[(-3.5, -1.5), (0.0, -1.5), (3.5, -1.5)], [(-1.4, -3.5), (-1.4, 0.0), (-1.4, min(3.0, yv + 1.6))], [(-3.4, -2.6), (0.0, yv - 0.3), (3.0, min(3.0, yv + 1.5))], [(-3.5, yv + 0.1), (-0.6, yv + 0.1), (2.2, yv + 0.6)]]
    return T, P, dict(pitch_deg=[r4(math.degrees(math.atan(s1))), r4(math.degrees(math.atan(s2)))], seam_spacing=r4(sp), seam=r4(sh), batten=r4(bh), top=r4(z.max())), R + [R[0][::-1], R[1][::-1]]


def code_good(d, rng):
    P = dict(rise_m=[0.150, r4(lerp(0.165, 0.180, d))], run_m=[r4(lerp(0.305, 0.280, d)), 0.305], risers_per_flight=[int(round(lerp(3, 5, d))), int(round(lerp(4, 7, d)))],
             width_m=[1.0, 1.2], landing_m=[0.914, 1.5], rail_height_m=[0.90, 0.965])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W, Lg, rh = U("rise_m"), U("run_m"), U("width_m"), U("landing_m"), U("rail_height_m"); n = int(rng.integers(P["risers_per_flight"][0], P["risers_per_flight"][1] + 1))
    while 2 * n * run + Lg > 5.6: n -= 1
    x0 = -(2 * n * run + Lg) / 2 - 0.3
    (x1, _), z1 = T.flight((x0, 0.0), 0.0, n, rise, run, W, 0.0); T.slab((x1, 0.0), 0.0, 0.0, Lg, W, z1)
    (x2, _), z2 = T.flight((x1 + Lg, 0.0), 0.0, n, rise, run, W, z1, tail=3.9 - (x1 + Lg + n * run))
    for sg in (1, -1):
        y = sg * (W / 2 - 0.03)
        T.rail((x0, y), (x1, y), 0.0, z1, rh); T.rail((x1, y), (x1 + Lg, y), z1, z1, rh); T.rail((x1 + Lg, y), (x2, y), z1, z2, rh); T.rail((x2, y), (3.85, y), z2, z2, rh)
    R = [[(max(-3.6, x0 - 1.0), 0.0), (x1 + Lg / 2, 0.0), (min(3.4, x2 + 0.8), 0.0)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), risers_per_flight=n, landing=r4(Lg), top=r4(z2)), R + [R[0][::-1]]


def steep_bad(d, rng):
    P = dict(rise_m=[r4(lerp(0.19, 0.22, d)), r4(lerp(0.21, 0.255, d))], run_m=[r4(lerp(0.25, 0.20, d)), r4(lerp(0.27, 0.255, d))], risers=[int(round(lerp(6, 10, d))), int(round(lerp(8, 13, d)))],
             width_m=[r4(lerp(0.95, 0.75, d)), r4(lerp(1.0, 0.85, d))], odd_riser_m=[r4(lerp(0.02, 0.04, d)), r4(lerp(0.03, 0.06, d))], landing="none")
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W = U("rise_m"), U("run_m"), U("width_m"); n = int(rng.integers(P["risers"][0], P["risers"][1] + 1))
    while n * run > 4.6: n -= 1
    odd = int(rng.integers(1, n - 1)); dz = U("odd_riser_m") * rng.choice((-1, 1))
    rises = [rise + (dz if k == odd else 0.0) for k in range(n)]; x0 = -n * run / 2 - 0.8
    (xe, _), z = T.steps((x0, 0.0), 0.0, rises, [run] * n, W, 0.0, tail=3.9 - (x0 + n * run))
    T.box((x0, W / 2 + 0.05), (3.85, W / 2 + 0.05), 0.10, 0.0, z + 1.0, "wall")                   # a wall on one side, a rail on the other
    T.rail((x0, -W / 2 + 0.03), (xe, -W / 2 + 0.03), 0.0, z, 0.9); T.rail((xe, -W / 2 + 0.03), (3.85, -W / 2 + 0.03), z, z, 0.9)
    R = [[(max(-3.6, x0 - 1.0), 0.0), (x0 + n * run / 2, 0.0), (min(3.4, xe + 0.8), 0.0)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), risers=n, odd_riser=dict(index=odd, rise=r4(rises[odd])), slope_deg=r4(math.degrees(math.atan2(rise, run))), top=r4(z)), R + [R[0][::-1]]


def open_riser_deck(d, rng):
    P = dict(rise_m=[r4(lerp(0.15, 0.17, d)), r4(lerp(0.17, 0.20, d))], run_m=[r4(lerp(0.28, 0.25, d)), r4(lerp(0.30, 0.27, d))], risers=[int(round(lerp(3, 6, d))), int(round(lerp(5, 10, d)))],
             width_m=[r4(lerp(1.5, 0.95, d)), r4(lerp(1.8, 1.2, d))], board_m=0.04, board_depth_m=[0.24, 0.28], pad_m=[0.05, 0.10])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W, bd, pad = U("rise_m"), U("run_m"), U("width_m"), U("board_depth_m"), U("pad_m"); n = int(rng.integers(P["risers"][0], P["risers"][1] + 1))
    x0 = -n * run / 2 - 0.9; top = pad + n * rise
    T.slab((x0 - 1.0, 0.0), 0.0, 0.0, 1.0 + 0.4, W + 0.6, pad)                                       # concrete pad at the foot
    for k in range(1, n):                                                                            # tread boards, nothing under them
        T.board((x0, 0.0), 0.0, (k - 1) * run + run - bd, (k - 1) * run + run + 0.02, W, pad + k * rise, P["board_m"])
    xe = x0 + n * run - 0.02
    T.slab((xe, 0.0), 0.0, 0.0, 3.9 - xe, 3.2, top)                                                  # the deck
    for sg in (1, -1):
        y = sg * (W / 2 + 0.03)
        T.box((x0 + run * 0.3, y), (xe, y), 0.05, pad - 0.02, pad + 0.23, "wall", role=1, z1b=top + 0.02)   # stringers
        T.rail((x0 + run, y), (xe, y), pad + rise, top, 0.93)
        T.rail((xe, sg * 1.57), (3.85, sg * 1.57), top, top, 0.93)
        T.rail((xe + 0.03, sg * (W / 2 + 0.1)), (xe + 0.03, sg * 1.57), top, top, 0.93)
    T.boxes.append((x0 + n * run / 2, 0.0, top / 2, n * run / 2, W / 2, top / 2, 0.0, 0.0, "stair_zone", 0, True))
    R = [[(max(-3.6, x0 - 1.6), 0.0), (x0 + n * run / 2, 0.0), (min(3.4, xe + 1.2), 0.0)], [(max(-3.6, x0 - 1.4), -0.9), (x0 - 0.3, 0.0), (xe + 0.6, 0.0), (min(3.3, xe + 1.4), 1.0)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), risers=n, open_slot_m=r4(rise - P["board_m"]), top=r4(top)), R + [R[0][::-1]]


def patio_wide(d, rng):
    P = dict(rise_m=[r4(lerp(0.12, 0.16, d)), r4(lerp(0.15, 0.19, d))], run_m=[r4(lerp(0.50, 0.32, d)), r4(lerp(0.60, 0.40, d))], steps=[2, int(round(lerp(3, 5, d)))], patio_m=[2.4, 3.0], threshold_m=[0.02, r4(lerp(0.04, 0.10, d))])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, S = U("rise_m"), U("run_m"), U("patio_m"); n = int(rng.integers(P["steps"][0], P["steps"][1] + 1)); th = U("threshold_m")
    cx, cy = 3.9 - S / 2 - 0.2, 3.9 - S / 2 - 0.2                                                    # the patio sits in a corner of the tile; steps wrap its two open sides
    for k in range(1, n + 1):
        e = (n - k) * run; x_lo, y_lo = cx - S / 2 - e, cy - S / 2 - e
        m = (GX >= x_lo) & (GY >= y_lo) & (GX <= 3.95) & (GY <= 3.95); T.h[m] = np.maximum(T.h[m], k * rise)
    top = n * rise
    T.box((cx - S / 2 + 0.6, 3.92), (3.92, 3.92), 0.10, 0.0, top + 2.2, "wall"); T.box((3.92, cy - S / 2 + 0.6), (3.92, 3.92), 0.10, 0.0, top + 2.2, "wall")   # house walls
    m = (GX >= cx - 0.5) & (GX <= cx + 0.5) & (GY >= 3.72) & (GY <= 3.86); T.h[m] = np.maximum(T.h[m], top + th)      # door threshold
    L0 = cx - S / 2 - (n - 1) * run
    T.boxes.append(((L0 + 3.9) / 2, (cy - S / 2 - (n - 1) * run + 3.9) / 2, top / 2, (3.9 - L0) / 2, (3.9 - L0) / 2, top / 2, 0.0, 0.0, "stair_zone", 0, True))
    R = [[(L0 - 1.6, cy), (cx, cy), (cx, 3.3)], [(cx, cy - S / 2 - (n - 1) * run - 1.6), (cx, cy), (3.2, cy)], [(L0 - 1.3, cy - S / 2 - (n - 1) * run - 1.3), (cx - 0.3, cy - 0.3), (cx, 3.3)],
         [(L0 - 1.2, cy + 0.6), (cx - S / 2 - (n - 1) * run / 2, cy - S / 2 - (n - 1) * run / 2), (cx + 0.6, cy - S / 2 - (n - 1) * run - 1.2)]]
    return T, P, dict(rise=r4(rise), run=r4(run), steps=n, patio=r4(S), threshold=r4(th), top=r4(top)), R + [R[0][::-1], R[1][::-1]]


def spiral(d, rng):
    P = dict(rise_m=[r4(lerp(0.16, 0.19, d)), r4(lerp(0.18, 0.20, d))], tread_angle_deg=30.0, treads=[int(round(lerp(5, 9, d))), int(round(lerp(7, 11, d)))],
             outer_radius_m=[r4(lerp(1.5, 0.95, d)), r4(lerp(1.7, 1.15, d))], post_m=0.20, walk_line="0.65 x outer radius")
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, Ro = U("rise_m"), U("outer_radius_m"); n = int(rng.integers(P["treads"][0], P["treads"][1] + 1)); sg = int(rng.choice((-1, 1))); dth = math.radians(30.0)
    c = (0.3, 0.0); a0 = math.pi + (0.3 if sg > 0 else -0.3)                                         # the first riser's bearing from the post
    r = np.hypot(GX - c[0], GY - c[1]); ang = np.mod(sg * (np.arctan2(GY - c[1], GX - c[0]) - a0), 2 * math.pi)
    ring = (r >= P["post_m"] / 2) & (r <= Ro)
    for k in range(1, n + 1):
        m = ring & (ang >= (k - 1) * dth) & (ang < n * dth); T.h[m] = np.maximum(T.h[m], k * rise)
    top = n * rise; ae = a0 + sg * n * dth                                                           # the landing leaves along the tangent at the last tread
    pe = (c[0] + 0.6 * Ro * math.cos(ae), c[1] + 0.6 * Ro * math.sin(ae)); te = ae + sg * math.pi / 2
    T.slab(pe, te, -0.1, 1.5, Ro * 0.9, top)
    T.box((c[0] - 0.1, c[1]), (c[0] + 0.1, c[1]), 0.2, 0.0, top + 1.0, "post")
    prev = None
    for k in range(0, n + 1):                                                                        # outer rail, a post every tread
        a = a0 + sg * k * dth; q = (c[0] + (Ro - 0.04) * math.cos(a), c[1] + (Ro - 0.04) * math.sin(a)); zq = k * rise if k else rise * 0
        if k >= 1 and prev is not None:
            T.box(prev[0], q, 0.04, prev[1] + 0.88, prev[1] + 0.93, "rail", z1b=min(k, n) * rise + 0.93)
        T.post(q, max(0.0, (k) * rise) if k < n else top, 0.9, 0.04); prev = (q, k * rise)
    rw = 0.65 * Ro; ts = a0 - sg * math.pi / 2
    start = off((c[0] + rw * math.cos(a0), c[1] + rw * math.sin(a0)), ts, 1.4, 0.0)
    pts = [start] + [(c[0] + rw * math.cos(a0 + sg * (k + 0.5) * dth), c[1] + rw * math.sin(a0 + sg * (k + 0.5) * dth)) for k in range(0, n)] + [off(pe, te, 0.9, 0.0)]
    pts = [(float(np.clip(x, -3.6, 3.6)), float(np.clip(y, -3.6, 3.6))) for x, y in pts]
    T.boxes.append((c[0], c[1], top / 2, Ro, Ro, top / 2, 0.0, 0.0, "stair_zone", 0, True))
    return T, P, dict(rise=r4(rise), outer_radius=r4(Ro), treads=n, turn_deg=30 * n, direction="left" if sg > 0 else "right", walk_line_tread_m=r4(0.65 * Ro * dth), top=r4(top)), [pts, pts[::-1]]


def winder(d, rng):
    P = dict(rise_m=[r4(lerp(0.16, 0.18, d)), r4(lerp(0.18, 0.20, d))], run_m=[r4(lerp(0.28, 0.24, d)), r4(lerp(0.30, 0.26, d))], width_m=[r4(lerp(1.0, 0.65, d)), r4(lerp(1.2, 0.8, d))],
             risers_before=[2, int(round(lerp(3, 5, d)))], risers_after=[int(round(lerp(2, 4, d))), int(round(lerp(3, 7, d)))], winder_treads=3)
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W = U("rise_m"), U("run_m"), U("width_m"); n1 = int(rng.integers(P["risers_before"][0], P["risers_before"][1] + 1)); n2 = int(rng.integers(P["risers_after"][0], P["risers_after"][1] + 1))
    sg = int(rng.choice((-1, 1))); x0 = -1.2 - n1 * run
    (xe, _), z1 = T.flight((x0, 0.0), 0.0, n1, rise, run, W, 0.0)
    px, py = xe, sg * W / 2                                                                          # the inner corner the wedge treads turn about
    dx, dy = GX - px, -sg * (GY - py); sq = (dx >= 0) & (dx <= W) & (dy >= 0) & (dy <= W)
    phi = np.arctan2(dx, np.maximum(dy, 1e-9))                                                       # 0 on the way in, 90 deg on the way out
    for k in (1, 2, 3):
        m = sq & (phi >= (k - 1) * math.pi / 6); T.h[m] = np.maximum(T.h[m], z1 + k * rise)
    z2 = z1 + 3 * rise
    (qx, qy), z3 = T.flight((xe + W / 2, py), sg * math.pi / 2, n2, rise, run, W, z2)
    T.slab((qx, qy), sg * math.pi / 2, 0.0, 1.2, W, z3)
    T.box((xe + W + 0.05, -sg * W / 2 - sg * 0.1), (xe + W + 0.05, qy + sg * 1.2), 0.10, 0.0, z3 + 1.0, "wall")   # outer walls of the corner
    T.box((x0, -sg * (W / 2 + 0.05)), (xe + W + 0.1, -sg * (W / 2 + 0.05)), 0.10, 0.0, z2 + 1.0, "wall")
    T.box((px - 0.1, py), (px + 0.1, py), 0.2, 0.0, z3 + 1.0, "post")                                 # the newel post
    T.rail((xe - 0.03, py + sg * 0.15), (xe - 0.03, qy + sg * 1.2), z2, z3, 0.93)
    T.boxes.append((xe + W / 2, sg * W / 2, z3 / 2, W, W, z3 / 2, 0.0, 0.0, "stair_zone", 0, True))
    R = [[(max(-3.6, x0 - 1.2), 0.0), (xe - 0.1, 0.0), (xe + W * 0.55, -sg * W * 0.05), (xe + W / 2, py + sg * 0.3), (qx, qy + sg * 0.7)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), risers_before=n1, risers_after=n2, turn="left" if sg > 0 else "right", top=r4(z3)), R + [R[0][::-1]]


def home_nosed(d, rng):
    P = dict(rise_m=[r4(lerp(0.165, 0.185, d)), r4(lerp(0.18, 0.20, d))], run_m=[r4(lerp(0.28, 0.255, d)), r4(lerp(0.29, 0.27, d))], width_m=[r4(lerp(1.05, 0.90, d)), r4(lerp(1.15, 1.0, d))],
             tread_slab_m=[0.045, 0.055], nosing_m=[r4(lerp(0.020, 0.035, d)), r4(lerp(0.030, 0.045, d))], side_overhang_m=[r4(lerp(0.020, 0.035, d)), r4(lerp(0.030, 0.045, d))],
             risers_before=[int(round(lerp(2, 4, d))), int(round(lerp(3, 6, d)))], risers_after=[int(round(lerp(2, 4, d))), int(round(lerp(4, 7, d)))], rail_bars_m=[0.35, 0.62, 0.90])
    T = Tile(); U = lambda k: float(rng.uniform(*P[k]))
    rise, run, W, tt, nose, side = U("rise_m"), U("run_m"), U("width_m"), U("tread_slab_m"), U("nosing_m"), U("side_overhang_m")
    n1 = int(rng.integers(P["risers_before"][0], P["risers_before"][1] + 1)); n2 = int(rng.integers(P["risers_after"][0], P["risers_after"][1] + 1)); sg = int(rng.choice((-1, 1)))

    def run_flight(p, yaw, n, z0, open_sign, last_len):
        """n steps from p along yaw: a body one slab lower, and on it a slab that overhangs the front and the open side."""
        for k in range(1, n + 1):
            u0, u1 = (k - 1) * run, (k * run if k < n else (n - 1) * run + last_len)
            T.slab(p, yaw, u0, u1, W, z0 + k * rise - tt)
            a, b = off(p, yaw, u0 - nose, open_sign * side / 2), off(p, yaw, u1, open_sign * side / 2)
            T.box(a, b, W + side, z0 + k * rise - tt, z0 + k * rise, "stair_step", role=1)
        L = (n - 1) * run + last_len; c = off(p, yaw, L / 2, 0.0)
        T.boxes.append((c[0], c[1], z0 + n * rise / 2, L / 2, W / 2, n * rise / 2, yaw, 0.0, "stair_zone", 0, True))
        return z0 + n * rise

    x0 = -1.3 - n1 * run
    z1 = run_flight((x0, 0.0), 0.0, n1, 0.0, sg, W)                      # flight A; its last tread is the square landing
    xe = x0 + (n1 - 1) * run                                              # where the landing starts
    pB = (xe + W / 2, sg * W / 2)                                         # flight B leaves the landing sideways
    z2 = run_flight(pB, sg * math.pi / 2, n2, z1, -sg, 1.3)               # its last tread runs on as the top floor
    top_end = off(pB, sg * math.pi / 2, (n2 - 1) * run + 1.3, 0.0)
    # walls on the outer sides, floor to above the rail
    T.box((x0 - 0.3, -sg * (W / 2 + 0.05)), (xe + W + 0.1, -sg * (W / 2 + 0.05)), 0.10, 0.0, z1 + 1.1, "wall")
    T.box((xe + W + 0.05, -sg * (W / 2 + 0.1)), (xe + W + 0.05, top_end[1]), 0.10, 0.0, z2 + 1.1, "wall")
    # the open side: newel posts and three slanted bars parallel to the pitch
    yo = sg * (W / 2 + side - 0.03)
    a, b = (x0 + 0.02, yo), (xe, yo)
    T.box((a[0] - 0.045, a[1]), (a[0] + 0.045, a[1]), 0.09, 0.0, rise + 1.0, "post"); T.box((b[0] - 0.045, b[1]), (b[0] + 0.045, b[1]), 0.09, 0.0, z2 + 1.0, "post")
    for hgt in P["rail_bars_m"]:
        T.box(a, b, 0.03, rise + hgt - 0.03, rise + hgt, "rail", z1b=z1 + hgt)
    xo = xe - side + 0.03; a2, b2 = (xo, sg * (W / 2 + 0.1)), (xo, top_end[1])
    T.box((b2[0] - 0.045, b2[1]), (b2[0] + 0.045, b2[1]), 0.09, z2 - 0.05, z2 + 1.0, "post")
    for hgt in P["rail_bars_m"]:
        T.box(a2, (xo, pB[1] + sg * (n2 - 1) * run), 0.03, z1 + rise + hgt - 0.03, z1 + rise + hgt, "rail", z1b=z2 + hgt)
        T.box((xo, pB[1] + sg * (n2 - 1) * run), b2, 0.03, z2 + hgt - 0.03, z2 + hgt, "rail")
    R = [[(max(-3.6, x0 - 1.2), 0.0), (xe + W * 0.5, 0.0), (pB[0], pB[1] + sg * 0.25), (top_end[0], top_end[1] - sg * 0.5)]]
    return T, P, dict(rise=r4(rise), run=r4(run), width=r4(W), tread_slab=r4(tt), nosing=r4(nose), side_overhang=r4(side), risers_before=n1, risers_after=n2,
                      turn="left" if sg > 0 else "right", slot_under_nosing_m=[r4(rise - tt), r4(nose)], top=r4(z2)), R + [R[0][::-1]]


MAKERS = dict(home_nosed=home_nosed, code_good=code_good, steep_bad=steep_bad, open_riser_deck=open_riser_deck, patio_wide=patio_wide, spiral=spiral, winder=winder, stairwell=stairwell, grand_flare=grand_flare, curved_base=curved_base, rough_concrete=rough_concrete, bleachers=bleachers, trail_timber=trail_timber, roof_seams=roof_seams)


def tile(level, v):
    kind = KINDS[v]; d = level / 9
    T, P, real, routes = MAKERS[kind](d, np.random.default_rng(500000 + 100 * level + v))
    h, ht = T.finish()
    n = {}
    for b in T.boxes: n[b[8]] = n.get(b[8], 0) + 1
    return dict(variant_kind=kind, params=P, scan_top=True, realised=dict(primitive_counts=n, stairs=dict(kind=kind, **real))), h, ht, T.boxes, [], routes


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    M = MF.write(out, "real_stairs", tile, LABELS, nvar=len(KINDS), seed0=500000)
    for m in M:
        if m["level"] in (0, 9):
            print("  L%d %-15s %s" % (m["level"], m["variant_kind"], {k: v for k, v in m["realised"]["stairs"].items() if k != "kind"}))
