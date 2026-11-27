"""Curved routes for every tile of extended_v5 (user, 2026-11-26, sketches on the route browser: "add these kind of curved routes";
earlier: "when we used xbox controller for navigation, the robot wont get straight commands always. there will be random curved
paths, straight lines, big turns - constant turns").

Until now a route was straight legs joined at corners (3 % of the routes curved, all on the winding stepping stones). This adds,
per tile, up to N_PER smooth paths as a gamepad would drive them, as dense waypoints (one every 0.35 m):
  curve_arc     one constant turn (radius 1.2-3.5 m, 60-150 deg) through a feature
  curve_S       two arcs of opposite turn
  curve_loop    a full circle (radius 0.6-1.4 m) around / over a feature, in and out on the same line
  curve_U       out, a 180 deg turn of radius 0.5-1.0 m, back beside the way out
  curve_weave   a slalom (0.3-0.7 m to each side, 1.5-3 m long waves) along a line through the features
  curve_spiral  1.25-1.75 turns with the radius shrinking or growing between 0.6 and 1.7 m
Each is anchored on a point of an existing route where the ground has relief (so it runs over the stairs, wedges, 4x4s, blocks
or beside the furniture, not on open floor) and kept only if, sampled every 5 cm on the tile's top surface:
  inside the tile (3.7 m from the centre), at least 0.28 m (0.20 m in the tight second pass, with curves at 0.45 x size) from anything tall (walls, furniture, posts: top more than 0.45 m above
  the floor raster, or the obstacle mask); no step of more than 0.26 m between samples (the map's own step rule: no drop into a
  pit, no wall); start and end on ground that varies at most 8 cm within 10 cm; at least a quarter of it on relief (ground varying
  4 cm or more within 0.3 m) or within 0.8 m of something tall; 3 to 14 m long.
Routes get `kind` = the family and `curve: {radius_m / amplitude_m ...}`. Idempotent (earlier curve_* routes are replaced).
Order when rebuilding the set: the generators, add_turns_in_place.py, then this.

    python add_curved_routes.py ../../extended_v5 [N_PER=5] [type,type]
"""
import json
import math
import pathlib
import sys

import numpy as np
from scipy import ndimage

RES, C0, N = 0.02, -3.99, 400
FAM = ("curve_arc", "curve_S", "curve_loop", "curve_U", "curve_weave", "curve_spiral")
DS = 0.05


def arc_pts(p, hd, R, sweep, sgn):
    """Points of an arc starting at p with heading hd, turning sgn (+1 left) by `sweep` rad with radius R; returns pts, end heading."""
    n = max(2, int(R * sweep / DS))
    cx, cy = p[0] - sgn * R * math.sin(hd), p[1] + sgn * R * math.cos(hd)
    a0 = math.atan2(p[1] - cy, p[0] - cx)
    a = a0 + sgn * np.linspace(0, sweep, n + 1)[1:]
    return np.stack((cx + R * np.cos(a), cy + R * np.sin(a)), 1), hd + sgn * sweep


def line_pts(p, hd, L):
    n = max(1, int(L / DS)); s = np.linspace(0, L, n + 1)[1:]
    return np.stack((p[0] + s * math.cos(hd), p[1] + s * math.sin(hd)), 1)


def chain(p0, hd, parts):
    P = [np.array([p0], float)]; p = np.array(p0, float)
    for kind, *a in parts:
        if kind == "L":
            q = line_pts(p, hd, a[0])
        else:
            q, hd = arc_pts(p, hd, a[0], a[1], a[2])
        P.append(q); p = q[-1]
    return np.concatenate(P)


def make(fam, anchor, rng, k_=1.0):
    """k_ < 1: the tight pass (corridors, rooms): radii and amplitudes scaled down."""
    th = rng.uniform(0, 2 * math.pi); sg = rng.choice((-1, 1)); info = {}
    if fam == "curve_arc":
        R, sw = k_ * rng.uniform(1.2, 3.5), math.radians(rng.uniform(60, 150)); info = dict(radius_m=round(R, 2), sweep_deg=round(math.degrees(sw)))
        P = chain((0, 0), 0.0, [("L", 0.6), ("A", R, sw, sg), ("L", 0.6)])
    elif fam == "curve_S":
        R1, R2 = k_ * rng.uniform(0.9, 2.5), k_ * rng.uniform(0.9, 2.5); s1, s2 = math.radians(rng.uniform(50, 120)), math.radians(rng.uniform(50, 120))
        info = dict(radius_m=[round(R1, 2), round(R2, 2)]); P = chain((0, 0), 0.0, [("L", 0.5), ("A", R1, s1, sg), ("A", R2, s2, -sg), ("L", 0.5)])
    elif fam == "curve_loop":
        R = max(0.45, k_ * rng.uniform(0.6, 1.4)); info = dict(radius_m=round(R, 2)); P = chain((0, 0), 0.0, [("L", 1.0), ("A", R, 2 * math.pi, sg), ("L", 1.0)])
    elif fam == "curve_U":
        R, L = max(0.35, k_ * rng.uniform(0.5, 1.0)), rng.uniform(1.5, 3.0); info = dict(radius_m=round(R, 2)); P = chain((0, 0), 0.0, [("L", L), ("A", R, math.pi, sg), ("L", L)])
    elif fam == "curve_weave":
        A, lam, L = k_ * rng.uniform(0.3, 0.7), rng.uniform(1.5, 3.0), rng.uniform(4.0, 6.5); info = dict(amplitude_m=round(A, 2), wavelength_m=round(lam, 2))
        s = np.arange(0, L, DS / 2); P = np.stack((s, sg * A * np.sin(2 * math.pi * s / lam)), 1)
    else:
        turns = rng.uniform(1.25, 1.75); r0, r1 = (k_ * rng.uniform(1.3, 1.7), max(0.45, k_ * rng.uniform(0.6, 0.8)))[::rng.choice((-1, 1))]
        info = dict(radius_m=[round(r0, 2), round(r1, 2)], turns=round(turns, 2))
        a = np.linspace(0, turns * 2 * math.pi, int(turns * 2 * math.pi * 1.2 / DS)); r = r0 + (r1 - r0) * a / a[-1]
        P = np.stack((r * np.cos(sg * a), r * np.sin(sg * a)), 1)
    # resample evenly, rotate, and put a random point of the curve's middle half on the anchor
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    u = np.arange(0, seg[-1], DS); P = np.stack((np.interp(u, seg, P[:, 0]), np.interp(u, seg, P[:, 1])), 1)
    c, s_ = math.cos(th), math.sin(th); P = P @ np.array([[c, s_], [-s_, c]])
    k = int(rng.uniform(0.25, 0.75) * len(P)) if fam not in ("curve_loop", "curve_spiral") else None
    off = np.array(anchor) - (P[k] if k is not None else P.mean(0))
    return P + off, info


ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None       # optional: only these types


def main(out, n_per):
    out = pathlib.Path(out)
    tot = {}
    for f in sorted(out.glob("*.json")):
        J = json.load(open(f))
        if not isinstance(J, dict) or "tiles" not in J or not (out / (f.stem + ".npz")).exists():
            continue
        if ONLY and f.stem not in ONLY:
            continue
        if f.stem == "stepping_stones":                     # stones over a pit: a curve that passes the checks lies on a deck or on the
            continue                                         # pit floor (197 such routes were made on 2026-11-27 and removed)
        Z = np.load(out / (f.stem + ".npz")); added = 0; byf = {k: 0 for k in FAM}
        for t in J["tiles"]:
            i = t["index"]; ht, hf = Z["height_top"][i].astype(float), Z["height"][i].astype(float)
            tall = ((ht - hf) > 0.45) | Z["obstacle_mask"][i]
            near = ndimage.distance_transform_edt(~tall) * RES if tall.any() else np.full(ht.shape, 9.0)
            relief = ndimage.maximum_filter(ht, 31) - ndimage.minimum_filter(ht, 31)
            foot = ndimage.maximum_filter(ht, 11) - ndimage.minimum_filter(ht, 11)
            rng = np.random.default_rng(int(t["seed"]) * 11 + 5)
            base = [r for r in t["routes"] if not str(r.get("kind", "")).startswith("curve_")]
            anchors = []
            for r in base:
                pts = [r["start"][:2]] + [w[:2] for w in r["waypoints"]]
                for a, b in zip(pts[:-1], pts[1:]):
                    for j in range(max(1, int(math.dist(a, b) / 0.2))):
                        u = j / max(1, int(math.dist(a, b) / 0.2)); anchors.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])))
            if not anchors:
                continue
            A = np.array(anchors); ai = np.clip(np.round((A - C0) / RES).astype(int), 0, N - 1)
            good = A[(relief[ai[:, 0], ai[:, 1]] >= 0.04) | (near[ai[:, 0], ai[:, 1]] < 0.8)]
            A = good if len(good) else A
            new, tries, order = [], 0, list(FAM)
            while len(new) < n_per and tries < 1400:
                tight = tries >= 600                               # second pass for corridors and rooms: smaller curves, 0.20 m clearance
                fam = order[(tries + len(new)) % len(order)]; tries += 1
                P, info = make(fam, A[int(rng.integers(len(A)))] + rng.uniform(-0.3, 0.3, 2) * (0.3 if tight else 1.0), rng, 0.45 if tight else 1.0)
                if np.abs(P).max() > 3.7:
                    continue
                ij = np.clip(np.round((P - C0) / RES).astype(int), 0, N - 1); ii, kk = ij[:, 0], ij[:, 1]
                if (near[ii, kk] < (0.20 if tight else 0.28)).any():
                    continue
                z = np.where((ht[ii, kk] - hf[ii, kk]) > 0.45, hf[ii, kk], ht[ii, kk])
                if np.abs(np.diff(z)).max() > 0.26 or foot[ii[0], kk[0]] > 0.08 or foot[ii[-1], kk[-1]] > 0.08:
                    continue
                if ((relief[ii, kk] >= 0.04) | (near[ii, kk] < 0.8)).mean() < 0.25:
                    continue
                L = len(P) * DS
                if not 3.0 <= L <= 14.0:
                    continue
                W = P[::7]                                           # a waypoint every 0.35 m
                if np.linalg.norm(W[-1] - P[-1]) > 0.1:
                    W = np.vstack((W, P[-1]))
                if any(np.linalg.norm(W[0] - np.array(q["start"][:2])) < 0.3 and q["kind"] == fam for q in new):
                    continue
                yaw = math.atan2(W[1][1] - W[0][1], W[1][0] - W[0][0])
                zz = [float(z[min(len(z) - 1, 7 * k)]) for k in range(len(W))]
                new.append(dict(source_index=len(base) + len(new), start=[round(float(W[0][0]), 3), round(float(W[0][1]), 3), yaw],
                                waypoints=[[round(float(q[0]), 3), round(float(q[1]), 3)] for q in W[1:]], target=[round(float(W[-1][0]), 3), round(float(W[-1][1]), 3)],
                                length_m=round(L, 3), z=zz, clearance_m=[round(float(near[ii[min(len(ii) - 1, 7 * k)], kk[min(len(kk) - 1, 7 * k)]]), 2) for k in range(len(W))],
                                min_clearance_along_route_m=round(float(near[ii, kk].min()), 2), kind=fam, curve=info))
                byf[fam] += 1
            t["routes"] = base + new; added += len(new)
        json.dump(J, open(f, "w"), indent=1)
        tot[f.stem] = added
        print("%-16s +%4d curved routes (%s)" % (f.stem, added, ", ".join("%s %d" % (k[6:], v) for k, v in byf.items())), flush=True)
    print("total", sum(tot.values()))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
