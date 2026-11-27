"""Turn-in-place routes for the extended_v5 additions (user, 2026-11-26: "Add in place turns" and "In tough spots too like on
stairs in wedges etc").

For every route of stepping_stones, nosed_stairs, wedge_field and beam_pile, one more route: the same path with 1-2 turns in
place at TOUGH spots on it. Spots are found on the tile's top surface (`height_top`) along the route, every 5 cm: the ground
within 0.25 m varies by 4 cm or more (a tread between two risers, a wedge face or ridge, beside or between 4x4s, a stone's
middle) while the spot itself is standable (within 6 cm the ground varies by at most 8 cm: a tread, a slope up to about 30 deg,
the floor beside a 4x4; on stepping stones at least 0.28 m above the pit floor, i.e. on a stone) and not in a hole (not more than 5 cm below the median around it, so never a gap's bottom).
The toughest spots (largest variation), at least 1 m apart and 0.5 m from the route's ends, are drawn; if a route has none,
its middle waypoint is used. At a spot the robot stops, turns on the spot to `face_deg` (travel direction +- 60 -> 180 deg
by level, either way) and stands 1 s, then goes on.
Stored on the route as `turns_in_place: [{"at": [x, y], "after_waypoint": k, "face_deg": a, "spot_range_m": r}]` (the spot
lies on the leg from waypoint k to k + 1, k = -1 for the leg from the start), `kind: "turn_in_place"`; originals unchanged.
Consumers: x2-perception eval/ladder.py (a 1 s stand facing face_deg within 20 deg) and ACP tools/import_extended_v5.py.

    python add_turns_in_place.py ../../extended_v5        # rewrites the four <type>.json files in place (idempotent)
"""
import json
import math
import pathlib
import sys

import numpy as np

TYPES = ("stepping_stones", "nosed_stairs", "wedge_field", "beam_pile", "real_stairs", "loose_debris", "gauntlet", "slopes")
RES, C0, N = 0.02, -3.99, 400


def tough_spots(ht, pts, rng, n, min_h=-1.0):
    """Up to n tough spots on the polyline pts: [(x, y, leg, range)]."""
    cand = []
    L = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
    tot = sum(L); s0 = 0.0
    R = int(round(0.25 / RES))
    for leg, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        m = max(1, int(L[leg] / 0.05))
        for j in range(m):
            u = j / m; s = s0 + u * L[leg]
            if s < 0.5 or s > tot - 0.5:
                continue
            x, y = a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
            i, k = int(round((x - C0) / RES)), int(round((y - C0) / RES))
            if not (R <= i < N - R and R <= k < N - R):
                continue
            patch = ht[i - R:i + R + 1, k - R:k + R + 1]
            rngv = float(patch.max() - patch.min())
            foot = ht[i - 3:i + 4, k - 3:k + 4]                 # 6 cm around the spot: flat or sloped enough to stand (tread, slope <= ~30 deg)
            ok = float(foot.max() - foot.min()) <= 0.08 and ht[i, k] >= min_h
            if rngv >= 0.04 and ok and ht[i, k] >= float(np.median(patch)) - 0.05:
                cand.append((x, y, leg - 1, rngv, s, float(ht[i, k])))   # leg - 1: waypoint index the leg starts from (-1 = the start)
        s0 += L[leg]
    cand.sort(key=lambda c: -(c[3] + c[5]) + rng.uniform(0, 0.03))   # toughest and highest first (on the wedge, the tread, the stone)
    out = []
    for c in cand:
        if all(abs(c[4] - o[4]) >= 1.0 for o in out):
            out.append(c)
        if len(out) == n:
            break
    return sorted(out, key=lambda c: c[4])


def main(out):
    out = pathlib.Path(out)
    for typ in TYPES:
        f = out / (typ + ".json")
        J = json.load(open(f))
        Z = np.load(out / (typ + ".npz"))
        added, fallback = 0, 0
        for t in J["tiles"]:
            rng = np.random.default_rng(int(t["seed"]) * 7 + 1)
            ht = Z["height_top"][t["index"]]
            base = [r for r in t["routes"] if r.get("kind") != "turn_in_place"]
            new = []
            for r in base:
                if str(r.get("kind", "")).startswith("curve_"):    # curved routes (add_curved_routes.py) get no turn copy
                    continue
                pts = [tuple(r["start"][:2])] + [tuple(w) for w in r["waypoints"]]
                n = 1 if rng.random() < 0.5 else 2
                spots = tough_spots(ht, pts, rng, n, min_h=(0.28 if typ == "stepping_stones" else -1.0))   # stones: never the pit floor
                if not spots:                                   # no tough spot: the middle waypoint
                    k = max(0, len(r["waypoints"]) // 2 - 1)
                    if k >= len(r["waypoints"]) - 1:
                        continue
                    w = r["waypoints"][k]; spots = [(w[0], w[1], k, 0.0, 0.0, 0.0)]; fallback += 1
                turns = []
                for (x, y, k, rv, *_) in spots:
                    a, b = pts[k + 1], pts[min(k + 2, len(pts) - 1)]   # the spot lies on the leg pts[k + 1] -> pts[k + 2]
                    travel = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                    mag = min(180.0, 60.0 + t["level"] * 13.3 * rng.uniform(0.8, 1.2))
                    turns.append(dict(at=[round(x, 3), round(y, 3)], after_waypoint=int(k),
                                      face_deg=round(((travel + rng.choice((-1, 1)) * mag + 180) % 360) - 180, 1), spot_range_m=round(rv, 3)))
                new.append(dict(r, kind="turn_in_place", turns_in_place=turns, source_index=len(base) + len(new)))
            t["routes"] = base + new
            added += len(new)
        json.dump(J, open(f, "w"), indent=1)
        print("%s: +%d turn-in-place routes (now %d); %d with no tough spot (middle waypoint used)" % (
            typ, added, sum(len(t["routes"]) for t in J["tiles"]), fallback))


if __name__ == "__main__":
    main(sys.argv[1])
