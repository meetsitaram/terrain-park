"""Gauntlet routes: move every waypoint that lies over a gap between pillars onto the nearest pillar top (user, 2026-11-28, on a
render of the robot straddling a gap: "waypoint in the middle of stepping stones -- robot will never get accurately there").
The straight routes put a waypoint at a fixed distance into the pillar section, which fell into a gap on 29 of 30 tiles; the
eval counts a waypoint only when the pelvis is at standing height above the ground AT the waypoint, so those could not be passed.

    python fix_gauntlet_waypoints.py ../../extended_v5 [--dry]

A waypoint is "in a hole" when the raster under it is more than 0.3 m below something within 0.2 m. It is snapped to the centre
of the nearest pillar / deck / step box (within 0.45 m); the route's z entry is updated. Turn-in-place spots (`at`) are checked
the same way and only reported (see the printout). The terrain itself is not touched. make_gauntlet.py now picks a pillar centre."""
import json, pathlib, sys
import numpy as np

D = pathlib.Path(sys.argv[1]); dry = "--dry" in sys.argv
J = json.load(open(D / "gauntlet.json")); z = np.load(D / "gauntlet.npz")
labs = [str(s) for s in z["labels"]]; res = float(np.atleast_1d(z["resolution"])[0])
moved = routes = turn_hole = turn_pillar = 0
for t in J["tiles"]:
    i = t["index"]; G = z["height"][i]; c0 = np.array(t["cell0_center"]); k = int(0.2 / res)
    B = [(z["box_center"][b], z["box_half"][b]) for b in range(int(z["box_start"][i]), int(z["box_start"][i + 1]))
         if labs[int(z["box_label"][b])] in ("pillar", "deck", "step")]
    P = [(c, h) for b in range(int(z["box_start"][i]), int(z["box_start"][i + 1])) if labs[int(z["box_label"][b])] == "pillar"
         for c, h in [(z["box_center"][b], z["box_half"][b])]]

    def hole(x, y):
        ix, iy = int(round((x - c0[0]) / res)), int(round((y - c0[1]) / res))
        W = G[max(ix - k, 0):ix + k + 1, max(iy - k, 0):iy + k + 1]
        return float(W.max()) - float(G[ix, iy]) > 0.3

    Z = [(z["box_center"][b], z["box_half"][b]) for b in range(int(z["box_start"][i]), int(z["box_start"][i + 1])) if labs[int(z["box_label"][b])] == "stair_zone"]

    def in_lane(x, y):                                    # only a hole inside the lane is a pillar gap; the floor beside the lane is not
        return any(abs(x - c[0]) <= h[0] and abs(y - c[1]) <= h[1] for c, h in Z)

    def on_pillar(x, y):
        return any(abs(x - c[0]) <= h[0] + 0.05 and abs(y - c[1]) <= h[1] + 0.05 for c, h in P)

    for r in t["routes"]:
        ch = False
        for n, w in enumerate(r["waypoints"]):
            if in_lane(w[0], w[1]) and hole(w[0], w[1]):
                c, h = min(B, key=lambda b: (b[0][0] - w[0]) ** 2 + (b[0][1] - w[1]) ** 2)
                if np.hypot(c[0] - w[0], c[1] - w[1]) <= 0.45:
                    w[0], w[1] = round(float(c[0]), 4), round(float(c[1]), 4); ch = True; moved += 1
                    if "z" in r and len(r["z"]) == len(r["waypoints"]) + 1:
                        r["z"][n + 1] = float(c[2] + h[2])
        if ch:
            routes += 1; r["target"] = list(r["waypoints"][-1][:2]) if len(r.get("target", [])) == 2 else r.get("target")
        for u in r.get("turns_in_place", []):
            turn_hole += in_lane(*u["at"]) and hole(*u["at"]); turn_pillar += on_pillar(*u["at"])
print("waypoints moved onto a pillar / deck top: %d in %d routes; turn-in-place spots over a hole: %d, on a pillar: %d" % (moved, routes, turn_hole, turn_pillar))
if not dry:
    json.dump(J, open(D / "gauntlet.json", "w"), indent=1)
    print("wrote", D / "gauntlet.json")
