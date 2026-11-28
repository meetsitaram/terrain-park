"""Open-sided nosed stairs: no route along or across a flight's open side edge (user, 2026-11-28: "at least make sure the routes
for the open end stairs are not requested at the edges"). The diagonal route started 0.6 m to the side and reached the foot of
the flight outside its width (the robot met the stair's corner), and left the top over a side face; curved routes crossed the
flight sideways.

    python fix_stair_edge_routes.py ../../extended_v5 [--dry]

On tiles with `realised.stairs.kind == "open_side"`:
  - straight and turn-in-place routes: every point (start, waypoints, target, turn spots) is moved to |y| <= W / 2 - 0.25 m
    (the flight runs along x, centred on y = 0); z entries are re-read from the top surface;
  - curved routes that cross a side face of the flight or run on it within 0.25 m of a side edge are removed (they cannot be
    repaired by moving points). Route indices after a removed route shift down: `removed` in the printout lists
    (tile, old index) so fixed route samples can be remapped (x2-perception models/acp_depth/routes_plan_*.json).
The other stair kinds are only counted. make_nosed_stairs.py now builds the diagonal inside the width."""
import json, math, pathlib, sys
import numpy as np

D = pathlib.Path(sys.argv[1]); dry = "--dry" in sys.argv; M = 0.25
J = json.load(open(D / "nosed_stairs.json")); z = np.load(D / "nosed_stairs.npz")
labs = [str(s) for s in z["labels"]]; res = float(np.atleast_1d(z["resolution"])[0])
moved = 0; removed = []; other = 0
for t in J["tiles"]:
    i = t["index"]; G = z["height_top"][i]; c0 = t["cell0_center"]; kind = t["realised"]["stairs"]["kind"]
    B = [(z["box_center"][b], z["box_half"][b]) for b in range(int(z["box_start"][i]), int(z["box_start"][i + 1])) if labs[int(z["box_label"][b])] in ("stair_body", "stair_step")]
    x0, x1 = min(c[0] - h[0] for c, h in B), max(c[0] + h[0] for c, h in B); y0, y1 = min(c[1] - h[1] for c, h in B), max(c[1] + h[1] for c, h in B)
    H = lambda x, y: float(G[int(round((x - c0[0]) / res)), int(round((y - c0[1]) / res))])

    def edgy(r):
        P = [r["start"][:2]] + [w[:2] for w in r["waypoints"]]
        for a, b in zip(P[:-1], P[1:]):
            n = max(2, int(math.dist(a, b) / 0.03)); prev = None
            for s in range(n + 1):
                x, y = a[0] + (b[0] - a[0]) * s / n, a[1] + (b[1] - a[1]) * s / n; ins = x0 <= x <= x1 and y0 <= y <= y1
                if ins and H(x, y) > 0.05 and (y < y0 + M or y > y1 - M):
                    return True
                if prev is not None and ins != prev[0]:
                    xe, ye = (x, y) if ins else prev[1]
                    if (abs(ye - y0) < 0.04 or abs(ye - y1) < 0.04) and H(xe, ye) > 0.08:
                        return True
                prev = (ins, (x, y))
        return any(x0 <= u["at"][0] <= x1 and H(*u["at"]) > 0.05 and (u["at"][1] < y0 + M or u["at"][1] > y1 - M) for u in r.get("turns_in_place", []))

    if kind != "open_side":
        other += sum(edgy(r) for r in t["routes"]); continue
    e = max(0.05, min(-y0, y1) - M); keep = []
    for k, r in enumerate(t["routes"]):
        if not edgy(r):
            keep.append(r); continue
        if str(r.get("kind", "straight")).startswith("curve"):
            removed.append((t["tile_id"], k)); continue
        for p in [r["start"]] + r["waypoints"] + [u["at"] for u in r.get("turns_in_place", [])]:
            p[1] = float(np.clip(p[1], -e, e))
        if isinstance(r.get("target"), list) and len(r["target"]) >= 2:
            r["target"][1] = float(np.clip(r["target"][1], -e, e))
        if "z" in r and len(r["z"]) == len(r["waypoints"]) + 1:
            r["z"] = [H(*q[:2]) for q in [r["start"]] + r["waypoints"]]
        moved += 1; keep.append(r)
        assert not edgy(r), (t["tile_id"], k)
    t["routes"] = keep
    if "targets" in t:
        t["targets"] = [r["target"] for r in keep]
print("open-sided tiles: %d straight / turn routes moved inside the width, %d curved routes removed; other stair kinds: %d routes at an edge (not changed)" % (moved, len(removed), other))
print("removed", json.dumps(removed))
if not dry:
    json.dump(J, open(D / "nosed_stairs.json", "w"), indent=1); print("wrote", D / "nosed_stairs.json")
