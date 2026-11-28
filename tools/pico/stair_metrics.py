"""Step quality of stair clips on their props, measured the same way whatever made the clips (2026-11-28).

    python tools/pico/stair_metrics.py SET.pkl [--json OUT.json] [--names REGEX] [--quiet]

Reads SET.pkl and SET_props.json (solid boxes; the floor is z = 0). Plants are found here, not taken from the tool that
made the clip: a foot is planted while its lowest sole point is within NEAR of the surface under it and its toe moves
slower than SLOW (runs of MIN_S or longer, gaps up to GAP_S merged). The foot is its 12 sole spheres plus the toe and
heel tips of the shell (TOE ahead of the ankle, HEEL behind). Per clip:
  plants          number of plants (both feet)
  on_tread        plants with the whole foot over their own surface: overhang <= ON_TOL and no part inside a box
  clean           plants with overhang <= CLEAN_HANG, penetration <= CLEAN_PEN and slide <= CLEAN_SLIDE
  overhang        worst distance a toe or heel tip reaches past the edge of the plant's surface (over a lower level), m,
                  at the plant's flattest frame
  pen_stance      worst depth of a planted foot's point inside a box or the floor (the shortest way out through the top
                  or a side, so a toe touching a riser counts millimetres), m
  pen_swing       the same for swinging feet (a toe through a nosing or riser)
  float           worst height of a planted foot's lowest point above its surface (median over the plant), m
  slide           worst horizontal travel of a planted toe within one plant (farthest from the plant's median), m
  max_jvel        largest joint speed, rad/s, and its joint
  limit_frames    frames with a joint outside its range by more than 1e-3 rad
"""
import argparse, json, os, re, sys
import numpy as np, joblib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fit"))
import stairfit_lib as SF

TOE, HEEL = 0.148, 0.072
NEAR, SLOW, MIN_S, GAP_S = 0.025, 0.25, 0.16, 0.08
ON_TOL, CLEAN_HANG, CLEAN_PEN, CLEAN_SLIDE = 0.005, 0.03, 0.01, 0.01


class Boxes:
    def __init__(s, props):
        s.c = np.array([b["center"] for b in props], float).reshape(-1, 3); s.h = np.array([b["half"] for b in props], float).reshape(-1, 3)
        s.y = np.array([b["yaw"] for b in props], float)
        s.solid = np.array([b.get("kind", "step") != "wall" for b in props], bool)

    def _local(s, p):                                    # (N, B, 2) points in each box's frame
        d = p[:, None, :2] - s.c[None, :, :2]
        cy, sy = np.cos(s.y), np.sin(s.y)
        return np.stack([d[..., 0] * cy + d[..., 1] * sy, -d[..., 0] * sy + d[..., 1] * cy], -1)

    def height(s, p):
        """Surface height under points (N, >=2): the highest step box over the point, else the floor (walls left out)."""
        if not len(s.c): return np.zeros(len(p))
        l = s._local(p); over = (np.abs(l[..., 0]) <= s.h[:, 0]) & (np.abs(l[..., 1]) <= s.h[:, 1]) & s.solid
        return np.where(over, s.c[:, 2] + s.h[:, 2], 0.0).max(1)

    def depth(s, p):
        """Depth of points (N, 3) inside the boxes or the floor: the shortest way out through a top or a side; <= 0 outside."""
        out = -p[:, 2]
        if len(s.c):
            l = s._local(p); side = np.minimum(s.h[:, 0] - np.abs(l[..., 0]), s.h[:, 1] - np.abs(l[..., 1]))
            down = (s.c[:, 2] + s.h[:, 2])[None] - p[:, 2:3]
            inside = (side > 0) & (down > 0) & (p[:, 2:3] > (s.c[:, 2] - s.h[:, 2])[None] - 1e-6)
            out = np.maximum(out, np.where(inside, np.minimum(down, side), -1.0).max(1))
        return out


def foot_points(kin, q):
    """(T, 2, 14, 3): sole sphere bottoms, toe tip, heel tip; also ankle pos (T, 2, 3) and rot."""
    pos, rot, sole = kin.feet(q)
    zb = kin.sole_local[0][:, 2].min() - kin.sole_r
    tips = np.stack([pos + np.einsum("tfij,j->tfi", rot, [x, 0.0, zb]) for x in (TOE, -HEEL)], 2)
    return np.concatenate([sole, tips], 2), pos, rot


def measure(kin, clip, props):
    q = np.c_[np.asarray(clip["root_trans_offset"], float), np.asarray(clip["root_rot"], float)[:, [3, 0, 1, 2]], np.asarray(clip["dof"], float)]
    fps = float(clip.get("fps", 50)); T = len(q); B = Boxes(props)
    pts, pos, rot = foot_points(kin, q)
    surf = B.height(pts.reshape(-1, 3)).reshape(T, 2, 14)
    clear = (pts[..., 2] - surf)                                               # (T, 2, 14)
    depth = B.depth(pts.reshape(-1, 3)).reshape(T, 2, 14)
    toe = pts[:, :, 12]
    v = np.r_[np.zeros((1, 2)), np.linalg.norm(np.diff(toe[..., :2], axis=0), axis=2) * fps]
    v = np.stack([np.convolve(np.pad(v[:, f], 2, mode="edge"), np.ones(5) / 5, "valid") for f in range(2)], 1)
    planted = (clear.min(2) < NEAR) & (v < SLOW)
    plants, stance = [], np.zeros((T, 2), bool)
    for f in range(2):
        runs = []
        for a, e in SF._runs(planted[:, f]):
            if runs and a - runs[-1][1] <= GAP_S * fps: runs[-1] = (runs[-1][0], e)
            else: runs.append((a, e))
        for a, e in runs:
            if e - a < MIN_S * fps: continue
            stance[a:e, f] = True
            m = a + int(np.argmax(rot[a:e, f, 2, 2]))                         # flattest frame
            cen = pts[m, f, :12].mean(0)
            hp = float(B.height(cen[None])[0])
            hang = 0.0
            for tip in (12, 13):                                               # toe / heel tip past the surface's edge
                p = pts[m, f, tip]
                if B.height(p[None])[0] < hp - 0.01:
                    u = np.linspace(0, 1, 201)[:, None]; line = p[None, :2] + u * (cen[None, :2] - p[None, :2])
                    on = B.height(line) >= hp - 0.01
                    hang = max(hang, float(u[int(np.argmax(on)), 0] * np.linalg.norm(cen[:2] - p[:2])) if on.any() else 9.0)
            pen = float(depth[a:e, f].max())
            flt = float(np.median(pts[a:e, f, :, 2].min(1)) - hp)
            sl = float(np.linalg.norm(toe[a:e, f, :2] - np.median(toe[a:e, f, :2], 0), axis=1).max())
            plants.append(dict(foot=f, a=a, e=e, level_z=round(hp, 3), overhang=hang, pen=pen, float=flt, slide=sl))
    d = q[:, 7:]; jv = np.abs(np.diff(d, axis=0)) * fps
    j = int(np.argmax(jv.max(0))) if len(jv) else 0
    lim = ((d < kin.range[:, 0] - 1e-3) | (d > kin.range[:, 1] + 1e-3))
    sw = np.where(~stance[:, :, None], depth, -1.0)
    r = lambda x: round(float(x), 3)
    return dict(seconds=round(T / fps, 1), plants=len(plants),
                on_tread=sum(p["overhang"] <= ON_TOL and p["pen"] <= ON_TOL for p in plants),
                clean=sum(p["overhang"] <= CLEAN_HANG and p["pen"] <= CLEAN_PEN and p["slide"] <= CLEAN_SLIDE for p in plants),
                overhang=r(max([p["overhang"] for p in plants] or [0])), pen_stance=r(max([p["pen"] for p in plants] or [0])),
                pen_swing=r(max(sw.max(), 0)), float=r(max([p["float"] for p in plants] or [0])),
                slide=r(max([p["slide"] for p in plants] or [0])), slide_median=r(np.median([p["slide"] for p in plants] or [0])),
                max_jvel=round(float(jv.max()), 1), max_jvel_joint=kin.names[j],
                limit_frames=int(lim.any(1).sum()), limit_joints=[kin.names[i] for i in np.where(lim.any(0))[0]],
                plant_list=[{k: (round(v_, 3) if isinstance(v_, float) else v_) for k, v_ in p.items()} for p in plants])


def summary(rows):
    """Totals / medians / worst over clips: the line for a report."""
    g = lambda k: np.array([r[k] for r in rows.values()], float)
    if not rows: return dict(clips=0)
    P = int(g("plants").sum())
    return dict(clips=len(rows), seconds=round(float(g("seconds").sum()), 1), plants=P, on_tread=int(g("on_tread").sum()), clean=int(g("clean").sum()),
                overhang_median=round(float(np.median(g("overhang"))), 3), overhang_worst=round(float(g("overhang").max()), 3),
                pen_stance_median=round(float(np.median(g("pen_stance"))), 3), pen_stance_worst=round(float(g("pen_stance").max()), 3),
                pen_swing_median=round(float(np.median(g("pen_swing"))), 3), pen_swing_worst=round(float(g("pen_swing").max()), 3),
                slide_median=round(float(np.median(g("slide"))), 3), slide_worst=round(float(g("slide").max()), 3),
                max_jvel_median=round(float(np.median(g("max_jvel"))), 1), max_jvel_worst=round(float(g("max_jvel").max()), 1),
                limit_frames=int(g("limit_frames").sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set"); ap.add_argument("--json", default=""); ap.add_argument("--names", default=""); ap.add_argument("--quiet", action="store_true")
    A = ap.parse_args()
    C = joblib.load(A.set); PR = json.load(open(A.set[:-4] + "_props.json"))
    kin = SF.Kin(); rows = {}
    for n in C:
        if not re.search(A.names, n): continue
        rows[n] = m = measure(kin, C[n], PR.get(n, []))
        if not A.quiet:
            print("%-58s %5.1fs plants %2d on %2d clean %2d | hang %.3f pen st %.3f sw %.3f float %.3f slide %.3f | jvel %4.1f %s | lim %d %s" % (
                n[:58], m["seconds"], m["plants"], m["on_tread"], m["clean"], m["overhang"], m["pen_stance"], m["pen_swing"], m["float"], m["slide"],
                m["max_jvel"], m["max_jvel_joint"].replace("_joint", ""), m["limit_frames"], ",".join(x.replace("_joint", "") for x in m["limit_joints"])))
    s = summary(rows); print("SUMMARY", json.dumps(s))
    if A.json: json.dump(dict(summary=s, clips=rows), open(A.json, "w"), indent=1)
