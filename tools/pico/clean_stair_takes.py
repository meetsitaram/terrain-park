"""TRIAL (2026-11-28, not a set): last-mile clean-up of retargeted X2 stair takes: the recorded motion stays (gait, swings, knee bend, pelvis height,
timing, which tread each foot lands on); a stair is fitted under the recorded plants and the plants are made exact.

    python tools/pico/clean_stair_takes.py OUT_PREFIX data/<session>/x2/pico_from_<time>.npz [...] --rise 0.1232 [--run 0.212]

How the takes read (2026-11-28 garage stairs; measured, see data/2026-11-28_stairs/README.md "How the walk reads"): the walker
takes one tread per step and pulls up fast on the leading leg; the trailing foot leaves its step at once and hangs beside the
standing foot (leg straight, at the standing foot's height) for about half a second before it steps on. So for much of a
climb both ankles are level and only one foot stands. A foot is therefore NOT planted just because it is slow sideways.
  legs     spells where the root's height changes by more than half a riser per 1.5 s (cut_stair_legs.legs_of); the clip
           runs from the stand before to the stand after (both feet still, up to LEAD_S)
  plants   a foot stands while its sole centre moves slower than PLANT_SPEED in 3-D (so a foot riding up with the body is
           not a plant) for PLANT_MIN_S or longer; spells split by less than PLANT_GAP_S within MERGE_D of each other are one
  levels   each plant's level is its recorded height: round((lowest sole point - floor) / rise), the floor being the
           level-0 stand of the leg. Nothing is re-assigned; the residual is reported
  stair    along the root's travel; the first riser and (unless --run) the run are fitted by least squares to the recorded
           tread plants, so the stair goes where the walker stepped
  clean-up per plant, as small as it can be: the sole is laid flat (the rotation that levels it at its flattest frame,
           through the plant), set on its tread's height, moved along the stairs only as far as needed to stand wholly on
           its tread (centred when the tread is shorter than the foot), and held there for the whole plant (no slide).
           The correction is eased through the recorded swings, which keep their shape; the root moves with the mean of
           the feet's corrections; the legs are re-solved from the recorded joint angles (stairfit_lib multi-point IK).
           A swinging foot that passes through a step is raised by its depth. No swing or plant is generated
Per clip the output says how far the result is from the recording (ankles, root, leg joints) and stair_metrics.py's numbers.

Writes OUT_PREFIX.pkl (cleaned clips `<tag>_<take>_<up|dn><n>_<i>`), OUT_PREFIX_props.json (solid step boxes),
OUT_PREFIX_raw.pkl (the same seconds as retargeted, moved onto the same stair: for side-by-side review) and
OUT_PREFIX_meta.json. PA_ROBOT_DIR = the X2 robot_description folder.
"""
import argparse, json, math, os, sys
import numpy as np, joblib
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "fit"))
import stairfit_lib as SF, stair_metrics as M
from cut_stair_legs import legs_of, smooth

PLANT_SPEED, PLANT_MIN_S, PLANT_GAP_S, MERGE_D = float(os.environ.get("PLANT_SPEED", "0.25")), 0.12, 0.2, 0.06
SWITCH, SWITCH_N = 0.6, 3
HANG_OK = 0.03                              # m: a toe or heel may hang this far over its tread's nose (people's do); never into a riser
LEAD_S, MIN_RISERS, MAX_TURN_DEG = 0.8, 2, 35.0
TOE, HEEL, EDGE = 0.148, 0.072, 0.005       # m: foot shell ahead of / behind the ankle; clearance kept to a riser / nose
WIDTHS = (0.9, 1.2, 1.5)


class Flight:
    """n risers climbing +x from x0 (as tools/fit/gen_stairfit.py)."""
    def __init__(s, x0, rise, tread, n, width, x_end): s.x0, s.rise, s.tread, s.n, s.w, s.x_end = x0, rise, tread, n, width, x_end
    def riser(s, k): return s.x0 + k * s.tread
    def level(s, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        k = np.clip(np.floor((xy[:, 0] - s.x0) / s.tread) + 1, 0, s.n)
        return np.where((np.abs(xy[:, 1]) <= s.w / 2) & (xy[:, 0] <= s.x_end), k, 0)
    def height(s, xy): return s.level(xy) * s.rise
    def boxes(s):
        b = []
        for k in range(1, s.n + 1):
            xa, xb = s.riser(k - 1), (s.riser(k) if k < s.n else s.x_end)
            b.append(dict(kind="step", center=[(xa + xb) / 2, 0.0, k * s.rise / 2], half=[(xb - xa) / 2, s.w / 2, k * s.rise / 2], yaw=0.0))
        return b


def plants_of(cen, fps):
    """[(start, end)] per foot from the sole centres (T, 2, 3)."""
    out = []
    for f in range(2):
        v = smooth(np.r_[0.0, np.linalg.norm(np.diff(cen[:, f], axis=0), axis=1) * fps], 5)
        runs = []
        for a, e in SF._runs(v < PLANT_SPEED):
            if runs and a - runs[-1][1] <= PLANT_GAP_S * fps and np.linalg.norm(np.median(cen[a:e, f], 0) - np.median(cen[runs[-1][0]:runs[-1][1], f], 0)) < MERGE_D:
                runs[-1] = (runs[-1][0], e)
            else: runs.append((a, e))
        out.append([(a, e) for a, e in runs if e - a >= PLANT_MIN_S * fps])
    return out


def hold_support(kin, q):
    """The recorded joint angles untouched, the root moved so that the supporting foot stands still: per frame the support
    is the slower foot (toe point, 3-D; the other is taken only once it is clearly slower, SWITCH, for SWITCH_N frames), and
    the root is shifted by minus that foot's motion. This is all of the sliding: the body tracker's legs are right, its
    feet skate because the root (headset) path and the legs' reach do not agree. Returns (q, support (T,), the root's
    shift (T, 3))."""
    T = len(q); pos, rot, sole = kin.feet(q)
    toe = np.stack([pos[:, f] + np.einsum("tij,j->ti", rot[:, f], kin.sole_local[f][kin.ball].mean(0)) for f in range(2)], 1)
    v = np.stack([smooth(np.r_[0.0, np.linalg.norm(np.diff(toe[:, f], axis=0), axis=1) * SF.FPS], 5) for f in range(2)], 1)
    sup = np.zeros(T, int); cur = int(np.argmin(v[0])); cnt = 0
    for t in range(T):
        cnt = cnt + 1 if v[t, 1 - cur] < SWITCH * v[t, cur] else 0
        if cnt >= SWITCH_N: cur, cnt = 1 - cur, 0
        sup[t] = cur
    shift = np.zeros((T, 3))
    for t in range(1, T):
        shift[t] = shift[t - 1] - (toe[t, sup[t]] - toe[t - 1, sup[t]])
    q = q.copy(); q[:, :3] += shift
    return q, sup, shift


def clean_leg(kin, q, sign, rise, run_given, name):
    """q (T, 38) one leg as retargeted. Returns (cleaned q, raw q on the same stair, boxes, info) or (None, why)."""
    T = len(q); up = sign > 0
    drift = np.zeros((T, 3))            # hold_support (below) is NOT used: its choice of the supporting foot is not right yet (2026-11-28)
    pos, rot, sole = kin.feet(q); cen = sole.mean(2)
    runs = plants_of(cen, SF.FPS)
    if min(len(r) for r in runs) < 2: return None, "fewer than 2 plants of a foot"
    # the climb direction: the root's travel between the first and the last plant change
    a0, e1 = min(r[0][1] for r in runs), max(r[-1][0] for r in runs)
    d = q[min(e1, T - 1), :2] - q[a0, :2]
    if np.linalg.norm(d) < 0.3: return None, "the root travels under 0.3 m"
    q = SF.turn(q, (0.0 if up else math.pi) - math.atan2(d[1], d[0]), q[0, :2])
    q[:, 1] -= np.mean(q[a0:e1 + 1, 1])
    pos, rot, sole = kin.feet(q); cen = sole.mean(2)
    low = sole[..., 2].min(2)                                                # (T, 2)
    seq = sorted((a, e, f) for f in range(2) for a, e in runs[f])
    h = np.array([np.median(low[a:e, f]) for a, e, f in seq])
    zf = float(np.min(h[:2])) if up else float(np.min(h[-2:]))                # the floor: the level-0 stand
    zf = float(np.median([x for x in h if abs(x - zf) < 0.4 * rise]))
    n = int(round((h.max() - zf) / rise))
    top = float(np.median([x for x in h if abs(x - h.max()) < 0.4 * rise]))
    rise_nom, rise = rise, (top - zf) / max(n, 1)                             # this leg's own riser: the plants' total rise / n
    lv = np.round((h - zf) / rise).astype(int); res = (h - zf) / rise - lv
    n = int(lv.max())
    if n < MIN_RISERS or lv.min() < 0: return None, "levels %d..%d" % (lv.min(), lv.max())
    q[:, 2] -= zf; pos[..., 2] -= zf; sole[..., 2] -= zf; cen[..., 2] -= zf
    mid = {(a, f): a + int(np.argmax(rot[a:e, f, 2, 2])) for a, e, f in seq}
    sx = np.array([cen[mid[(a, f)], f, 0] for a, e, f in seq])
    tr = (lv >= 1) & (lv < n)
    if tr.sum() < 2: return None, "fewer than 2 plants on treads"
    if run_given: run, x0 = run_given, float(np.mean(sx[tr] - (lv[tr] - 0.5) * run_given))
    else:
        A = np.c_[np.ones(tr.sum()), lv[tr] - 0.5]; (x0, run), *_ = np.linalg.lstsq(A, sx[tr], rcond=None); x0, run = float(x0), float(run)
    if not 0.12 < run < 0.40: return None, "fitted run %.2f m" % run
    ymax = max(abs(cen[mid[(a, f)], f, 1]) for a, e, f in seq)
    width = next((w for w in WIDTHS if w / 2 - 0.12 >= ymax), None)
    if width is None: return None, "plants %.2f m to the side" % ymax
    course = Flight(x0, rise, run, n, width, max(x0 + (n - 1) * run + 1.0, float(sole[..., 0].max()) + 0.4))
    ANKLE_H = float(kin.sole_r - kin.sole_local[0][:, 2].min())
    offs, turns, tops, placed = [{}, {}], [{}, {}], [{}, {}], []
    for (a, e, f), k in zip(seq, lv):
        m_ = mid[(a, f)]
        yaw = math.atan2(rot[m_, f, 1, 0], rot[m_, f, 0, 0])
        fix = Rot.from_euler("z", yaw) * Rot.from_matrix(rot[m_, f]).inv()     # level the sole at its flattest frame; heading kept
        c, s_ = math.cos(yaw), math.sin(yaw)
        tips = pos[m_, f, 0] + np.array([TOE * c, -HEEL * c, 0.05 * abs(s_), -0.05 * abs(s_)])     # the shell's reach along the stairs
        lo, hi = tips.min(), tips.max()
        t_lo = course.riser(k - 1) + EDGE if k >= 1 else -np.inf               # its own tread (floor: to the first riser; landing: from its edge)
        t_hi = course.riser(k) - EDGE if k < n else np.inf
        if k >= 1: t_lo -= EDGE + HANG_OK                                    # the end over the nose may hang HANG_OK
        if hi - lo > t_hi - t_lo: dx = (t_lo + t_hi) / 2 - (lo + hi) / 2       # longer than the tread: centred
        else: dx = max(t_lo - lo, 0.0) + min(t_hi - hi, 0.0)
        offs[f][a] = np.array([dx, 0.0, k * rise + ANKLE_H - pos[m_, f, 2]]); turns[f][a] = fix.as_rotvec(); tops[f][a] = k * rise
        placed.append(dict(foot=f, a=int(a), e=int(e), level=int(k), dx_cm=round(100 * dx, 1), dz_cm=round(100 * float(offs[f][a][2]), 1),
                           tilt_deg=round(float(np.degrees(np.linalg.norm(fix.as_rotvec()))), 1)))
    lst = lambda dct: [[dct[f][a] for a, _ in runs[f]] for f in range(2)]
    out, miss, pmiss, stance = SF.apply_offsets(q, pos, rot, runs, lst(offs), lst(turns), course, kin, tops=lst(tops),
                                                pin=[[mid[(a, f)] for a, _ in runs[f]] for f in range(2)], swings=False)
    p2, r2, s2 = kin.feet(out)
    q_rec = q                                                                # the recording with its support held: joints as recorded
    dj = np.abs(out[:, kin.legs_q] - q[:, kin.legs_q]); dfoot = np.linalg.norm(p2 - pos, axis=2); droot = np.linalg.norm(out[:, :3] - q[:, :3], axis=1)
    slide = [float(np.linalg.norm(cen[a:e, f, :2] - np.median(cen[a:e, f, :2], 0), axis=1).max()) for a, e, f in seq]
    info = dict(direction="up" if up else "dn", risers=n, rise=round(rise, 4), run_fitted=round(run, 3), rise_nominal=rise_nom,
                root_moved_to_hold_support_cm=dict(end=round(100 * float(np.linalg.norm(drift[-1])), 1), per_s=round(100 * float(np.linalg.norm(np.diff(drift, axis=0), axis=1).sum() / (T / SF.FPS)), 1)), width=width, plants=len(seq),
                level_residual_risers=dict(median=round(float(np.median(np.abs(res))), 2), worst=round(float(np.abs(res).max()), 2)),
                recorded_slide_cm=dict(median=round(100 * float(np.median(slide)), 1), worst=round(100 * max(slide), 1)),
                plant_shift_cm=dict(along_median=round(float(np.median([abs(p["dx_cm"]) for p in placed])), 1), along_worst=max(abs(p["dx_cm"]) for p in placed),
                                    height_median=round(float(np.median([abs(p["dz_cm"]) for p in placed])), 1), height_worst=max(abs(p["dz_cm"]) for p in placed)),
                change_from_recording=dict(ankle_cm=dict(mean=round(100 * float(dfoot.mean()), 1), p95=round(100 * float(np.percentile(dfoot, 95)), 1), worst=round(100 * float(dfoot.max()), 1)),
                                           root_cm=dict(mean=round(100 * float(droot.mean()), 1), worst=round(100 * float(droot.max()), 1)),
                                           leg_joint_rad=dict(mean=round(float(dj.mean()), 3), p95=round(float(np.percentile(dj, 95)), 3), worst=round(float(dj.max()), 2))),
                ik_miss_cm=round(100 * float(pmiss[stance].max()), 1), plant_list=placed)
    return (out, q, course.boxes(), info), None


def as_clip(q):
    return dict(root_trans_offset=q[:, :3].astype(np.float32), root_rot=q[:, [4, 5, 6, 3]].astype(np.float32), dof=q[:, 7:].astype(np.float32), fps=SF.FPS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out"); ap.add_argument("takes", nargs="+"); ap.add_argument("--rise", type=float, required=True)
    ap.add_argument("--run", type=float, default=0.0, help="tread run at robot scale (default: fitted per leg to the recorded plants)")
    ap.add_argument("--tag", default="pico_stairs")
    A = ap.parse_args()
    kin = SF.Kin(); clean, raw, props, meta = {}, {}, {}, {}
    for path in A.takes:
        k = np.load(path); names = [str(x) for x in k["joint_names"]]; take = os.path.basename(path).split("_")[-1][:-4]
        Q = np.c_[k["root_pos"], k["root_quat_wxyz"], k["q"][:, [names.index(x) for x in kin.names]]].astype(float); T = len(Q)
        if T < 100: print(take, "under 2 s"); continue
        pos, rot, sole = kin.feet(Q); cen = sole.mean(2)
        v = np.stack([smooth(np.r_[0.0, np.linalg.norm(np.diff(cen[:, f], axis=0), axis=1) * SF.FPS], 5) for f in range(2)], 1).max(1)
        z = smooth(Q[:, 2], 9); yaw = smooth(np.unwrap(Rot.from_quat(Q[:, [4, 5, 6, 3]]).as_euler("zyx")[:, 0]), 51)
        for li, (la, le, sign) in enumerate(legs_of(Q[:, 2], A.rise, SF.FPS)):
            n_est = int(round(abs(z[le - 1] - z[la]) / A.rise)); where = "%s %s %.1f-%.1f s" % (take, "up" if sign > 0 else "dn", la / SF.FPS, le / SF.FPS)
            if n_est < MIN_RISERS: continue
            a, e = la, le                                                     # out to the stands: both feet still
            while a > 0 and not (v[a] < PLANT_SPEED and abs(z[a] - z[max(a - 10, 0)]) < 0.01): a -= 1
            while e < T - 1 and not (v[e] < PLANT_SPEED and abs(z[min(e + 10, T - 1)] - z[e]) < 0.01): e += 1
            a2, e2 = a, e
            while a2 > max(a - int(LEAD_S * SF.FPS), 0) and v[a2 - 1] < PLANT_SPEED: a2 -= 1
            while e2 < min(e + int(LEAD_S * SF.FPS), T) and v[min(e2, T - 1)] < PLANT_SPEED: e2 += 1
            turn = float(np.degrees(np.ptp(yaw[la + (le - la) // 6:le - (le - la) // 6])))       # the middle two thirds: the walker turns onto and off the flight
            if turn > MAX_TURN_DEG: print(where, "(%d risers): turns %.0f deg" % (n_est, turn)); continue
            res, why = clean_leg(kin, Q[a2:e2].copy(), sign, A.rise, A.run, take)
            if res is None: print(where, "(%d risers): %s" % (n_est, why)); continue
            out, rq, boxes, info = res
            name = "%s_%s_%s%d_%d" % (A.tag, take, info["direction"], info["risers"], li)
            clean[name], raw[name], props[name] = as_clip(out), as_clip(rq), boxes
            m_c = M.measure(kin, clean[name], boxes); m_r = M.measure(kin, raw[name], boxes)
            for m_ in (m_c, m_r): m_.pop("plant_list")
            meta[name] = dict(take=take, take_seconds=[round(a2 / SF.FPS, 2), round(e2 / SF.FPS, 2)], turn_deg=round(turn, 1), **info, metrics=m_c, metrics_recorded_on_same_stair=m_r)
            c = info["change_from_recording"]
            print("%s -> %s: %d risers, rise %.3f run %.3f, %d plants (level residual worst %.2f riser); plant shift along %.1f / height %.1f cm worst; ankle change mean %.1f worst %.1f cm, leg joints mean %.3f worst %.2f rad; jvel %.1f (recorded %.1f); pen %.3f / %.3f, slide %.3f (recorded pen %.3f / %.3f, slide %.3f)" % (
                where, name, info["risers"], info["rise"], info["run_fitted"], info["plants"], info["level_residual_risers"]["worst"], info["plant_shift_cm"]["along_worst"], info["plant_shift_cm"]["height_worst"],
                c["ankle_cm"]["mean"], c["ankle_cm"]["worst"], c["leg_joint_rad"]["mean"], c["leg_joint_rad"]["worst"], m_c["max_jvel"], m_r["max_jvel"],
                m_c["pen_stance"], m_c["pen_swing"], m_c["slide"], m_r["pen_stance"], m_r["pen_swing"], m_r["slide"]), flush=True)
    joblib.dump(clean, A.out + ".pkl", compress=3); joblib.dump(raw, A.out + "_raw.pkl", compress=3)
    json.dump(props, open(A.out + "_props.json", "w")); json.dump(props, open(A.out + "_raw_props.json", "w")); json.dump(meta, open(A.out + "_meta.json", "w"), indent=1)
    print("%d clips, %.0f s -> %s.pkl" % (len(clean), sum(len(c["dof"]) for c in clean.values()) / 50, A.out))
