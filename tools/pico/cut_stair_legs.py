"""Cut climbs and descents ("legs") out of retargeted X2 stair takes, with every footstep and the level it stands on.

    python tools/pico/cut_stair_legs.py OUT_PREFIX data/<session>/x2/pico_from_<time>.npz [...] --rise 0.1232

NOTE (2026-11-28, corrected): this cutter assumes one foot is always planted and times the steps from the root's height.
That is not how the walker moved (the trailing foot leaves its step at once and hangs beside the standing foot), and the
recorded plants are in fact on the treads (data/2026-11-28_stairs/README.md, "How the walk reads"). Its footsteps feed the
generated-legs sets only (tools/fit/gen_stairfit.py --captured); they are not the recorded plants.
  legs     spells where the root's height changes by more than half a riser per 1.5 s, in one direction; the number of
           risers n is the root's rise over the spell / --rise (a leg of fewer than MIN_RISERS is dropped)
  steps    the walker takes the stairs one tread per step, feet alternating: n + 1 steps onto levels 1, 2, .. n, n (a climb)
           or n-1, .. 0, 0 (a descent). Step k touches down when the root has covered k - TD_RISE risers (measured on the
           takes where the swings are plain: 0.2-0.3 short of the level); the last step (the trailing foot joining the
           other) one step period later. The feet's own speed peaks are too irregular to time the steps (two touchdowns
           0.4 s apart, then 1 s), so a step's swing is the time before its touchdown, less DS_SHARE (climb 0.2, descent 0.05) of the time since
           the touchdown before (double support, at least MIN_DS frames), at most MAX_SWING_S. The feet's speed only says
           which foot leads: the one whose peaks, in the windows before the touchdowns, are the higher on average
           (lead_peaks_mps in the output: with this leader / with the other; nearly equal = a guess)
  dropped  (printed with the reason) when two touchdowns are under MIN_SWING_S + double support apart, or when the
           walker turns more than MAX_TURN_DEG before the last tread (a turn on the stairs or on a landing)
  clip     from the double support before the first swing (up to LEAD_S of it, while both feet are slow) to the one after
           the last swing

Writes OUT_PREFIX.pkl (clips `<tag>_<take>_<up|dn><n>_<i>` in the set format: root_trans_offset, root_rot xyzw, dof in MJCF
order, fps; the motion as retargeted, uncleaned) and OUT_PREFIX_legs.json (per clip: take, t0, t1, direction, risers,
stances [[foot 0 left / 1 right, first frame, end frame, level]] in clip frames). tools/fit/gen_stairfit.py --captured
reads both and puts the feet on a flight.
"""
import argparse, json, os, sys
import numpy as np, joblib
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fit"))
import stairfit_lib as SF

TD_RISE, MIN_SWING_S, MAX_SWING_S, MIN_DS = 0.3, 0.34, 0.8, 3
DS_SHARE = {1: 0.2, -1: float(os.environ.get('DS_DN', '0.05'))}   # climb / descent: going down the trailing foot leaves early (its ankle is at its limit)
MIN_RISERS, MAX_TURN_DEG, LEAD_S, STILL = 2, 35.0, 0.8, 0.5
MIN_LEAD = 8
WIN = (0.65, 0.15)          # a step's swing peak is looked for from 0.65 step periods before its touchdown to 0.15 after


def smooth(x, n):
    return np.convolve(np.pad(x, n // 2, mode="edge"), np.ones(n) / n, "valid")[:len(x)]


def legs_of(z, rise, fps):
    """[(start, end, +1 / -1)]: spells where the root's height z changes by more than half a riser per 1.5 s."""
    h = int(0.75 * fps); zs = smooth(z, 9)
    d = np.array([zs[min(t + h, len(z) - 1)] - zs[max(t - h, 0)] for t in range(len(z))])
    out = []
    for sign in (1, -1):
        out += [(a, e, sign) for a, e in SF._runs(sign * d > 0.5 * rise)]
    return sorted(out)


def steps_of(v, prog, n, la, le, fps, sign=1):
    """The n + 1 swings [(start, end, foot)] of a leg. v (T, 2) the feet's horizontal speed, prog (T,) the root's progress
    in risers (0 at the leg's start level, n at its end), la / le the leg's frames. Returns (swings, None) or (None, why)."""
    T = len(v)
    td = []
    for k in range(1, n + 1):
        hit = np.where(prog[la:] >= k - TD_RISE)[0]
        if not len(hit): return None, "the root never reaches step %d" % k
        td.append(la + int(hit[0]))
    period = int(np.median(np.diff(td))) if n > 1 else int(0.8 * fps)
    td.append(min(td[-1] + period, T - 1))
    win = [(max(td[i] - int(WIN[0] * period), 0), min(td[i] + int(WIN[1] * period), T - 1)) for i in range(n + 1)]
    best = None
    for lead in range(2):
        pk = []
        for i, (a, e) in enumerate(win):
            f = (lead + i) % 2
            pk.append((a + int(np.argmax(v[a:e + 1, f])), f))
        score = float(np.mean([v[p, f] for p, f in pk]))
        if best is None or score > best[0]: best, other = (score, pk), (best[0] if best else 0.0)
        else: other = score
    score, pk = best
    out = []
    for i, (p, f) in enumerate(pk):
        gap = td[i] - td[i - 1] if i else int(MAX_SWING_S * fps) + 10
        ds = max(MIN_DS, int(DS_SHARE[sign] * gap))                                # double support after the step before
        e = td[i]; a = max(e - int(MAX_SWING_S * fps * (1.5 if sign < 0 else 1.0)), e - gap + ds, 0)
        if e - a < int(MIN_SWING_S * fps): return None, "step %d: %.2f s after the step before, too quick for a swing" % (i + 1, gap / fps)
        out.append((int(a), int(e), int(f)))
    return out, (round(score, 2), round(other, 2))


def cut_take(kin, path, rise, tag):
    k = np.load(path); names = [str(n) for n in k["joint_names"]]
    q = np.c_[k["root_pos"], k["root_quat_wxyz"], k["q"][:, [names.index(n) for n in kin.names]]].astype(float)
    t = k["t"]; T = len(q)
    if T < 100: return {}, {}, [os.path.basename(path) + ": under 2 s"]
    fps = float(round(1.0 / np.median(np.diff(t))))
    assert fps == SF.FPS, "expected a 50 Hz take"
    pos, rot, sole = kin.feet(q); cen = sole.mean(2)
    v = np.stack([smooth(np.r_[0.0, np.linalg.norm(np.diff(cen[:, f, :2], axis=0), axis=1) * fps], 7) for f in range(2)], 1)
    z = smooth(q[:, 2], 9)
    yaw = smooth(np.unwrap(Rot.from_quat(q[:, [4, 5, 6, 3]]).as_euler("zyx")[:, 0]), 51)
    take = os.path.basename(path).split("_")[-1][:-4]
    clips, meta, notes = {}, {}, []
    for li, (la, le, sign) in enumerate(legs_of(q[:, 2], rise, fps)):
        z0 = float(np.median(z[max(la - int(0.3 * fps), 0):la + 1])); z1 = float(np.median(z[le - 1:le + int(0.3 * fps)]))
        n = int(round(abs(z1 - z0) / rise)); d = "up" if sign > 0 else "dn"
        where = "%s %s %.1f-%.1f s (%d risers)" % (take, d, la / fps, le / fps, n)
        if n < MIN_RISERS: notes.append(where + ": under %d risers" % MIN_RISERS); continue
        prog = np.maximum.accumulate(sign * (z - z0) / (abs(z1 - z0) / n))
        st, why = steps_of(v, prog, n, max(la - int(0.5 * fps), 0), le, fps, sign)
        if st is None: notes.append(where + ": " + why); continue
        lead_peaks = why                                                      # mean swing speed peak with this leader / with the other foot leading
        turn = float(np.degrees(np.ptp(yaw[st[0][0]:st[-3][1] if n > 2 else st[-2][0]])))      # up to the last tread
        if turn > MAX_TURN_DEG: notes.append(where + ": turns %.0f deg on the stairs" % turn); continue
        a, e = max(st[0][0] - MIN_LEAD, 0), min(st[-1][1] + MIN_LEAD, T)        # the clip: MIN_LEAD frames of double support at each
        while a > max(st[0][0] - int(LEAD_S * fps), 0) and v[a - 1].max() < STILL: a -= 1     # end, more (to LEAD_S) while both feet are slow
        while e < min(st[-1][1] + int(LEAD_S * fps), T) and v[e].max() < STILL: e += 1
        if st[0][0] - a < MIN_LEAD or e - st[-1][1] < MIN_LEAD: notes.append(where + ": the take starts or ends within the leg"); continue
        lv_start, lv = (0, [min(i + 1, n) for i in range(n + 1)]) if sign > 0 else (n, [max(n - 1 - i, 0) for i in range(n + 1)])
        stances = []
        for f in range(2):
            cur, lvl = a, lv_start
            for (sa, se, sf), l in zip(st, lv):
                if sf != f: continue
                stances.append([f, int(cur - a), int(sa - a), int(lvl)]); cur, lvl = se, l
            stances.append([f, int(cur - a), int(e - a), int(lvl)])
        name = "%s_%s_%s%d_%d" % (tag, take, d, n, li)
        clips[name] = dict(root_trans_offset=q[a:e, :3].astype(np.float32), root_rot=q[a:e, [4, 5, 6, 3]].astype(np.float32), dof=q[a:e, 7:].astype(np.float32), fps=int(fps))
        meta[name] = dict(take=take, t0=round(a / fps, 2), t1=round(e / fps, 2), direction=d, risers=n, turn_deg=round(turn, 1),
                          root_rise_m=round(float(z1 - z0), 3), lead_foot=SF.SIDES[st[0][2]], lead_peaks_mps=lead_peaks, stances=sorted(stances, key=lambda s: s[1]))
        notes.append(where + ": cut %.1f-%.1f s -> %s" % (a / fps, e / fps, name))
    return clips, meta, notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out"); ap.add_argument("takes", nargs="+"); ap.add_argument("--rise", type=float, required=True, help="riser at robot scale, m")
    ap.add_argument("--tag", default="pico_stair")
    A = ap.parse_args()
    kin = SF.Kin(); clips, meta = {}, {}
    for p in A.takes:
        c, m, notes = cut_take(kin, p, A.rise, A.tag); clips.update(c); meta.update(m)
        print("\n".join(notes) if notes else os.path.basename(p) + ": no leg")
    joblib.dump(clips, A.out + ".pkl"); json.dump(meta, open(A.out + "_legs.json", "w"), indent=1)
    up = [m for m in meta.values() if m["direction"] == "up"]
    print("%d legs (%d climbs, %d descents), %.0f s, %d risers in all -> %s.pkl" % (
        len(meta), len(up), len(meta) - len(up), sum(len(c["dof"]) for c in clips.values()) / 50, sum(m["risers"] for m in meta.values()), A.out))
