"""Stair reference motions from our own flat walks: a walk + a random flight of stairs built under its footsteps, the feet
re-solved onto the treads ("generated and fitted", as gen_stonefit.py does for stepping stones).

Method (IK-based; stairfit_lib.py is the fitter - our own code; nothing here reads a motion corpus):
  stances   per foot, the frames it stands (lowest sole sphere within 2.5 cm of the lower foot's, its slowest grounded
            sphere under 0.25 m/s: gen_stonefit.py's rule); in time order they are the walk's footsteps
  flight    drawn per clip from the seed: riser, tread, width, side walls and the number of risers n (as many as the walk
            has steps for in half the draws, fewer in the others; at most --max-risers). The stairs climb along +x. A
            climb walks +x; a descent is the same walk turned to walk -x, so the feet face DOWN the stairs (a climb
            played backwards would walk down backwards)
  levels    in climbing order the first two stances (the start pose) stay on the floor; from then on every stance that
            advances at least MIN_ADV goes one level further (floor 0, treads 1..n-1, landing n) and one that does not
            (feet together, a re-plant) shares the level before it; both feet end on the landing
  targets   every stance is laid flat: the rotation that makes its sole level at the stance's flattest frame is applied
            through the whole stance (captured feet stand a few degrees tilted; a heel-off within the stance stays) and
            its lowest sole point is kept on the surface in every frame (captured stance feet drift a few cm in height).
            The flight starts FLOOR_GAP past the floor stance nearest to it, so the floor stances stay where they were.
            A tread stance is turned straight along the stairs (at most MAX_TURN, else the clip is rejected), climbing
            with its toe TOE_GAP short of the next riser, descending with its heel HEEL_GAP short of the riser behind
            it. The landing stances move together, the one nearest the edge to LANDING_IN past it. Every step on the
            stairs is thus one tread long whatever the walk's own step was; the shift adds up along the flight
  solve     stairfit_lib.apply_offsets: swings trimmed and optimised over the stair noses, the pelvis moved by the mean
            of the feet's offsets and kept within the legs' reach, legs by multi-point IK inside the joint limits with
            the heel free to lift where a flat foot is out of reach; arms, waist, head and pelvis orientation as captured
Limits (read before using a set):
  - kinematic only: no dynamics, no balance check. Timing is the walk's; a 60 cm step put on a 28 cm tread slows the
    pelvis, it does not re-time the step. The upper body does not lean into the climb
  - a flight has at most as many risers as the walk has steps after its start pose: our 1-3 m crossings give 2, a few 3-5
  - the leading knee is deeply bent at each touchdown going up, the trailing foot stands on its toe at each touchdown going
    down (the pelvis is half a riser between the feet); the X2's ankle (0.8 rad up, 0.45 down) is the limit: descents on
    risers of 14 cm and more mostly fail the checks
  - self-collision (knee against knee, hand against thigh) is not checked
  - input must be a walk on flat ground; a captured stair walk goes through tools/fit_stairs_x2.py

Accepted only if (reject reasons are counted in the report):
  - arms within the range the set's own clips use (1st-99th percentile + 0.2 rad), as gen_stonefit.py
  - every stance target reached: the toe within IK_STANCE of its target (the heel may lift, the sole at most MAX_HEEL off
    its flat target); every swing within IK_ANY
  - every stance on its own tread: sole centre over its level, >= EDGE_IN from the tread's nose and from the next riser,
    SIDE_IN inside the flight's side, and >= MIN_ON of the sole's bottom spheres within 1.5 cm of the surface (median
    over the stance: no floating, no sinking)
  - no foot or shin inside the stairs in any frame: sole spheres and the toe / heel tips at most MAX_PEN below the surface
    under them (a toe through a riser reads as a deep penetration), the shin (knee to ankle, 4.5 cm thick) clear of
    every step
  - joints inside their limits, |hip yaw| <= YAW_MAX (no flipped leg), joint speed <= MAX_JVEL
A drawn width too narrow for the walk is widened first; a wall that a hand or elbow comes within 8 cm of is left out.

    python tools/fit/gen_stairfit.py SRC.pkl OUT_PREFIX [--seed 11] [--k 2] [--rise 0.10 0.19] [--tread 0.24 0.32]
           [--dirs up,dn] [--widths 0.9 1.2 1.5] [--walls none,left,right,both] [--min-risers 2] [--max-risers 8]
           [--names REGEX] [--limit N] [--jobs 4]          (PA_ROBOT_DIR = the X2 robot_description folder)
Writes OUT_PREFIX.pkl (clips stairfit_{up,dn}<n>_r<mm>_t<mm>_w<cm>_<walls>_<source clip>, the usual clip format),
OUT_PREFIX_props.json (solid boxes: kind step / wall, centre, half, yaw) and OUT_PREFIX_report.json (accepted clips with
their numbers, rejected with the reason, reject_reasons counted). CPU only: 2-5 s a fit, --jobs in parallel.
"""
import argparse, json, math, os, re, sys, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import joblib
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stairfit_lib as SF

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--k", type=int, default=2, help="flights drawn per clip and direction")
ap.add_argument("--dirs", default="up,dn")
ap.add_argument("--rise", type=float, nargs=2, default=(0.10, 0.19), help="riser range (m)")
ap.add_argument("--tread", type=float, nargs=2, default=(0.24, 0.32), help="tread range (m)")
ap.add_argument("--widths", type=float, nargs="+", default=(0.9, 1.2, 1.5))
ap.add_argument("--walls", default="none,left,right,both")
ap.add_argument("--min-risers", type=int, default=2); ap.add_argument("--max-risers", type=int, default=8)
ap.add_argument("--names", default="", help="regex: only source clips that match")
ap.add_argument("--limit", type=int, default=0, help="only the first N source clips")
ap.add_argument("--jobs", type=int, default=4)
A = ap.parse_args()

TOE, HEEL = 0.148, 0.072                 # m: foot shell ahead of / behind the ankle
SOLE_X = (TOE - HEEL) / 2                # m: sole centre ahead of the ankle
TOE_GAP, HEEL_GAP = 0.02, 0.05           # m: climbing toe short of the next riser / descending heel short of the riser behind
LANDING_IN, FLOOR_GAP = 0.12, 0.05       # m: landing sole centre past the edge / floor foot short of the first riser
MAX_TURN = 0.45                          # rad: most a tread foot is turned to face along the stairs (more: the walk is turning)
SIDE_IN = 0.12                           # m: a stance's sole centre at least this far inside the flight's side
MIN_ADV = 0.12                           # m: a stance this far past the one before is a step onto the next level
WALL_T, WALL_H = 0.05, 1.0               # m: wall thickness, height above the landing
ARMS = [f"{s}_{j}_joint" for s in SF.SIDES for j in ("shoulder_roll", "shoulder_yaw", "elbow")]
IK_STANCE, IK_ANY, MAX_HEEL = 0.02, 0.08, 0.10   # m
MIN_ON, EDGE_IN, MAX_PEN = 0.6, 0.05, 0.015
YAW_MAX, MAX_JVEL = 1.5, float(os.environ.get("STAIRFIT_MAX_JVEL", "16"))   # rad, rad/s (our crossings: up to 10.6 rad/s)


class Flight:
    """n risers climbing +x from x0, treads `tread` deep, a landing to x_end; `width` wide, centred on y = 0."""

    def __init__(s, x0, rise, tread, n, width, x_end):
        s.x0, s.rise, s.tread, s.n, s.w, s.x_end = x0, rise, tread, n, width, x_end

    def riser(s, k): return s.x0 + k * s.tread

    def level(s, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        k = np.clip(np.floor((xy[:, 0] - s.x0) / s.tread) + 1, 0, s.n)
        return np.where((np.abs(xy[:, 1]) <= s.w / 2) & (xy[:, 0] <= s.x_end), k, 0)

    def height(s, xy): return s.level(xy) * s.rise

    def boxes(s, walls):
        b = []
        for k in range(1, s.n + 1):                     # solid from the floor: step k under tread k (the last: the landing)
            xa, xb = s.riser(k - 1), (s.riser(k) if k < s.n else s.x_end)
            b.append(dict(kind="step", center=[(xa + xb) / 2, 0.0, k * s.rise / 2], half=[(xb - xa) / 2, s.w / 2, k * s.rise / 2], yaw=0.0))
        xa, hz = s.x0 - 1.0, (s.n * s.rise + WALL_H) / 2
        for side in {"left": (1,), "right": (-1,), "both": (1, -1)}.get(walls, ()):
            b.append(dict(kind="wall", center=[(xa + s.x_end) / 2, side * (s.w / 2 + WALL_T / 2), hz], half=[(s.x_end - xa) / 2, WALL_T / 2, hz], yaw=0.0))
        return b


def stances(sole, floor):
    """[(start, end)] of one foot's stances from its sole sphere bottoms (T, 12, 3): low and still (gen_stonefit.py's rule;
    floor (T,) is the lower foot's height in each frame, since a captured walk's ground drifts by a few cm along a clip);
    runs of at least 4 frames, merged across gaps of up to 5 frames."""
    low = sole[:, :, 2].min(1)
    vs = np.r_[np.zeros((1, sole.shape[1])), np.linalg.norm(np.diff(sole, axis=0), axis=2) * SF.FPS]
    st = (low < floor + 0.025) & (np.where(sole[:, :, 2] < floor[:, None] + 0.02, vs, 9.0).min(1) < 0.25)
    out = []
    for a, e in SF._runs(st):
        if out and a - out[-1][1] <= 5: out[-1] = (out[-1][0], e)
        else: out.append((a, e))
    return [(a, e) for a, e in out if e - a >= 4]


def assign(seq, cx, rng):
    """Levels for the stances seq [(a, e, f)] in climbing order, cx their sole-centre position along the climb. Returns
    (levels, n) or (None, reason)."""
    M = len(seq)
    adv = [i for i in range(2, M) if cx[i] - cx[i - 1] >= MIN_ADV]            # stances that step onto the next level
    for i in range(1, M):
        if seq[i][2] == seq[i - 1][2] and abs(cx[i] - cx[i - 1]) >= MIN_ADV:
            return None, "the same foot steps twice in a row"
    last_both = min(max(i for i in range(M) if seq[i][2] == f) for f in range(2))
    adv = [i for i in adv if i <= last_both]                                # both feet must still reach the last level
    nmax = min(len(adv), A.max_risers)
    if nmax < A.min_risers:
        return None, "too few steps for a flight of %d risers" % A.min_risers
    n = nmax if rng.random() < 0.5 else int(rng.integers(A.min_risers, nmax + 1))      # half the draws: as long as the walk allows
    first = int(rng.integers(0, len(adv) - n + 1))                          # which step is the first onto the stairs
    up = set(adv[first:first + n])
    lvl, k = [], 0
    for i in range(M):
        k += i in up
        lvl.append(k)
    return lvl, n


def fit_one(job):
    name, direction, j = job
    rng = np.random.default_rng([A.seed, zlib.crc32(name.encode()), j, direction == "dn"])
    rise, tread = round(float(rng.uniform(*A.rise)), 3), round(float(rng.uniform(*A.tread)), 3)
    width = float(A.widths[rng.integers(len(A.widths))]); walls = A.walls.split(",")[rng.integers(len(A.walls.split(",")))]
    wide = lambda ymax: [w for w in A.widths if w / 2 - SIDE_IN >= ymax]            # widths the walk's stances fit on
    clip = SRC[name]
    q = np.c_[np.asarray(clip["root_trans_offset"], float), np.asarray(clip["root_rot"], float)[:, [3, 0, 1, 2]], np.asarray(clip["dof"], float)]
    T = len(q); up = direction == "up"

    def tag(n): return "stairfit_%s%d_r%d_t%d_w%d_%s_%s" % (direction, n, round(1000 * rise), round(1000 * tread), round(100 * width), walls, name)
    dof = q[:, 7:]
    arm = dof[:, ARM_I]
    if (arm < ARM_LO).any() or (arm > ARM_HI).any():
        return tag(0), None, "arm pose outside the set's range"
    # place: travel along +x (climb) or -x (descent), centred on the flight with a small random offset across
    pos, rot, sole = KIN.feet(q)
    floor = sole[..., 2].min(-1).min(-1)                                    # (T,) the lower foot's lowest sphere
    runs = [stances(sole[:, f], floor) for f in range(2)]
    if min(len(r) for r in runs) < 2:
        return tag(0), None, "fewer than 2 stances per foot"
    cen = sole.mean(2)
    c0, c1 = [np.mean([cen[(r[i][0] + r[i][1]) // 2, f, :2] for f, r in enumerate(runs)], 0) for i in (0, -1)]
    q = SF.turn(q, (0.0 if up else math.pi) - math.atan2(*(c1 - c0)[::-1]), q[0, :2])
    pos, rot, sole = KIN.feet(q); cen = sole.mean(2)
    q[:, 1] += float(rng.uniform(-0.1, 0.1)) - np.mean([cen[(a + e) // 2, f, 1] for f in range(2) for a, e in runs[f]])
    pos, rot, sole = KIN.feet(q); cen = sole.mean(2)
    # stances in climbing order (time for a climb, reversed for a descent) and their levels
    seq = sorted([(a, e, f) for f in range(2) for a, e in runs[f]], reverse=not up)
    lv, n = assign(seq, [cen[(a + e) // 2, f, 0] for a, e, f in seq], rng)
    if lv is None:
        return tag(0), None, n
    ymax = max(abs(cen[(a + e) // 2, f, 1]) for a, e, f in seq)
    if width / 2 - SIDE_IN < ymax:                                          # the drawn width is too narrow for this walk: the
        if not wide(ymax):                                                  # narrowest that fits
            return tag(n), None, "the walk strays %.2f m to the side: wider than any flight" % ymax
        width = float(min(wide(ymax)))
    mid = {(a, f): a + int(np.argmax(rot[a:e, f, 2, 2])) for a, e, f in seq}    # each stance's flattest frame: its reference
    ext, gap = (TOE, TOE_GAP) if up else (HEEL, HEEL_GAP)                   # the foot's end toward the higher riser
    land_min = LANDING_IN - SOLE_X if up else LANDING_IN + SOLE_X          # landing ankle past the edge, at least
    axs = [pos[mid[(a, f)], f, 0] for a, e, f in seq]                        # ankle x of every stance, climbing order
    x0 = max(x for x, k in zip(axs, lv) if k == 0) + ext + FLOOR_GAP          # first riser: FLOOR_GAP past the nearest floor foot
    x_end = max(x0 + (n - 1) * tread + 1.0, float(sole[..., 0].max()) + 0.6)
    course = Flight(x0, rise, tread, n, width, x_end)
    head = 0.0 if up else math.pi
    offs, turns, level, tops = [{}, {}], [{}, {}], {}, [{}, {}]
    dx_land = course.riser(n - 1) + land_min - min(x for x, k in zip(axs, lv) if k == n)    # the landing stances move as one
    for (a, e, f), k, ax in zip(seq, lv, axs):
        m_ = mid[(a, f)]
        yaw = math.atan2(rot[m_, f, 1, 0], rot[m_, f, 0, 0])
        tn = (head - yaw + math.pi) % (2 * math.pi) - math.pi
        dx = 0.0 if k == 0 else dx_land if k == n else course.riser(k) - gap - ext - ax
        if 1 <= k < n and abs(tn) > MAX_TURN:
            return tag(n), None, "a tread foot more than %.2f rad off the stairs' direction (the walk turns)" % MAX_TURN
        # the stance's rotation: at its reference frame the sole lies flat (captured feet stand a few degrees tilted), and on a
        # tread it points straight along the stairs; the same rotation is applied through the whole stance
        fix = Rot.from_euler("z", yaw + (tn if 1 <= k < n else 0.0)) * Rot.from_matrix(rot[m_, f]).inv()
        s_ = fix.apply(KIN.sole_local[f] @ rot[m_, f].T)[:, :2] + pos[m_, f, :2] + [dx, 0.0]    # where the sole then lands
        top = float(np.median(course.height(s_)))
        offs[f][a] = np.array([dx, 0.0, top + ANKLE_H - pos[m_, f, 2]])
        turns[f][a] = fix.as_rotvec(); level[(a, f)] = k; tops[f][a] = top
    O = [[offs[f][a] for a, _ in runs[f]] for f in range(2)]; TN = [[turns[f][a] for a, _ in runs[f]] for f in range(2)]
    out, pmiss, bmiss, stance = SF.apply_offsets(q, pos, rot, runs, O, TN, course, KIN, seed=A.seed, tops=[[tops[f][a] for a, _ in runs[f]] for f in range(2)])
    # ---- acceptance
    name_ = tag(n)
    info = dict(source=name, direction=direction, risers=n, rise=rise, tread=tread, width=width, walls=walls, stances=len(seq),
                max_shift_cm=round(100 * max(abs(o[0]) for f in range(2) for o in O[f]), 1),
                ik_stance_cm=round(100 * float(bmiss[stance].max()), 1), ik_any_cm=round(100 * float(bmiss.max()), 1),
                heel_lift_cm=round(100 * float(pmiss[stance].max()), 1))
    def no(why): return name_, None, dict(info, reason=why)
    if bmiss[stance].max() > IK_STANCE:
        t = int(np.argmax(np.where(stance, bmiss, 0).max(1))); f = int(np.argmax(np.where(stance, bmiss, 0)[t]))
        lg = out[t, KIN.leg_adr[f]]; at = [SF.LEG_JOINTS[i] for i in range(6) if min(lg[i] - KIN.leg_lim[f][i, 0], KIN.leg_lim[f][i, 1] - lg[i]) < 1e-3]
        info["ik_worst"] = dict(t=round(t / SF.FPS, 2), foot=SF.SIDES[f], miss_cm=round(100 * float(bmiss[t, f]), 1), joints_at_limit=at)
        return no("a stance target not reached (IK miss over %.0f cm)" % (100 * IK_STANCE))
    if bmiss.max() > IK_ANY: return no("a swing target not reached (IK miss over %.0f cm)" % (100 * IK_ANY))
    if pmiss[stance].max() > MAX_HEEL: return no("a stance foot tilted more than %.0f cm off its target (heel lift)" % (100 * MAX_HEEL))
    p2, r2, s2 = KIN.feet(out); c2 = s2.mean(2)
    on_all = []
    for a, e, f in seq:
        k = level[(a, f)]; c = c2[mid[(a, f)], f]
        if int(course.level(c[:2])[0]) != k: return no("a stance not over its own level")
        if abs(c[1]) > width / 2 - SIDE_IN + 0.01: return no("a stance within %.0f cm of the flight's side" % (100 * SIDE_IN))
        if k >= 1 and (c[0] - course.riser(k - 1) < EDGE_IN or (k < n and course.riser(k) - c[0] < EDGE_IN)):
            return no("a stance's sole centre within %.0f cm of a tread edge" % (100 * EDGE_IN))
        g = (np.abs(s2[a:e, f, :, 2] - SF.ground(course, s2[a:e, f])) < 0.015)[:, FLAT]     # (frames, bottom spheres) on the surface
        on = float(np.median(g.mean(1))); on_all.append(on)
        if on < MIN_ON: return no("a stance with under %.0f %% of the sole on its %s" % (100 * MIN_ON, "tread" if k else "floor"))
    tips = np.stack([p2 + np.einsum("tfij,j->tfi", r2, [x, 0.0, KIN.sole_local[0][:, 2].mean() - KIN.sole_r + 0.01]) for x in (TOE, -HEEL)], 2)
    foot = np.concatenate([s2, tips], 2)                                                     # (T, 2, 14, 3)
    pen = SF.ground(course, foot) - foot[..., 2]
    info["deepest_cm"] = round(100 * float(pen.max()), 1)
    if pen.max() > MAX_PEN:
        t = int(np.argmax(pen.max((1, 2)))); return no("a foot inside a step (%s, over %.1f cm)" % ("stance" if stance[t, int(np.argmax(pen[t].max(1)))] else "swing", 100 * MAX_PEN))
    sh = KIN.shins(out)[:, :, :-1]                                                           # knee to just above the ankle
    hmax = np.max([SF.ground(course, sh + [dx_, 0.0, 0.0]) for dx_ in (-SF.SHIN_R, 0.0, SF.SHIN_R)], 0)
    if ((sh[..., 2] < hmax) | (sh[..., 2] - SF.SHIN_R < SF.ground(course, sh))).any(): return no("a shin inside a step")
    swing = ~stance
    info["swing_clear_min_cm"] = round(100 * float(-pen[:, :, :12].max(2)[swing].max()), 1) if swing.any() else 0.0
    d2 = out[:, 7:]
    lim = (d2 < KIN.range[:, 0] - 1e-4) | (d2 > KIN.range[:, 1] + 1e-4)
    if lim.any(): return no("a joint outside its limits (%s)" % KIN.names[int(np.argmax(lim.any(0)))])
    info["max_abs_hip_yaw"] = round(float(np.abs(d2[:, HIP_YAW]).max()), 2)
    if info["max_abs_hip_yaw"] > YAW_MAX: return no("hip yaw over %.1f rad" % YAW_MAX)
    info["max_joint_speed"] = round(float(np.abs(np.diff(d2, axis=0)).max() * SF.FPS), 1)
    if info["max_joint_speed"] > MAX_JVEL:
        v_ = np.abs(np.diff(d2, axis=0)); t = int(np.argmax(v_.max(1))); j_ = int(np.argmax(v_[t]))
        info["fastest"] = dict(joint=KIN.names[j_], t=round(t / SF.FPS, 2), stance=stance[t].astype(int).tolist(), source_speed=round(float(np.abs(np.diff(dof, axis=0))[min(t, T - 2), j_] * SF.FPS), 1))
        return no("a joint faster than %.0f rad/s" % MAX_JVEL)
    side = {"left": (1,), "right": (-1,), "both": (1, -1)}.get(walls, ())
    if side:                                                                 # a wall an arm comes within 8 cm of is left out
        B = KIN.bodies(out, ARM_BODIES)[..., 1]
        keep = [sgn for sgn in side if (sgn * B).max() <= width / 2 - 0.08]
        walls = {(1,): "left", (-1,): "right", (1, -1): "both"}.get(tuple(keep), "none")
        info["walls"] = walls; name_ = tag(n)
    info.update(sole_on_tread_mean=round(float(np.mean(on_all)), 2), sole_on_tread_min=round(float(np.min(on_all)), 2),
                root_rise_m=round(float(out[-1, 2] - out[0, 2]), 3))
    res = dict(clip)
    res.update(root_trans_offset=out[:, :3].astype(np.float32), root_rot=out[:, [4, 5, 6, 3]].astype(np.float32), dof=out[:, 7:].astype(np.float32), fps=SF.FPS)
    return name_, (res, course.boxes(walls)), info


def init():
    global KIN, ARM_I, HIP_YAW, ARM_BODIES, FLAT, ANKLE_H
    KIN = SF.Kin()
    ARM_I = [KIN.names.index(j) for j in ARMS]
    ANKLE_H = float(KIN.sole_r - KIN.sole_local[0][:, 2].min())                      # ankle above the ground, foot flat
    FLAT = KIN.sole_local[0][:, 2] < KIN.sole_local[0][:, 2].min() + 0.005            # the sole's bottom spheres (not the toe cap)
    HIP_YAW = [i for i, nm in enumerate(KIN.names) if "hip_yaw" in nm]
    ARM_BODIES = [b for b in range(KIN.m.nbody) if any(k in KIN.m.body(b).name for k in ("elbow", "wrist"))]


SRC = joblib.load(A.src)
names = [k for k in SRC if re.search(A.names, k)]
if A.limit: names = names[:A.limit]
init()
clean = np.concatenate([np.asarray(SRC[k]["dof"])[:, ARM_I] for k in names])
ARM_LO, ARM_HI = np.percentile(clean, 1, axis=0) - 0.2, np.percentile(clean, 99, axis=0) + 0.2

if __name__ == "__main__":
    jobs = [(k, d, j) for k in names for d in A.dirs.split(",") for j in range(A.k)]
    clips, props = {}, {}
    rep = dict(source=A.src, seed=A.seed, rise=list(A.rise), tread=list(A.tread), candidates=len(jobs), accepted=[], rejected={})
    with Pool(A.jobs, initializer=init) as pool:                           # fork: the workers share SRC and the arm range
        for nm, res, info in pool.imap_unordered(fit_one, jobs):
            if res is None:
                key = nm
                while key in rep["rejected"]: key += "+"
                rep["rejected"][key] = info; why = info["reason"] if isinstance(info, dict) else info
                print("no   %-78s %s %s" % (nm[:78], why, info.get("ik_worst", info.get("fastest", "")) if isinstance(info, dict) else ""), flush=True); continue
            if nm in clips: continue                                         # the same flight drawn twice
            clips[nm], props[nm] = res; rep["accepted"].append(dict(name=nm, **info))
            print("ok   %-78s on tread %.2f, deepest %.1f cm, ik %.1f cm, shift %.0f cm" % (nm[:78], info["sole_on_tread_mean"], info["deepest_cm"], info["ik_stance_cm"], info["max_shift_cm"]), flush=True)
    why = {}
    for v in rep["rejected"].values():
        k = v["reason"] if isinstance(v, dict) else v; why[k] = why.get(k, 0) + 1
    rep["reject_reasons"] = dict(sorted(why.items(), key=lambda e: -e[1]))
    joblib.dump(clips, A.out + ".pkl"); json.dump(props, open(A.out + "_props.json", "w")); json.dump(rep, open(A.out + "_report.json", "w"), indent=1)
    print("accepted %d of %d; rejected by reason: %s" % (len(clips), len(jobs), rep["reject_reasons"]))
