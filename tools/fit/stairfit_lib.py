"""Foot-offset fitter: move each foot plant of a motion onto a new target and solve the motion around it.

The core of our own stair-fitting pipeline (the loco-manip-apparatus code), ported to this repo and reworked for flat walks,
so that the stair generator depends on nothing outside this repo but the X2 model. It reads no motion files: it takes a
qpos array (T, 38: root xyz, root quaternion wxyz, 31 joints in X2 MJCF order), the plants of each foot and a `course`
object with `height(xy) -> (N,)` (terrain height under points (N, 2)).

apply_offsets: per plant an offset (xyz) and a rotation (rotation vector), held through the plant and eased between
plants along the swing's own progress. Then, after TCRS (Perceptive BFM, arXiv 2606.08059, Sec. 3.2):
  plants   the lowest sole point of a planted foot is kept on its surface in every frame (ground_plants)
  root     the motion's own position + the mean of the two feet's offsets (eased, so the root moves with a foot while it
           swings), smoothed over ROOT_SMOOTH frames; its height at most a straight leg's reach (less LEG_SLACK) from
           every supporting ankle, or from the toe for a trailing foot in double support (it may rise onto its toe)
  swings   a swing far higher than it needs to be is lowered (trim_swings); then a displacement of each swing from its
           eased path is optimised by sampling (MPPI): stay near the path, smooth, CLEAR over the ground under every sole
           point, an edge buffer over a rising edge ahead of the foot (a stair nose)
  legs     multi-point IK: every sole sphere of both feet is a target, the toe tip at full weight and the others at
           W_HEEL of it (so a heel lifts where the flat foot is out of reach), swing feet at W_SWING; legs + root height
           by damped least squares with the joints at a limit left out of the step; the root height it chose is eased
           and the legs are solved again with the root fixed. Each frame is solved from the previous frame's legs and
           from the motion's own, the cheaper kept
  repair   a swing whose solved sole or shin passes closer than the clearance over the terrain is lifted by the shortfall
           (at most MAX_LIFT per pass) and the legs solved again, up to CLEAR_PASSES
Arms, waist, head and the root's orientation stay as in the motion.
"""
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

RD = os.environ.get("PA_ROBOT_DIR", os.path.expanduser("~/Projects/gwbc-x2/gear_sonic/data/assets/robot_description"))
FPS = 50
SIDES = ("left", "right")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ROOT_SMOOTH = 9                                    # frames: window of the root offset's moving average
LIFT_EDGE = 0.2                                    # share of a swing over which a clearance lift rises (and falls)
CLEAR_PASSES, IK_ITERS = 3, 40                     # clearance passes (each re-solves the legs), IK iterations at most
MAX_LIFT = 0.08                                    # m: most a clearance pass lifts a swing
SINK_TOL, SINK_EASE = 0.005, 6                     # m a sole may sink before it is raised; frames the raise eases over
SWING_KNOTS, MPPI_SAMPLES, MPPI_ITERS, MPPI_SIGMA = 6, 128, 8, 0.03
W_REF, W_SMOOTH, W_CLEAR, W_EDGE = 1.0, 4.0, 400.0, 100.0
# edge buffer: where terrain within EDGE_R ahead of the sole rises more than EDGE_STEP over the ground under it, the sole
# passes EDGE_CLEAR * (1 - rise / RISE_FULL) * min(1, stride / STRIDE_FULL), at least EDGE_MIN, over that highest point
EDGE_R, EDGE_CLEAR, EDGE_STEP = 0.08, 0.06, 0.02   # m
RISE_FULL, STRIDE_FULL, EDGE_MIN = 0.25, 0.40, 0.02
W_STANCE, W_SWING, W_ROOT, IK_DAMP = 1.0, 0.5, 0.4, 1e-4
# heel relief: only the sole point at the toe tip (ankle-frame x = BALL_X) carries the full weight; the others weigh W_HEEL
# of it. Where the flat foot is reachable nothing changes (all points are met exactly); where it is not (the trailing foot
# of a stair step: its ankle at the pitch limit going down, its leg straight going up) the rigid foot pivots about its toe
# and the heel lifts, as a person's does, instead of the IK dragging the root off its height
W_HEEL, W_HEEL_SWING, BALL_X = 0.1, 0.3, 0.139     # the other points' share of the weight, in stance / in swing
W_CONT = 0.01                                      # per rad: a solution far from the previous frame's legs costs this
CAP_EASE = 6                                       # frames
LEG_SLACK = 0.02                                   # m: a supporting leg stays this much short of its full reach (a straight
#                                                    knee snaps open and shut)
SHIN_R, SHIN_PTS = 0.045, 6
SWING_TRIM, TRIM_KEEP = 0.7, 0.05                  # share, m (trim_swings)
CLEAR = 0.03                                       # m: least swing clearance above the terrain under the sole


class Kin:
    """The X2 model and its foot geometry (sole = the 12 contact spheres under each ankle roll link)."""

    def __init__(self):
        spec = mujoco.MjSpec.from_file(os.path.join(RD, "mjcf", "x2_ultra.xml"))
        spec.meshdir = os.path.join(RD, "urdf", "x2_ultra", "meshes")
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        assert m.nq == 38, "expected the 31-joint X2 with a free root"
        self.names = [m.joint(j).name for j in range(1, m.njnt)]
        self.range = m.jnt_range[1:].copy()
        self.ankle = [m.body("%s_ankle_roll_link" % s).id for s in SIDES]
        self.knee = [m.body("%s_knee_link" % s).id for s in SIDES]
        self.shin_end = [m.body("%s_ankle_pitch_link" % s).id for s in SIDES]
        self.sole = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == self.ankle[f]
                      and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for f in range(2)]
        self.sole_local = [m.geom_pos[self.sole[f]].copy() for f in range(2)]     # sphere centres, ankle frame
        self.sole_r = float(m.geom_size[self.sole[0][0], 0])
        self.ball = np.abs(self.sole_local[0][:, 0] - BALL_X) < 0.005              # the sole point at the toe tip
        legs = [[m.joint("%s_%s_joint" % (s, j)).id for j in LEG_JOINTS] for s in SIDES]
        self.leg_dof = [[int(m.jnt_dofadr[j]) for j in js] for js in legs]
        self.leg_adr = [[int(m.jnt_qposadr[j]) for j in js] for js in legs]
        self.leg_lim = [m.jnt_range[js] for js in legs]
        self.legs_q = np.array(self.leg_adr[0] + self.leg_adr[1])                 # qpos addresses of the 12 leg joints
        # hip centres in the root frame and the straight leg's length, hip to ankle (zero pose: legs straight)
        self.d.qpos[:] = 0; self.d.qpos[3] = 1
        mujoco.mj_kinematics(m, self.d)
        hip = [m.body("%s_hip_pitch_link" % s).id for s in SIDES]
        self.hip_local = [self.d.xpos[hip[f]] - self.d.xpos[1] for f in range(2)]
        self.leg_len = float(np.mean([np.linalg.norm(self.d.xpos[hip[f]] - self.d.xpos[self.ankle[f]]) for f in range(2)]))
        # the same to the toe tip, the foot pointed as far as the ankle goes: the reach of a leg that stands on its toe
        toe = self.sole[0][int(np.argmax(self.ball))]
        reach = []
        for lim in self.leg_lim[0][4]:
            self.d.qpos[self.leg_adr[0][4]] = lim
            mujoco.mj_kinematics(m, self.d)
            reach.append(float(np.linalg.norm(self.d.xpos[hip[0]] - self.d.geom_xpos[toe])))
        self.toe_len = max(reach)

    def shins(self, q):
        """Shin centreline points (T, 2, SHIN_PTS, 3), knee to ankle."""
        u = np.linspace(0, 1, SHIN_PTS)[:, None]
        out = np.zeros((len(q), 2, SHIN_PTS, 3))
        for t in range(len(q)):
            self.d.qpos[:] = q[t]
            mujoco.mj_kinematics(self.m, self.d)
            for f in range(2):
                out[t, f] = (1 - u) * self.d.xpos[self.knee[f]] + u * self.d.xpos[self.shin_end[f]]
        return out

    def bodies(self, q, ids):
        """World positions (T, len(ids), 3) of bodies."""
        out = np.zeros((len(q), len(ids), 3))
        for t in range(len(q)):
            self.d.qpos[:] = q[t]
            mujoco.mj_kinematics(self.m, self.d)
            out[t] = self.d.xpos[ids]
        return out

    def sole_at(self, pos, rot, f):
        """Sole sphere bottoms (T, 12, 3) of foot f for ankle poses pos (T, 3), rot (T, 3, 3)."""
        return pos[:, None] + np.einsum("tij,pj->tpi", rot, self.sole_local[f]) - [0.0, 0.0, self.sole_r]

    def feet(self, q):
        """Per frame and foot: ankle position (T, 2, 3), ankle rotation (T, 2, 3, 3), sole sphere bottoms (T, 2, 12, 3)."""
        T = len(q)
        pos, rot = np.zeros((T, 2, 3)), np.zeros((T, 2, 3, 3))
        sole = np.zeros((T, 2, len(self.sole[0]), 3))
        for t in range(T):
            self.d.qpos[:] = q[t]
            mujoco.mj_kinematics(self.m, self.d)
            for f in range(2):
                pos[t, f] = self.d.xpos[self.ankle[f]]
                rot[t, f] = self.d.xmat[self.ankle[f]].reshape(3, 3)
                sole[t, f] = self.d.geom_xpos[self.sole[f]] - [0, 0, self.sole_r]
        return pos, rot, sole


def _runs(mask):
    out, t = [], 0
    while t < len(mask):
        if mask[t]:
            u = t
            while u < len(mask) and mask[u]:
                u += 1
            out.append((t, u))
            t = u
        else:
            t += 1
    return out


def _box(x, n):
    """Moving average over n frames along axis 0 (edges held)."""
    pad = np.pad(x, ((n // 2, n - 1 - n // 2),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(pad[..., i], np.ones(n) / n, "valid") for i in range(x.shape[-1])], -1) if x.ndim > 1 else np.convolve(pad, np.ones(n) / n, "valid")


def _smooth(x):
    return x * x * (3 - 2 * x)


def offset_curve(T, runs, offs, path=None):
    """(T, 3): offs[i] held over runs[i], eased between consecutive runs, held before the first / after the last. The ease
    follows the swing's own progress along path (T, 3) (the foot's captured positions: share of the swing's horizontal
    distance covered), so a foot whose step is shortened never moves backwards while its swing is still slow; a swing
    that goes nowhere (under 5 cm), or no path, is eased over time (smoothstep)."""
    o = np.zeros((T, 3))
    o[:runs[0][0]] = offs[0]
    for i, (a, e) in enumerate(runs):
        o[a:e] = offs[i]
        if i + 1 < len(runs):
            a1 = runs[i + 1][0]
            s = _smooth(np.linspace(0, 1, a1 - e + 2)[1:-1])
            if path is not None and a1 > e:
                d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[e - 1:a1 + 1, :2], axis=0), axis=1))]
                if d[-1] > 0.05:
                    s = d[1:-1] / d[-1]
            o[e:a1] = offs[i] + s[:, None] * (offs[i + 1] - offs[i])
    o[runs[-1][1]:] = offs[-1]
    return o


def lift_profile(n):
    """(n,) 0..1..0 over a swing of n frames: up over the first LIFT_EDGE of it, held, down over the last."""
    s = np.linspace(0, 1, n + 2)[1:-1]
    return _smooth(np.clip(np.minimum(s, 1 - s) / LIFT_EDGE, 0, 1))


def turn(q, yaw, pivot):
    """The motion q (T, 38) turned by yaw about the vertical through pivot (2,)."""
    R = Rot.from_euler("z", yaw)
    q = q.copy()
    q[:, :2] = R.apply(np.c_[q[:, :2] - pivot, np.zeros(len(q))])[:, :2] + pivot
    q[:, 3:7] = (R * Rot.from_quat(q[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
    return q


def ground(course, pts):
    """Terrain height under points (..., 3)."""
    return course.height(pts[..., :2].reshape(-1, 2)).reshape(pts.shape[:-1])


def _near_max(course, pts, heading):
    """(N,) highest ground within EDGE_R ahead of each point (heading +-45 deg: the edges a toe can catch)."""
    hmax = ground(course, pts)
    for a in heading + np.radians([-45.0, -22.5, 0.0, 22.5, 45.0]):
        for r in (0.5 * EDGE_R, EDGE_R):
            hmax = np.maximum(hmax, ground(course, pts + [r * np.cos(a), r * np.sin(a), 0.0]))
    return hmax


def _edge_buffer(rise, stride):
    return np.maximum(EDGE_CLEAR * np.clip(1 - rise / RISE_FULL, 0, 1) * min(1.0, stride / STRIDE_FULL), EDGE_MIN)


def _required_z(course, pts, stride, heading):
    """(...) least sole height at points (..., 3) of a swing: CLEAR over the ground, or the edge buffer over a sharp
    rising edge ahead."""
    flat = pts.reshape(-1, 3)
    h, hmax = ground(course, flat), _near_max(course, flat, heading)
    top = hmax + _edge_buffer(hmax - h, stride)
    return np.where(hmax - h > EDGE_STEP, np.maximum(h + CLEAR, top), h + CLEAR).reshape(pts.shape[:-1])


def _swing_cost(D, path, rot, local, r, course, t_knot):
    """MPPI cost of knot displacements D (N, K, 3) for a swing whose eased ankle path is path (L, 3)."""
    N = D.shape[0]
    L = len(path)
    tt = np.linspace(0, 1, L)
    knots_t = np.concatenate([[0.0], t_knot, [1.0]])
    Dz = np.concatenate([np.zeros((N, 1, 3)), D, np.zeros((N, 1, 3))], 1)          # endpoints fixed
    disp = np.stack([np.stack([np.interp(tt, knots_t, Dz[n, :, i]) for i in range(3)], -1) for n in range(N)])
    pts = (path[None, :, None] + disp[:, :, None] + np.einsum("lij,pj->lpi", rot, local)[None]
           - np.array([0.0, 0.0, r]))                                              # (N, L, P, 3) sole bottoms
    flat = pts.reshape(-1, 3)
    h = ground(course, flat).reshape(pts.shape[:3])
    d = path[-1, :2] - path[0, :2]
    stride, heading = float(np.linalg.norm(d)), float(np.arctan2(d[1], d[0]))
    hmax = _near_max(course, flat, heading).reshape(pts.shape[:3])
    clr = np.maximum(h + CLEAR - pts[..., 2], 0.0) ** 2
    edge = np.where(hmax - h > EDGE_STEP, np.maximum(hmax + _edge_buffer(hmax - h, stride) - pts[..., 2], 0.0) ** 2, 0.0)
    ramp = np.minimum(tt, 1 - tt)[None, :, None] * 2                               # no clearance demand at the ends
    smooth = (np.diff(Dz, 2, axis=1) ** 2).sum((1, 2))
    return (W_REF * (D ** 2).sum((1, 2)) + W_SMOOTH * smooth
            + W_CLEAR * (clr * ramp).sum((1, 2)) + W_EDGE * (edge * ramp).sum((1, 2)))


def optimize_swings(pos, rot, o, runs, course, kin, rng):
    """Adds each swing's optimised displacement to o in place."""
    t_knot = np.linspace(0, 1, SWING_KNOTS + 2)[1:-1]
    knots_t = np.concatenate([[0.0], t_knot, [1.0]])
    for f in range(2):
        local = kin.sole_local[f]
        for (_, e0), (a1, _) in zip(runs[f], runs[f][1:]):
            if a1 - e0 < 4:
                continue
            path, R = pos[e0:a1, f] + o[e0:a1, f], rot[e0:a1, f]
            mean = np.zeros((SWING_KNOTS, 3))
            best, best_c = mean, _swing_cost(mean[None], path, R, local, kin.sole_r, course, t_knot)[0]
            for _ in range(MPPI_ITERS):
                D = mean[None] + MPPI_SIGMA * rng.standard_normal((MPPI_SAMPLES, SWING_KNOTS, 3))
                c = _swing_cost(D, path, R, local, kin.sole_r, course, t_knot)
                if c.min() < best_c:
                    best, best_c = D[c.argmin()], c.min()
                lam = max(1e-9, 0.1 * (c.mean() - c.min()))
                w = np.exp(-(c - c.min()) / lam)
                mean = (w[:, None, None] * D).sum(0) / w.sum()
            tt = np.linspace(0, 1, a1 - e0)
            Dz = np.concatenate([np.zeros((1, 3)), best, np.zeros((1, 3))])
            o[e0:a1, f] += np.stack([np.interp(tt, knots_t, Dz[:, i]) for i in range(3)], -1)


def root_height(q, xy, pos, rot, o, runs, kin, follow=True, toe_reach=True):
    """(T,) root height: the motion's own, raised by the mean of the two feet's height offsets (held through a plant,
    eased through a swing: stepping up, the root is half a riser up when the leading foot lands and the trailing leg pushes
    it the rest; stepping down the same in reverse), then lowered wherever that is beyond a supporting leg's reach (on its
    toe) from the root's new position xy (T, 2)."""
    T = len(q)
    z = q[:, 2] + (_box(o[:, :, 2].mean(1), ROOT_SMOOTH) if follow else 0.0)      # follow=False: the caller placed the root
    cap = np.full(T, np.inf)
    since = np.full((T, 2), -1)                    # the frame each foot's current plant began (-1: swinging)
    for f in range(2):
        for a, e in runs[f]:
            since[a:e, f] = a
    for f in range(2):
        for a, e in runs[f]:
            # the hip at most a straight leg (less LEG_SLACK) from this ankle; while the other foot has planted after this
            # one (double support, this foot trailing: it is pushing off and may rise onto its toe) from this toe instead,
            # by the reach of a straight leg on its toe
            h = Rot.from_quat(q[a:e][:, [4, 5, 6, 3]]).apply(kin.hip_local[f])
            ank = pos[a:e, f] + o[a:e, f]
            toe = kin.sole_at(ank, rot[a:e, f], f)[:, kin.ball].mean(1)
            trailing = (since[a:e, 1 - f] > a) & toe_reach                    # toe_reach=False: every supporting leg reaches its ankle
            p_ = np.where(trailing[:, None], toe, ank)
            reach = np.where(trailing, kin.toe_len, kin.leg_len) - LEG_SLACK
            dd = np.linalg.norm(p_[:, :2] - xy[a:e] - h[:, :2], axis=1)
            cap[a:e] = np.minimum(cap[a:e], p_[:, 2] - h[:, 2] + np.sqrt(np.maximum(reach ** 2 - dd ** 2, 0.0)))
    # lowered by the excess, widened by CAP_EASE frames and smoothed over the same window, so the lowering is at least what
    # each frame needs
    red = np.pad(np.maximum(z - cap, 0.0), CAP_EASE, mode="edge")
    red = np.max([np.roll(red, s) for s in range(-CAP_EASE, CAP_EASE + 1)], 0)
    k2 = np.ones(2 * CAP_EASE + 1) / (2 * CAP_EASE + 1)
    return z - np.convolve(np.pad(red, CAP_EASE, mode="edge"), k2, "valid")[CAP_EASE:-CAP_EASE]


class MultiPointIK:
    """Sole points of both feet as targets; legs (+ root height) solved by damped least squares."""

    def __init__(self, kin):
        self.k = kin
        self.d = mujoco.MjData(kin.m)
        self.cols = [2] + kin.leg_dof[0] + kin.leg_dof[1]

    def solve(self, q, pos, rot, w, root=True, iters=IK_ITERS):
        """q (38,) with the root and upper body set; pos / rot the ankle targets (2, 3) / (2, 3, 3); w (2, P) the weight
        of each sole point. root: root height free (pulled to q's). Returns q, sole-point miss (2,), toe-point miss (2,)."""
        k, d = self.k, self.d
        m = k.m
        d.qpos[:] = q
        root0 = q[2]
        cols = self.cols if root else self.cols[1:]
        tgt = [pos[f] + k.sole_local[f] @ rot[f].T for f in range(2)]                  # (P, 3) sole sphere centres
        jp = np.zeros((3, m.nv))
        n0 = 1 if root else 0
        lim = np.vstack(k.leg_lim)
        adr = np.array(k.leg_adr[0] + k.leg_adr[1])
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            E, J = [], []
            for f in range(2):
                for g, t, wp in zip(k.sole[f], tgt[f], w[f]):
                    mujoco.mj_jacGeom(m, d, jp, None, g)
                    E.append(wp * (t - d.geom_xpos[g]))
                    J.append(wp * jp[:, cols])
            if root:
                E.append(W_ROOT * np.array([root0 - d.qpos[2]]))
                J.append(W_ROOT * np.eye(1, len(cols)))
            E, J = np.concatenate(E), np.vstack(J)
            # a joint at a limit whose step pushes further out is left out of this step, so the other joints take over
            # (clipping alone stalls against the limit: a descent's stance ankle)
            free = np.ones(len(cols), bool)
            cur = d.qpos[adr]
            for _ in range(4):
                Jf = J[:, free]
                dq = np.zeros(len(cols))
                dq[free] = np.linalg.solve(Jf.T @ Jf + IK_DAMP * np.eye(int(free.sum())), Jf.T @ E)
                out_ = ((cur <= lim[:, 0] + 1e-9) & (dq[n0:] < 0)) | ((cur >= lim[:, 1] - 1e-9) & (dq[n0:] > 0))
                if not out_.any():
                    break
                free[n0:] &= ~out_
            dq *= min(1.0, 0.3 / max(float(np.abs(dq).max()), 1e-9))                   # at most 0.3 rad (m) a step
            if root:
                d.qpos[2] += dq[0]
            d.qpos[adr] = np.clip(cur + dq[n0:], lim[:, 0], lim[:, 1])
            if np.abs(dq).max() < 1e-5:                                                # converged
                break
        mujoco.mj_kinematics(m, d)
        e = [np.linalg.norm(tgt[f] - d.geom_xpos[k.sole[f]], axis=1) for f in range(2)]
        b = [np.linalg.norm((tgt[f] - d.geom_xpos[k.sole[f]])[k.ball].mean(0)) for f in range(2)]   # the toe point
        return d.qpos.copy(), np.array([e[f].max() for f in range(2)]), np.array(b)


def _ease_root(base, solved):
    """The root height the IK chose, eased over ROOT_SMOOTH: lowering (a leg short of reach) and raising (a leg folded
    past the knee) each first widened by half the window, so the smoothed change is at least what each frame needed."""
    h = ROOT_SMOOTH // 2
    raw = solved[:, 2] - base[:, 2]
    lo, hi = np.pad(np.minimum(raw, 0.0), h, mode="edge"), np.pad(np.maximum(raw, 0.0), h, mode="edge")
    dz = (np.min([lo[s:s + len(base)] for s in range(2 * h + 1)], 0)
          + np.max([hi[s:s + len(base)] for s in range(2 * h + 1)], 0))
    k = np.ones(ROOT_SMOOTH) / ROOT_SMOOTH
    out = base.copy()
    out[:, 2] += np.convolve(np.pad(dz, (h, ROOT_SMOOTH - 1 - h), mode="edge"), k, "valid")
    return out


def ground_plants(pos, rot, o, runs, tops, kin):
    """Adds to o (T, 2, 3) what keeps each plant's lowest sole point on its surface in every frame (tops[f][i] the height
    under plant i of foot f): a captured stance foot drifts up and down by a few cm, and rolls onto its toe. Eased between
    plants like the offsets themselves."""
    T = len(pos)
    for f in range(2):
        c = np.zeros(T)
        for (a, e), top in zip(runs[f], tops[f]):
            c[a:e] = top - kin.sole_at(pos[a:e, f] + o[a:e, f], rot[a:e, f], f)[..., 2].min(1)
        c[:runs[f][0][0]] = c[runs[f][0][0]]
        c[runs[f][-1][1]:] = c[runs[f][-1][1] - 1]
        for (_, e), (a1, _) in zip(runs[f], runs[f][1:]):
            sm = _smooth(np.linspace(0, 1, a1 - e + 2)[1:-1])
            c[e:a1] = c[e - 1] + sm * (c[a1] - c[e - 1])
        o[:, f, 2] += c


def pin_plants(pos, rot, o, runs, refs, kin):
    """Adds to o (T, 2, 3) what keeps each plant's toe point where it is at the plant's reference frame (refs[f][i]), in
    every frame of the plant: a captured stance foot slides (on stairs Pico lets it creep along the climb by tens of cm).
    The foot may still pivot about its toe (heel-off). Eased between plants like the offsets themselves."""
    T = len(pos)
    for f in range(2):
        bl = kin.sole_local[f][kin.ball].mean(0)
        ball = pos[:, f] + np.einsum("tij,j->ti", rot[:, f], bl)
        c = np.zeros((T, 2))
        for (a, e), m in zip(runs[f], refs[f]):
            c[a:e] = (ball[m] - ball[a:e])[:, :2]
        c[:runs[f][0][0]] = c[runs[f][0][0]]
        c[runs[f][-1][1]:] = c[runs[f][-1][1] - 1]
        for (_, e), (a1, _) in zip(runs[f], runs[f][1:]):
            sm = _smooth(np.linspace(0, 1, a1 - e + 2)[1:-1])[:, None]
            c[e:a1] = c[e - 1] + sm * (c[a1] - c[e - 1])
        o[:, f, :2] += c


def trim_swings(pos, rot, o, runs, course, kin):
    """Lowers a swing that passes far higher than it needs to (a walk's own high step on top of the rise to the next
    tread: the knee folds to its limit and snaps open at the landing): SWING_TRIM of what each frame has over TRIM_KEEP
    above the height the swing must keep (_required_z), smoothed, nothing at lift-off and landing."""
    for f in range(2):
        for (_, e0), (a1, _) in zip(runs[f], runs[f][1:]):
            if a1 - e0 < 6:
                continue
            sole = kin.sole_at(pos[e0:a1, f] + o[e0:a1, f], rot[e0:a1, f], f)
            d = (pos[a1 - 1, f] + o[a1 - 1, f] - pos[e0, f] - o[e0, f])[:2]
            exc = (sole[..., 2] - _required_z(course, sole, float(np.linalg.norm(d)), float(np.arctan2(d[1], d[0])))).min(1)
            low = SWING_TRIM * np.maximum(exc - TRIM_KEEP, 0.0)
            low = np.convolve(np.pad(low, 2, mode="edge"), np.ones(5) / 5, "valid")
            o[e0:a1, f, 2] -= np.minimum(low, np.maximum(exc - 0.6 * TRIM_KEEP, 0.0)) * lift_profile(a1 - e0)


def apply_offsets(q, pos, rot, runs, offs, turns, course, kin, seed=0, tops=None, pin=None, root_follow=True, swings=True, warm_own=True, toe_reach=True):
    """Move each foot plant by its offset, turn it by its rotation, and solve the motion around that (module doc).

    q (T, 38) the motion, pos / rot (T, 2, 3) / (T, 2, 3, 3) its ankle poses, runs[f] the plants of foot f, offs[f][i]
    (3,) the move of plant i, turns[f][i] (3,) its rotation (rotation vector, world frame, applied before the motion's
    ankle rotation). tops[f][i]: the surface height under plant i; given, the plant's lowest sole point is kept on it
    in every frame (ground_plants). pin[f][i]: plant i's reference frame; given, the plant's toe point is held where it is
    at that frame (pin_plants: for captured stances that slide). root_follow=False: the root's path in q is kept as given
    (the caller has placed it; only its height is lowered where a supporting leg cannot reach). swings=False: the swing
    paths in pos are kept as given (no trimming, no optimisation, no clearance repair: the caller has designed them).
    toe_reach=False: the root is kept within reach of every supporting ankle, the trailing foot's too (no standing on
    the toe with a straight knee, which snaps at lift-off). warm_own=False: each frame's legs are solved from the previous frame's only (for a motion whose own legs are not worth
    starting from: the solution then never jumps between the two starts). Returns (qpos (T, 38), sole-point miss (T, 2), toe-point miss (T, 2), stance mask (T, 2))."""
    T = len(q)
    o = np.stack([offset_curve(T, runs[f], offs[f], pos[:, f]) for f in range(2)], 1)      # (T, 2, 3)
    tv = np.stack([offset_curve(T, runs[f], turns[f], pos[:, f]) for f in range(2)], 1)    # (T, 2, 3)
    rot = np.einsum("tfij,tfjk->tfik", Rot.from_rotvec(tv.reshape(-1, 3)).as_matrix().reshape(T, 2, 3, 3), rot)
    base = q.copy()
    if root_follow:
        base[:, :2] += _box(o[:, :, :2].mean(1), ROOT_SMOOTH)                 # the root goes with the mean of the feet
    if pin is not None:
        pin_plants(pos, rot, o, runs, pin, kin)
    if tops is not None:
        ground_plants(pos, rot, o, runs, tops, kin)
    base[:, 2] = root_height(q, base[:, :2], pos, rot, o, runs, kin, follow=root_follow, toe_reach=toe_reach)
    if swings:
        trim_swings(pos, rot, o, runs, course, kin)
        optimize_swings(pos, rot, o, runs, course, kin, np.random.default_rng(seed))
    # no target sole below the terrain in any frame: raise by the depth, eased so the raise covers every frame that needs it
    win = np.hanning(2 * SINK_EASE + 3)[1:-1]
    win /= win.sum()
    for f in range(2):
        sole = kin.sole_at(pos[:, f] + o[:, f], rot[:, f], f)
        need = np.maximum(-(sole[..., 2] - ground(course, sole)).min(1) - SINK_TOL, 0.0)
        if need.any():
            need = np.max([np.roll(np.pad(need, SINK_EASE), s)[SINK_EASE:-SINK_EASE] for s in range(-SINK_EASE, SINK_EASE + 1)], 0)
            o[:, f, 2] += np.convolve(np.pad(need, SINK_EASE, mode="edge"), win, "valid")
    stance = np.zeros((T, 2), bool)
    for f in range(2):
        for a, e in runs[f]:
            stance[a:e, f] = True
    wts = np.where(stance[:, :, None], np.where(kin.ball, W_STANCE, W_STANCE * W_HEEL),
                   np.where(kin.ball, W_SWING, W_SWING * W_HEEL_SWING))                               # (T, 2, P)
    mp = MultiPointIK(kin)
    L = kin.legs_q

    def solve(ref, prev, t, root):
        """Legs warm-started from the previous frame's and from the motion's own; the lower cost kept (a warm start alone
        can stay in a crouch the free root sinks into)."""
        best = None
        for legs in ((prev[L], q[t, L]) if warm_own else (prev[L],)):
            x = ref[t].copy()
            x[L] = legs
            sol, m_, pm = mp.solve(x, pos[t] + o[t], rot[t], wts[t], root=root)
            c = float((wts[t].max(1) * pm).sum() + (W_ROOT * abs(sol[2] - base[t, 2]) if root else 0.0)
                      + 1e-3 * np.abs(sol[L] - q[t, L]).sum() + W_CONT * np.abs(sol[L] - prev[L]).sum())
            if best is None or c < best[0]:
                best = (c, sol, m_, pm)
        return best[1:]

    for _ in range(CLEAR_PASSES):
        free = base.copy()
        for t in range(T):
            free[t] = solve(base, free[t - 1] if t else base[t], t, True)[0]
        fixed = _ease_root(base, free)
        out, miss, pmiss = fixed.copy(), np.zeros((T, 2)), np.zeros((T, 2))
        for t in range(T):
            out[t], miss[t], pmiss[t] = solve(fixed, out[t - 1] if t else fixed[t], t, False)
        _, _, solved = kin.feet(out)
        shin = kin.shins(out) - [0.0, 0.0, SHIN_R]
        lifted = False
        for f in range(2 if swings else 0):
            for (_, e0), (a1, _) in zip(runs[f], runs[f][1:]):
                sp, sh = solved[e0:a1, f], shin[e0:a1, f]
                d = (pos[a1 - 1, f] + o[a1 - 1, f] - pos[e0, f] - o[e0, f])[:2]
                stride, heading = float(np.linalg.norm(d)), float(np.arctan2(d[1], d[0]))
                short = np.concatenate([_required_z(course, sp, stride, heading) - sp[..., 2],
                                        ground(course, sh) + CLEAR - sh[..., 2]], 1)
                ramp = np.minimum(np.linspace(0, 1, a1 - e0), np.linspace(1, 0, a1 - e0)) * 2   # ends land / lift off
                need = min(float((short * np.minimum(ramp * 4, 1.0)[:, None]).max()), MAX_LIFT)
                if need > 0.002:
                    o[e0:a1, f, 2] += need * lift_profile(a1 - e0)
                    lifted = True
        if not swings:                                   # designed swings: only what the solved feet still sink is repaired (a
            for f in range(2):                           # foot the leg cannot hold flat tips onto its toe and the toe dips in)
                need = np.maximum((ground(course, solved[:, f]) - solved[:, f, :, 2]).max(1) - SINK_TOL, 0.0)
                if need.max() > 0.002:
                    need = np.max([np.roll(np.pad(need, SINK_EASE), s_)[SINK_EASE:-SINK_EASE] for s_ in range(-SINK_EASE, SINK_EASE + 1)], 0)
                    o[:, f, 2] += np.convolve(np.pad(need, SINK_EASE, mode="edge"), win, "valid")
                    lifted = True
        if not lifted:
            break
    return out, miss, pmiss, stance
