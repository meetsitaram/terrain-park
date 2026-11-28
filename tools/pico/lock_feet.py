#!/usr/bin/env python
"""Pin resting feet in retargeted X2 takes and snap them to a stair inferred from the take. Pico body tracking lets a foot
that is standing still creep up/down (up to ~9 cm) and sideways during a stance.

- Stance: one foot is always planted (walking and climbing, no flight): every frame, a foot slower than PLANT_SPEED is
  planted, and when neither is, the slower one is. A plant ends where the foot strays more than LEVEL_GAP from its landing
  height (a slow step-up, not drift).
- Stair, without measurements: the takes given together are taken to be the same stairs (any part of them). One riser
  height is fitted to all their plants' landing heights (fit_rise; --rise gives it instead), and each take's plants are
  snapped to bottom + n * rise. --steps N|auto: instead, every take climbs the same whole flight of N steps.
- --run (a straight flight of known tread run): the motion's travel along the climb is scaled so the footholds are run
  apart, and every foot on a step is pinned with its sole centred on its tread along the climb (fit_run). Pico tends to overstate
  horizontal travel on stairs (~16% on the 2026-11-28 garage stairs).
- Each plant's foot is held flat (heading kept) at its snapped height and median position, and that leg's six joints are
  re-solved by IK, blended in/out over BLEND_S at landing and lift-off. In the second half of a stance a foot the leg
  can't reach flat is held by its toe and its heel comes up (heel-off). The root and upper body are left alone (they
  follow the headset, Pico's most reliable signal), except that the root height moves (smoothly, at most ROOT_DROP_MAX)
  where a pinned foot is still out of reach.
- With --run, swinging feet that would dip into the steps are lifted to clear them (lift_swing).

    python tools/pico/lock_feet.py OUT_DIR data/<session>/x2/pico_from_<time>.npz [...] [--rise M | --steps N|auto] [--run M]

Writes OUT_DIR/<same name>.npz (same keys; legs' q and root height changed; plus stance_t: (foot, start s, end s) per
plant, which render_takes.py builds its steps from, and with --run stair_fit: [ux, uy, s0, floor z, rise, run], the
flight the feet were pinned to: climb direction, step 1's riser along it, the floor (sole height on level 0)) and prints
the stance drift before -> after.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "capture"))

import mujoco
import numpy as np

from pico_mocap_lib.x2_ik import X2_XML

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
PLANT_SPEED = 0.2      # m/s horizontal: a slower foot is planted (smoothed over SMOOTH frames). Horizontal only: the
                       # drift of a resting foot is mostly vertical (it rises with the body), as fast as a slow swing
SMOOTH = 5
LEVEL_GAP = 0.06       # plant heights closer than this are the same level; a resting foot straying further is stepping
MIN_STEPS, MAX_STEPS = 2, 8   # step counts tried when fitting the stair (--steps auto)
RISE_RANGE = (0.07, 0.30)     # robot-scale riser heights tried when fitting the rise (m)
ROOT_SMOOTH_S = 0.2    # root height corrections are smoothed over this long
ROOT_PASSES = 3        # leg solve / root correction rounds
ROOT_DROP_MAX = 0.03   # m: the root is never moved more than this to reach a pinned foot (heel-off comes first)
SWING_CLEAR = 0.02     # m: swinging soles are kept this far above the steps (--run)
SWING_SMOOTH_S = 0.16  # a swing foot's lift is spread over this long
MISS_TOL = 0.005       # m: pinned-foot height misses smaller than this leave the root alone
RISER_CLEAR = 0.01     # m: a foot on the floor or landing is kept this far clear of the riser next to it (--run)
SETTLE_VZ = 0.1        # m/s: after such a step, the next plant starts once the foot moves up/down slower than this
PLANT_GAP_S = 0.08     # resting spells split by a shorter blip are one plant
PLANT_MIN_S = 0.15     # shorter spells are left as they are
BLEND_S = 0.06         # ramp the pin in / out over this long at each end of a plant
IK_ITERS = 30
IK_DAMP = 1e-3
ROT_WEIGHT = 0.3       # orientation error weight (m per rad) against position error


def set_pose(m, d, root_pos, root_quat, adr, q) -> None:
    d.qpos[0:3], d.qpos[3:7], d.qpos[adr] = root_pos, root_quat, q
    mujoco.mj_kinematics(m, d)


def foot_poses(m, d, k, adr, feet) -> tuple[np.ndarray, np.ndarray]:
    """(frames, 2, 3) positions and (frames, 2, 4) wxyz orientations of the ankle-roll bodies."""
    P, Q = [], []
    for i in range(len(k["t"])):
        set_pose(m, d, k["root_pos"][i], k["root_quat_wxyz"][i], adr, k["q"][i])
        P.append([d.xpos[b].copy() for b in feet])
        Q.append([d.xquat[b].copy() for b in feet])
    return np.array(P), np.array(Q)


def plants(pos: np.ndarray, fps: float) -> list[tuple[int, int, int]]:
    """(foot, first frame, end frame) of every stance; at least one foot is in stance on every frame."""
    v = np.r_[np.zeros((1, 2)), np.linalg.norm(np.diff(pos[..., :2], axis=0), axis=2) * fps]
    v = np.apply_along_axis(lambda x: np.convolve(x, np.ones(SMOOTH) / SMOOTH, mode="same"), 0, v)
    vz = np.r_[np.zeros((1, 2)), np.diff(pos[..., 2], axis=0) * fps]
    vz = np.apply_along_axis(lambda x: np.convolve(x, np.ones(SMOOTH) / SMOOTH, mode="same"), 0, vz)
    st = v < PLANT_SPEED
    none = ~st.any(1)
    st[none, np.argmin(v[none], axis=1)] = True
    out = []
    for f in range(2):
        idx = np.flatnonzero(st[:, f])
        if not len(idx):
            continue
        br = np.flatnonzero(np.diff(idx) > max(1, round(PLANT_GAP_S * fps)))
        for i, j in zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]] + 1):
            for a, b in split_on_rise(pos[:, f, 2], vz[:, f], int(i), int(j)):
                if (b - a) / fps >= PLANT_MIN_S:
                    out.append((f, a, b))
    return out


def split_on_rise(z: np.ndarray, vz: np.ndarray, i: int, j: int) -> list[tuple[int, int]]:
    """A foot that strays more than LEVEL_GAP up or down from where it landed is stepping, not resting (slow, short
    swings can pass the horizontal test): end the plant there and start the next once the foot settles again."""
    out = []
    while i < j:
        land = z[i]
        c = i
        while c < j and abs(z[c] - land) <= LEVEL_GAP:
            c += 1
        out.append((i, c))
        while c < j and abs(vz[c]) > SETTLE_VZ:
            c += 1
        i = c
    return out


def level_ends(z: np.ndarray) -> tuple[float, float]:
    """Robust bottom and top level of a take's landing heights (median of those within LEVEL_GAP of the extremes)."""
    return float(np.median(z[z < z.min() + LEVEL_GAP])), float(np.median(z[z > z.max() - LEVEL_GAP]))


def fit_steps(heights: list[np.ndarray]) -> int:
    """One step count for all takes (same stairs): each take's levels are bottom + n * (its total rise / N), and N is the
    count whose snapping residual is smallest against what evenly spaced but random heights would give (rise / sqrt 12),
    since a finer grid always fits closer."""
    best, score = 1, np.inf
    for n_steps in range(MIN_STEPS, MAX_STEPS + 1):
        res, rise = [], []
        for z in heights:
            lo, hi = level_ends(z)
            if hi - lo < LEVEL_GAP:
                continue
            r = (hi - lo) / n_steps
            res += list(z - lo - np.round((z - lo) / r) * r)
            rise.append(r)
        if not rise:
            return 0
        s_ = np.sqrt(np.mean(np.square(res))) / (np.mean(rise) / np.sqrt(12))
        if s_ < score:
            best, score = n_steps, s_
    return best


def snap(z: np.ndarray, n_steps: int) -> tuple[np.ndarray, float]:
    """Snap one take's landing heights to bottom + n * rise, n in 0..n_steps. Returns (snapped, rise)."""
    lo, hi = level_ends(z)
    if n_steps == 0 or hi - lo < LEVEL_GAP:
        return np.full_like(z, lo), 0.0
    r = (hi - lo) / n_steps
    return lo + np.clip(np.round((z - lo) / r), 0, n_steps) * r, r


def fit_rise(heights: list[np.ndarray]) -> float:
    """One riser height for all takes (same stairs, any part of them): the rise whose grid bottom + n * rise leaves the
    smallest snapping residual against what random heights would give on it (rise / sqrt 12). Half the true rise fits as
    closely but scores twice as badly, and twice it leaves every other step off, so the true one wins. 0 if all flat."""
    zs = [z - level_ends(z)[0] for z in heights if np.ptp(z) >= LEVEL_GAP]
    if not zs:
        return 0.0
    z = np.concatenate(zs)
    best, score = 0.0, np.inf
    for r in np.arange(RISE_RANGE[0], RISE_RANGE[1], 0.001):
        s_ = np.sqrt(np.mean(np.square(z - np.round(z / r) * r))) / (r / np.sqrt(12))
        if s_ < score:
            best, score = float(r), s_
    return best


def snap_rise(z: np.ndarray, rise: float) -> np.ndarray:
    """Snap one take's landing heights to bottom + n * rise."""
    lo = level_ends(z)[0]
    return z.copy() if rise <= 0 else lo + np.round((z - lo) / rise) * rise


def flat_heading(q: np.ndarray) -> np.ndarray:
    """wxyz quaternion with the same heading (yaw), level."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    yaw = np.arctan2(R[3], R[0])
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def mean_quat(q: np.ndarray) -> np.ndarray:
    q = q * np.sign(q @ q[0])[:, None]
    q = q.mean(0)
    return q / np.linalg.norm(q)


def slerp(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    if a @ b < 0:
        b = -b
    q = (1 - w) * a + w * b
    return q / np.linalg.norm(q)


def solve_leg(m, d, body: int, dofs: np.ndarray, qadr: np.ndarray, target_p, target_q, pivot=None) -> float:
    """Damped least squares on one leg's joints, root fixed; returns the final position error (m). pivot: a point in the
    foot's frame (the toe) to put at target_p instead of the ankle, with the foot free to pitch about it (heel-off)."""
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    lo, hi = m.jnt_range[[m.dof_jntid[v] for v in dofs]].T
    err_q = np.zeros(3)
    for _ in range(IK_ITERS):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.xmat[body].reshape(3, 3)
        pt = d.xpos[body] if pivot is None else d.xpos[body] + R @ pivot
        e_p = target_p - pt
        neg = np.zeros(4)
        mujoco.mju_negQuat(neg, d.xquat[body])
        dq = np.zeros(4)
        mujoco.mju_mulQuat(dq, target_q, neg)
        mujoco.mju_quat2Vel(err_q, dq, 1.0)
        if pivot is None:
            mujoco.mj_jacBody(m, d, jp, jr, body)
            Pr = np.eye(3)
        else:
            mujoco.mj_jac(m, d, jp, jr, pt, body)
            Pr = np.eye(3) - np.outer(R[:, 1], R[:, 1])      # leave rotation about the foot's lateral axis free
        e = np.r_[e_p, ROT_WEIGHT * (Pr @ err_q)]
        if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(Pr @ err_q) < 1e-3:
            break
        J = np.r_[jp[:, dofs], ROT_WEIGHT * (Pr @ jr[:, dofs])]
        step = J.T @ np.linalg.solve(J @ J.T + IK_DAMP * np.eye(6), e)
        d.qpos[qadr] = np.clip(d.qpos[qadr] + step, lo, hi)
    mujoco.mj_kinematics(m, d)
    R = d.xmat[body].reshape(3, 3)
    pt = d.xpos[body] if pivot is None else d.xpos[body] + R @ pivot
    return float(np.linalg.norm(target_p - pt))


def foot_points(m: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """In the foot's frame: the toe (front of the sole, on its bottom) and a coarse grid over the sole's bottom."""
    b = m.body(FEET[0]).id
    g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
    c, r = m.geom_pos[g], m.geom_size[g, 0]
    zb = (c[:, 2] - r).min()
    gx, gy = np.meshgrid(np.linspace(c[:, 0].min() - r[0], c[:, 0].max() + r[0], 7), np.linspace(c[:, 1].min(), c[:, 1].max(), 3))
    return np.array([c[:, 0].max() + r[0], 0.0, zb]), np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, zb)]


def drift(pos: np.ndarray, pl, nb: int) -> tuple[float, float]:
    """Worst vertical range and horizontal travel (m) of a foot over any plant, blend frames left out."""
    core = [(f, i + nb, j - nb) for f, i, j in pl if j - i > 2 * nb]
    z = max((np.ptp(pos[i:j, f, 2]) for f, i, j in core), default=0.0)
    xy = max((np.linalg.norm(pos[i:j, f, :2] - pos[i, f, :2], axis=1).max() for f, i, j in core), default=0.0)
    return z, xy


class Take:
    """One take's feet, stances and landing heights, before any change."""

    def __init__(self, m: mujoco.MjModel, path: Path):
        self.path, self.k = path, dict(np.load(path))
        names = [str(n) for n in self.k["joint_names"]]
        self.adr = np.array([m.joint(n).qposadr[0] for n in names])
        self.feet = [m.body(b).id for b in FEET]
        self.legs = []
        for side in ("left", "right"):
            js = [m.joint(f"{side}_{j}_joint") for j in LEG_JOINTS]
            self.legs.append((np.array([j.dofadr[0] for j in js]), np.array([j.qposadr[0] for j in js]),
                              np.array([names.index(j.name) for j in js])))
        self.fps = 1.0 / np.median(np.diff(self.k["t"]))
        self.nb = max(1, round(BLEND_S * self.fps))
        self.P, self.Q = foot_poses(m, mujoco.MjData(m), self.k, self.adr, self.feet)
        self.plants = plants(self.P, self.fps)
        # height at landing (the first full-weight frames): a resting foot does not move after it lands, the drift comes later
        nb = self.nb
        self.landing = np.array([np.median(self.P[i + nb:i + 2 * nb, f, 2]) for f, i, j in self.plants])


def solve_take(m, d, tk: Take, root_pos: np.ndarray, tgt_p, tgt_q, wgt, late=None) -> tuple[np.ndarray, np.ndarray]:
    """Re-solve the pinned legs with the given root path. late: (frames, 2) the second half of each stance, where a foot
    the leg can't reach flat is held by its toe instead and lets its heel come up (heel-off). Returns (q, per-frame
    vertical miss of the pinned feet: how far the root must move down (negative) or up for the worst-reached foot)."""
    k, P, Q = tk.k, tk.P, tk.Q
    toe, _ = foot_points(m)
    q_new, miss = k["q"].copy(), np.zeros(len(k["t"]))
    for i in range(len(k["t"])):
        if not wgt[i].any():
            continue
        set_pose(m, d, root_pos[i], k["root_quat_wxyz"][i], tk.adr, k["q"][i])
        for f in range(2):
            w = wgt[i, f]
            if w == 0:
                continue
            dofs, qadr, cols = tk.legs[f]
            p = (1 - w) * P[i, f] + w * tgt_p[i, f]
            q = slerp(Q[i, f], tgt_q[i, f], w)
            err = solve_leg(m, d, tk.feet[f], dofs, qadr, p, q)
            e = p[2] - d.xpos[tk.feet[f]][2]
            if late is not None and late[i, f] and err > MISS_TOL:
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, q)
                d.qpos[qadr] = k["q"][i, cols]
                err = solve_leg(m, d, tk.feet[f], dofs, qadr, p + R.reshape(3, 3) @ toe, q, pivot=toe)
                e = np.sign(e) * err if err > MISS_TOL else 0.0
            q_new[i, cols] = d.qpos[qadr]
            if abs(e) > abs(miss[i]):
                miss[i] = e
    return q_new, miss


def stair_height(xy: np.ndarray, fit: np.ndarray, top: int) -> np.ndarray:
    """Tread height under points xy for a stair_fit [ux, uy, s0, floor z, rise, run] of `top` steps (the last the landing)."""
    u, s0, fz, rise, run = fit[:2], fit[2], fit[3], fit[4], fit[5]
    n = np.clip(np.floor((xy @ u - s0) / run) + 1, 0, top)
    return fz + n * rise


def lift_swing(m, d, tk: Take, root: np.ndarray, q: np.ndarray, wgt: np.ndarray, fit: np.ndarray,
               top: int) -> tuple[np.ndarray, float, float]:
    """Lift swinging feet that dip into the stair: wherever a foot isn't pinned (weight < 1), its sole is raised to
    SWING_CLEAR above the treads under it (scaled by 1 - weight; the needed lift is spread over SWING_SMOOTH_S so the
    swing stays smooth), keeping the foot's orientation, by IK on that leg. Returns (q, worst dip before, after) in m."""
    k = tk.k
    _, grid = foot_points(m)
    T = len(k["t"])

    def dips(qq):
        need = np.zeros((T, 2))
        pose = np.zeros((T, 2, 7))
        for i in range(T):
            set_pose(m, d, root[i], k["root_quat_wxyz"][i], tk.adr, qq[i])
            for f in range(2):
                b = tk.feet[f]
                pts = d.xpos[b] + grid @ d.xmat[b].reshape(3, 3).T
                need[i, f] = (stair_height(pts[:, :2], fit, top) - pts[:, 2]).max()
                pose[i, f] = np.r_[d.xpos[b], d.xquat[b]]
        return need, pose

    need, pose = dips(q)
    free = 1.0 - wgt
    before = float((need * (free > 0)).max())
    lift = np.maximum(need + SWING_CLEAR, 0) * free
    win = max(1, round(SWING_SMOOTH_S * tk.fps)) | 1
    pad = win // 2
    for f in range(2):           # spread each lift over its neighbours (running max, then average) so the swing stays smooth
        x = np.pad(lift[:, f], pad, mode="edge")
        mx = np.array([x[i:i + win].max() for i in range(T)])
        lift[:, f] = np.convolve(np.pad(mx, pad, mode="edge"), np.ones(win) / win, mode="valid") * (free[:, f] > 0)
    q = q.copy()
    for i in range(T):
        if not (lift[i] > 1e-4).any():
            continue
        set_pose(m, d, root[i], k["root_quat_wxyz"][i], tk.adr, q[i])
        for f in range(2):
            if lift[i, f] <= 1e-4:
                continue
            dofs, qadr, cols = tk.legs[f]
            solve_leg(m, d, tk.feet[f], dofs, qadr, pose[i, f, :3] + [0, 0, lift[i, f]], pose[i, f, 3:])
            q[i, cols] = d.qpos[qadr]
    need2, _ = dips(q)
    return q, before, float((need2 * (free > 0)).max())


def foot_forward(q: np.ndarray) -> np.ndarray:
    """Horizontal unit vector along a foot (its body x axis) for a wxyz orientation."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    f = np.array([R[0], R[3]])
    return f / np.linalg.norm(f)


def sole_forward(m: mujoco.MjModel) -> float:
    """How far the sole's centre is ahead of the ankle-roll body along the foot (the contact spheres' x span centre)."""
    b = m.body(FEET[0]).id
    x = [m.geom_pos[g][0] for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    return (min(x) + max(x)) / 2


def sole_half_length(m: mujoco.MjModel) -> float:
    """Half the sole's length along the foot (contact spheres' x span plus their radius)."""
    b = m.body(FEET[0]).id
    g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    x = [m.geom_pos[i][0] for i in g]
    return (max(x) - min(x)) / 2 + m.geom_size[g[0]][0]


def sole_below_ankle(m: mujoco.MjModel) -> float:
    """How far the sole's bottom is below the ankle-roll body with the foot flat."""
    b = m.body(FEET[0]).id
    return -min(m.geom_pos[g][2] - m.geom_size[g][0] for g in range(m.ngeom)
                if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)


def fit_run(tk: Take, steps: np.ndarray, run: float, m) -> tuple[dict, str]:
    """Make the footholds' spacing along the climb match a known tread run. The climb direction u is the least-squares
    slope of foothold position against step number (steps strictly between the floor and the top); the whole take's root
    path is compressed (or stretched) along u by run / that slope, about the footholds' centre, and the feet re-read.
    Returns each raised plant's tread-centre position along u, and a description."""
    hold = [(n, np.median(tk.P[i:j, f, :2], axis=0)) for (f, i, j), n in zip(tk.plants, steps) if 0 < n < steps.max()]
    if len({n for n, _ in hold}) < 2:
        return {}, "too few steps to fit the run"
    n = np.array([h[0] for h in hold], float)
    xy = np.array([h[1] for h in hold])
    (_, b), *_ = np.linalg.lstsq(np.c_[np.ones_like(n), n], xy, rcond=None)
    u = b / np.linalg.norm(b)
    # spacing per step: median of the pairwise slopes (Theil-Sen), not least squares: a missed or doubled-up foothold
    # (common on the way down) drags a least-squares slope far off
    al = xy @ u
    ii, jj = np.triu_indices(len(n), 1)
    ok = n[ii] != n[jj]
    per_step = float(np.median((al[jj] - al[ii])[ok] / (n[jj] - n[ii])[ok]))
    b = u * per_step
    f = run / per_step
    c = xy.mean(0)
    root = tk.k["root_pos"].astype(float).copy()
    root[:, :2] += np.outer((root[:, :2] - c) @ u * (f - 1), u)
    tk.k = dict(tk.k, root_pos=root.astype(tk.k["root_pos"].dtype))
    tk.P, tk.Q = foot_poses(m, mujoco.MjData(m), tk.k, tk.adr, tk.feet)
    # place sole centres, not ankles: the sole's centre is SOLE_FWD ahead of the ankle along the foot (+u going up, -u down)
    fwd_u = np.array([foot_forward(mean_quat(tk.Q[i:j, f_])) @ u for f_, i, j in tk.plants])
    sole_fwd = sole_forward(m)
    along = np.array([np.median(tk.P[i:j, f_, :2], axis=0) @ u for f_, i, j in tk.plants]) + sole_fwd * fwd_u
    inner = (steps > 0) & (steps < steps.max())
    s0 = np.median(along[inner] - (steps[inner] - 0.5) * run)     # riser of step 1, along u
    # targets for the ankle (the sole centre's target less its forward offset): a foot on a step at its tread's centre;
    # a foot on the floor or the landing where it is, but pushed clear of the first / last riser if its sole overlaps it
    half = sole_half_length(m) + RISER_CLEAR
    top = int(steps.max())
    centre = {}
    for idx in range(len(steps)):
        if inner[idx]:
            target = s0 + (steps[idx] - 0.5) * run
        elif steps[idx] == 0:
            target = min(along[idx], s0 - half)
        else:
            target = max(along[idx], s0 + (top - 1) * run + half)
        centre[idx] = (u, target - sole_fwd * fwd_u[idx])
    tk.flight = (u, float(s0))
    off = along[inner] - (s0 + (steps[inner] - 0.5) * run)
    return centre, (f"travel along the climb x{f:.3f} ({per_step * 100:.1f} -> {run * 100:.1f} cm per step); "
                    f"footholds moved to tread centres by {np.median(np.abs(off)) * 100:.1f} cm median, "
                    f"{np.abs(off).max() * 100:.1f} cm worst")


def lock_take(m: mujoco.MjModel, tk: Take, stair: tuple[str, float], out: Path, run: float = 0.0) -> None:
    d = mujoco.MjData(m)
    kind, val = stair
    if kind == "steps":
        level, rise = snap(tk.landing, int(val))
    else:
        level, rise = snap_rise(tk.landing, val), val
    centre, run_note = {}, ""
    if run > 0 and rise > 0:
        centre, run_note = fit_run(tk, np.round((level - level.min()) / rise).astype(int), run, m)
        run_note = "; " + run_note
    k, P, Q, nb = tk.k, tk.P, tk.Q, tk.nb
    # per frame and foot: pinned target and blend weight (0 = leave as captured)
    tgt_p, tgt_q, wgt = P.copy(), Q.copy(), np.zeros(P.shape[:2])
    late = np.zeros(P.shape[:2], bool)
    for idx, ((f, i, j), z) in enumerate(zip(tk.plants, level)):
        n = j - i
        xy = np.median(P[i:j, f, :2], axis=0)
        if idx in centre:                       # along the climb as fit_run says, own place sideways
            u, s = centre[idx]
            xy = xy + (s - xy @ u) * u
        tgt_p[i:j, f] = [*xy, z]
        tgt_q[i:j, f] = flat_heading(mean_quat(Q[i:j, f]))
        wgt[i:j, f] = np.minimum(1.0, np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)) / nb)
        late[i:j, f] = True                     # toe pivot allowed wherever a flat foot is out of reach
    # Legs first with the captured root; where a pinned foot can't be reached, move the root by the miss (smoothed),
    # and solve again: feet staying put wins over matching the headset height exactly.
    root = k["root_pos"].astype(float).copy()   # (already compressed along the climb by fit_run, if --run)
    q_new, miss = solve_take(m, d, tk, root, tgt_p, tgt_q, wgt, late)
    first_miss = np.abs(miss).max()
    win = max(1, round(ROOT_SMOOTH_S * tk.fps)) | 1
    shift = np.zeros(len(root))
    for _ in range(ROOT_PASSES):
        shift += np.where(np.abs(miss) > MISS_TOL, miss, 0.0)
        shift = np.clip(shift, -ROOT_DROP_MAX, ROOT_DROP_MAX)
        sm = np.convolve(np.pad(shift, win // 2, mode="edge"), np.ones(win) / win, mode="valid")
        root[:, 2] = k["root_pos"][:, 2] + sm
        q_new, miss = solve_take(m, d, tk, root, tgt_p, tgt_q, wgt, late)
    swing_note = ""
    if getattr(tk, "flight", None) is not None:
        u, s0 = tk.flight
        fit = np.array([u[0], u[1], s0, level.min() - sole_below_ankle(m), rise, run])
        q_new, dip0, dip1 = lift_swing(m, d, tk, root, q_new, wgt, fit, int(round((level.max() - level.min()) / rise)))
        swing_note = f"; swing feet into the steps {dip0 * 100:.1f} -> {dip1 * 100:.1f} cm"
    stance_t = np.array([(f, k["t"][i], k["t"][j - 1]) for f, i, j in tk.plants], dtype=float).reshape(-1, 3)
    k = dict(k, q=q_new.astype(k["q"].dtype), root_pos=root.astype(k["root_pos"].dtype), stance_t=stance_t)
    if getattr(tk, "flight", None) is not None:   # the flight the feet were pinned to, for render_takes / build_stair_sets
        u, s0 = tk.flight
        k["stair_fit"] = np.array([u[0], u[1], s0, level.min() - sole_below_ankle(m), rise, run])
    np.savez(out, **k)
    P2, _ = foot_poses(m, d, k, tk.adr, tk.feet)
    bz, bxy = drift(P, tk.plants, nb)
    az, axy = drift(P2, tk.plants, nb)
    dz = root[:, 2] - tk.k["root_pos"][:, 2]   # tk.k: before the height corrections
    print(f"{out}: {len(tk.plants)} plants, rise {rise * 100:.1f} cm, levels {sorted(set(np.round((level - level.min()) / rise).astype(int).tolist())) if rise else [0]}; worst resting-foot drift: vertical "
          f"{bz * 100:.1f} -> {az * 100:.1f} cm, horizontal {bxy * 100:.1f} -> {axy * 100:.1f} cm; pinned-foot height miss "
          f"{first_miss * 100:.1f} -> {np.abs(miss).max() * 100:.1f} cm (root moved {dz.min() * 100:+.1f}..{dz.max() * 100:+.1f} cm){run_note}{swing_note}",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("takes", type=Path, nargs="+")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--rise", type=float, help="riser height, robot scale, m (default: fitted to all the takes given)")
    g.add_argument("--steps", help="instead: every take climbs the same whole flight of N steps (an int, or 'auto')")
    ap.add_argument("--run", type=float, default=0.0,
                    help="tread run (nosing to nosing), robot scale, m: fit the footholds' spacing to it (see fit_run)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(X2_XML))
    takes = [Take(m, p) for p in args.takes]
    if args.steps is not None:
        n = fit_steps([t.landing for t in takes]) if args.steps == "auto" else int(args.steps)
        stair = ("steps", n)
        print(f"stair: {n} steps per take ({args.steps})")
    else:
        rise = args.rise if args.rise is not None else fit_rise([t.landing for t in takes])
        stair = ("rise", rise)
        print(f"stair: rise {rise * 100:.1f} cm ({'given' if args.rise is not None else 'fitted to ' + str(len(takes)) + ' takes'})")
    for tk in takes:
        lock_take(m, tk, stair, args.out_dir / tk.path.name, args.run)

if __name__ == "__main__":
    main()
