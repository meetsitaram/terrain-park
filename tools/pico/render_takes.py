#!/usr/bin/env python
"""Render retargeted X2 takes to MP4 (offscreen, no viewer), with a side camera that follows the robot.

    python tools/pico/render_takes.py OUT_DIR data/<session>/x2/pico_from_<time>.npz [...] [--fps 25] [--size 640x480]
                                      [--terrain steps|ladder|stairs [--rise M --run M --width M]]

--terrain steps (default): solid blocks under the raised foot plants. --terrain ladder: rungs at the raised plants' levels
and two straight rails fitted through them, for ladder climbs (best on takes from lock_feet.py, whose plants sit on
evenly spaced levels). --terrain stairs: a straight flight of the given rise and run (robot scale, e.g. measured
stairs x the retarget's height ratio) placed on the footholds, with a landing at the top. The camera looks across the
climb (or the main direction of travel).

Takes come from tools/pico/retarget_batch.sh. MUJOCO_GL defaults to glfw, which works on software GL when there is no
GPU driver (slow but fine offline); set MUJOCO_GL=egl on a machine with one. Needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "capture"))

import mujoco
import numpy as np

from pico_mocap_lib.x2_ik import X2_XML


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
PLANT_SPEED = 0.15        # m/s: a foot slower than this is planted
PLANT_GAP_S = 0.1         # planted spells split by a faster blip shorter than this are one plant
PLANT_MIN_S = 0.12        # shortest plant that gets a step under it
STEP_MIN_H = 0.04         # plants lower than this above the floor are on the floor
CELL = 0.02               # step terrain grid (m)
SOLE_STEP = 0.01          # sole sampling spacing (m)
TOUCH_TOL = 0.005         # a sole point this far below a step top counts as inside it
RUNG_MERGE = 0.04         # raised plants this close in height stand on the same rung
RUNG_LEN, RUNG_DEPTH, RUNG_THICK = 0.42, 0.04, 0.03   # ladder rung size (m)
RAIL_DEPTH, RAIL_THICK = 0.08, 0.025                  # rail cross-section (m), along the climb / sideways
LANDING_LEN = 0.8         # least depth of the landing at the top of a stair flight (m)
LANDING_MARGIN = 0.15     # the landing reaches this far past the farthest sole standing on it (m)
LADDER_DEG = (60, 85)     # a fitted ladder's lean from horizontal is clamped to this range
WOOD, METAL = [0.75, 0.6, 0.4, 1], [0.78, 0.8, 0.84, 1]


def step_boxes(steps: list[tuple], floor_z: float) -> list[dict]:
    """Step boxes (x0, x1, y0, y1, top z) standing on the floor, as geoms."""
    return [dict(size=[(x1 - x0) / 2, (y1 - y0) / 2, (top - floor_z) / 2], rgba=WOOD,
                 pos=[(x0 + x1) / 2, (y0 + y1) / 2, (floor_z + top) / 2]) for x0, x1, y0, y1, top in steps]


def build_model(floor_z: float = 0.0, geoms: list[dict] = ()) -> mujoco.MjModel:
    """X2 + floor at floor_z + visual-only boxes (dicts of size, pos, optional quat, rgba)."""
    spec = mujoco.MjSpec.from_file(str(X2_XML))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.05], pos=[0, 0, floor_z],
                            rgba=[0.45, 0.45, 0.5, 1])
    for g in geoms:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=g["size"], pos=g["pos"],
                                quat=g.get("quat", [1, 0, 0, 0]), rgba=g["rgba"], contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0.3, 0.3, -1], diffuse=[0.9, 0.9, 0.9],
                            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    m = spec.compile()
    m.vis.headlight.ambient[:] = 0.45
    m.vis.headlight.diffuse[:] = 0.5
    return m


def foot_tracks(m: mujoco.MjModel, k, tu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """At the render times: (frames, 2 feet, xyz) ankle-roll body positions, and (frames, 2 feet, points, xyz) a grid
    of points over each sole (the rectangle around the foot's sole contact spheres, at their bottoms)."""
    t, names = k["t"], [str(n) for n in k["joint_names"]]
    adr = [m.joint(n).qposadr[0] for n in names]
    feet = [m.body(b).id for b in FEET]
    grids = []
    for b in feet:
        g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
        c, r = m.geom_pos[g], m.geom_size[g, 0]
        xs = np.arange(c[:, 0].min(), c[:, 0].max() + 1e-9, SOLE_STEP)
        ys = np.arange(c[:, 1].min(), c[:, 1].max() + 1e-9, SOLE_STEP)
        gx, gy = np.meshgrid(xs, ys)
        grids.append(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, (c[:, 2] - r).min())])
    d = mujoco.MjData(m)
    ankles, pts = [], []
    for ti in tu:
        set_pose(m, d, k, adr, t, ti)
        ankles.append([d.xpos[b].copy() for b in feet])
        pts.append([d.xpos[b] + g @ d.xmat[b].reshape(3, 3).T for b, g in zip(feet, grids)])
    return np.array(ankles), np.array(pts)


def set_pose(m, d, k, adr, t, ti: float) -> None:
    i = min(np.searchsorted(t, ti), len(t) - 1)
    d.qpos[0:3], d.qpos[3:7] = k["root_pos"][i], k["root_quat_wxyz"][i]
    d.qpos[adr] = k["q"][i]
    mujoco.mj_kinematics(m, d)


def plants(ankles: np.ndarray, fps: int) -> list[tuple[int, int, int]]:
    """(foot, first frame, end frame) of every spell a foot stays put."""
    out = []
    for f in range(ankles.shape[1]):
        planted = np.r_[0.0, np.linalg.norm(np.diff(ankles[:, f], axis=0), axis=1) * fps] < PLANT_SPEED
        idx = np.flatnonzero(planted)
        if not len(idx):
            continue
        breaks = np.flatnonzero(np.diff(idx) > max(1, round(PLANT_GAP_S * fps)))
        for i, j in zip(np.r_[idx[0], idx[breaks + 1]], np.r_[idx[breaks], idx[-1]] + 1):
            if (j - i) / fps >= PLANT_MIN_S:
                out.append((f, i, j))
    return out


def step_terrain(ankles: np.ndarray, soles: np.ndarray, floor_z: float, fps: int, stance=None) -> list[tuple]:
    """Steps under the raised plants, as (x0, x1, y0, y1, top z) boxes on a CELL grid. Solid by construction: each
    cell's top is never above the lowest any sole point ever gets over that cell. Each cell a raised plant's sole covers
    (grown by one cell) is raised to that plant's height (the lowest its sole gets while planted), or left at the floor
    if a sole passes lower over it at some other time; the highest plant that fits wins. stance: (foot, first frame,
    end frame) plants to use instead of detecting them (lock_feet.py's)."""
    pts = soles.reshape(-1, 3)
    lo = pts[:, :2].min(0) - 2 * CELL
    shape = tuple(((pts[:, :2].max(0) - lo) / CELL).astype(int) + 3)
    cell = lambda p: tuple(((p[:, :2] - lo) / CELL).astype(int).T)
    env = np.full(shape, np.inf)
    np.minimum.at(env, cell(pts), pts[:, 2])
    top = np.full(shape, -np.inf)
    for f, i, j in (plants(ankles, fps) if stance is None else stance):
        sole = soles[i:j, f].reshape(-1, 3)
        level = sole[:, 2].min()
        if level - floor_z <= STEP_MIN_H:
            continue
        cover = np.zeros(shape, bool)
        cover[cell(sole)] = True
        cover[1:] |= cover[:-1].copy(); cover[:-1] |= cover[1:].copy()
        cover[:, 1:] |= cover[:, :-1].copy(); cover[:, :-1] |= cover[:, 1:].copy()
        ok = cover & (env >= level - TOUCH_TOL)
        top[ok] = np.maximum(top[ok], level)
    boxes = []
    for ix in range(shape[0]):          # merge each grid row into runs of equal height
        iy = 0
        while iy < shape[1]:
            h = top[ix, iy]
            if h == -np.inf:
                iy += 1
                continue
            jy = iy
            while jy < shape[1] and top[ix, jy] == h:
                jy += 1
            x0, y0 = lo + np.array([ix, iy]) * CELL
            boxes.append((x0, x0 + CELL, y0, lo[1] + jy * CELL, h))
            iy = jy
    return boxes


def ladder(soles: np.ndarray, floor_z: float, stance: list[tuple[int, int, int]]) -> tuple[list[dict], int]:
    """A straight ladder under the raised plants: a rung under the midfoot at each level (plants within RUNG_MERGE of
    each other share one; the top is the lowest the sole gets while planted), rungs across the climb direction, and two
    rails fitted by least squares through the rung centres, from the floor to one rung spacing above the top rung.
    Returns (geoms, rungs)."""
    feet = []
    for f, i, j in stance:
        sole = soles[i:j, f].reshape(-1, 3)
        top = sole[:, 2].min()
        if top - floor_z > STEP_MIN_H:
            feet.append((top, *sole[:, :2].mean(0)))
    if not feet:
        return [], 0
    feet = np.array(sorted(feet))
    groups = np.split(feet, np.flatnonzero(np.diff(feet[:, 0]) > RUNG_MERGE) + 1)
    rungs = np.array([g.mean(0) for g in groups])            # (top z, x, y) per rung
    z, xy = rungs[:, 0], rungs[:, 1:]
    if len(rungs) > 1:                                       # rail line: xy = a + b * z
        A = np.c_[np.ones_like(z), z]
        (a, b), *_ = np.linalg.lstsq(A, xy, rcond=None)
    else:
        a, b = xy[0], np.zeros(2)
    # a real ladder leans LADDER_DEG from horizontal; few or noisy rungs can fit any slope, so clamp it (keeping its heading)
    lo, hi = 1 / np.tan(np.radians(LADDER_DEG[1])), 1 / np.tan(np.radians(LADDER_DEG[0]))
    nb_ = np.linalg.norm(b)
    if not lo <= nb_ <= hi:
        b = b / nb_ * np.clip(nb_, lo, hi) if nb_ > 1e-6 else np.array([lo, 0.0])
        a = (xy - np.outer(z, b)).mean(0)
    gap = np.median(np.diff(np.r_[floor_z, z]))
    z_top = z[-1] + gap
    up = np.r_[b, 1.0] / np.linalg.norm(np.r_[b, 1.0])       # along the rails
    climb = b / np.linalg.norm(b) if np.linalg.norm(b) > 1e-6 else np.array([1.0, 0.0])
    side = np.array([-climb[1], climb[0]])
    yaw = np.arctan2(climb[1], climb[0])
    rung_q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    geoms = []
    for zr in np.r_[z, z_top]:                               # rungs on the rail line, plus one above the top plant
        c = a + b * zr
        geoms.append(dict(size=[RUNG_DEPTH / 2, RUNG_LEN / 2, RUNG_THICK / 2], quat=rung_q, rgba=METAL,
                          pos=[*c, zr - RUNG_THICK / 2]))
    # rails: boxes whose long axis is `up`, frame x = across-the-rail depth (climb-ish), y = side
    x_ax = np.cross(np.r_[side, 0.0], up)
    R = np.c_[x_ax, np.r_[side, 0.0], up]
    rail_q = np.zeros(4)
    mujoco.mju_mat2Quat(rail_q, R.ravel())
    p0, p1 = np.r_[a + b * floor_z, floor_z], np.r_[a + b * z_top, z_top]
    half = np.linalg.norm(p1 - p0) / 2
    for s_ in (-1, 1):
        c = (p0 + p1) / 2 + np.r_[side * s_ * (RUNG_LEN / 2 + RAIL_THICK / 2), 0.0]
        geoms.append(dict(size=[RAIL_DEPTH / 2, RAIL_THICK / 2, half], quat=rail_q, rgba=METAL, pos=c))
    return geoms, len(rungs)


def fit_flight(soles: np.ndarray, floor_z: float, stance: list[tuple[int, int, int]], rise: float,
               run: float, given=None) -> dict | None:
    """Place a straight flight of known rise and run on the footholds: each raised plant stands on step
    n = round(height / rise); the climb direction u is the least-squares slope of foothold position against n; the
    treads are slid along u so the footholds sit mid-tread (median), and centred sideways (v) on them. The highest step
    reached is the landing. Returns u, v, s0 (riser of step 1 along u), c (centre along v), top, floor_z, and the
    footholds' offsets from their tread centres; None with too few raised footholds. given: lock_feet.py's stair_fit
    ([ux, uy, s0, floor z, rise, run]): use its direction, riser, floor, rise and run instead of fitting them."""
    if given is not None:
        floor_z, rise, run = float(given[3]), float(given[4]), float(given[5])
    holds = []
    for f, i, j in stance:
        sole = soles[i:j, f].reshape(-1, 3)
        n = int(round((sole[:, 2].min() - floor_z) / rise))
        if n >= 1:
            holds.append((n, *sole[:, :2].mean(0)))
    if len(holds) < 2 or len({h[0] for h in holds}) < 2:
        return None
    h = np.array(holds)
    n, xy = h[:, 0], h[:, 1:]
    if given is not None:
        u = np.array(given[:2], float)
    else:
        (_, b), *_ = np.linalg.lstsq(np.c_[np.ones_like(n), n], xy, rcond=None)
        u = b / np.linalg.norm(b)
    v = np.array([-u[1], u[0]])
    along = xy @ u
    s0 = float(given[2]) if given is not None else float(np.median(along - (n - 0.5) * run))
    top = int(n.max())
    inner = n < top
    # the landing reaches past the farthest sole that stands on it, and sideways past every one (feet walk on from aside)
    on = np.concatenate([soles[i:j, f, :, :2].reshape(-1, 2) for f, i, j in stance
                         if int(round((soles[i:j, f, :, 2].min() - floor_z) / rise)) >= top])
    landing = max(LANDING_LEN, (on @ u).max() - (s0 + (top - 1) * run) + LANDING_MARGIN)
    landing_side = ((on @ v).min() - LANDING_MARGIN, (on @ v).max() + LANDING_MARGIN)
    return dict(u=u, v=v, s0=s0, c=float(np.median(xy @ v)), top=top, floor_z=floor_z, rise=rise, run=run,
                landing=landing, landing_side=landing_side, off=(along - (s0 + (n - 0.5) * run))[inner])


def flight_boxes(fl: dict, width: float, rise: float | None = None, run: float | None = None, s0: float | None = None,
                 top: int | None = None, floor_z: float | None = None) -> list[dict]:
    """A flight's steps as boxes standing on the floor (centre, half sizes, yaw), the last one the landing (fit_flight).
    Any of rise, run, s0, top, floor_z override the fitted flight's (e.g. the real-size stairs on the same line)."""
    rise, run = rise or fl["rise"], run or fl["run"]
    s0 = fl["s0"] if s0 is None else s0
    top = top or fl["top"]
    fz = fl["floor_z"] if floor_z is None else floor_z
    u, v, c = fl["u"], fl["v"], fl["c"]
    yaw = float(np.arctan2(u[1], u[0]))
    out = []
    for k in range(1, top + 1):
        depth = run if k < top else fl.get("landing", LANDING_LEN)
        mid = s0 + (k - 1) * run + depth / 2
        lo, hi = c - width / 2, c + width / 2
        if k == top and "landing_side" in fl:
            lo, hi = min(lo, fl["landing_side"][0]), max(hi, fl["landing_side"][1])
        out.append(dict(center=[*(u * mid + v * (lo + hi) / 2), fz + k * rise / 2], half=[depth / 2, (hi - lo) / 2, k * rise / 2],
                        yaw=yaw))
    return out


def stair_flight(soles: np.ndarray, floor_z: float, stance: list[tuple[int, int, int]], rise: float, run: float,
                 width: float, given=None) -> tuple[list[dict], np.ndarray | None, str]:
    """The fitted flight (fit_flight) as render geoms. Returns (geoms, climb direction, description)."""
    fl = fit_flight(soles, floor_z, stance, rise, run, given)
    if fl is None:
        return [], None, "stairs: too few raised footholds"
    rise, run = fl["rise"], fl["run"]
    geoms = [dict(size=b["half"], pos=b["center"], quat=[np.cos(b["yaw"] / 2), 0, 0, np.sin(b["yaw"] / 2)], rgba=WOOD)
             for b in flight_boxes(fl, width)]
    off = np.abs(fl["off"])
    return geoms, fl["u"], (f"stairs: {fl['top']} steps x {rise * 100:.1f} cm, run {run * 100:.1f} cm; footholds vs "
                            f"tread centre {np.median(off) * 100:.1f} cm median, {off.max() * 100:.1f} cm worst")


def render_take(base: mujoco.MjModel, take: Path, out: Path, fps: int, w: int, h: int, terrain: str = "steps",
                stair: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    k = np.load(take)
    t = k["t"]
    tu = np.arange(0.0, t[-1], 1.0 / fps)
    ankles, soles = foot_tracks(base, k, tu)
    # Floor at the lowest the feet go (so a descent ends on it), a block under each raised plant (the steps used),
    # and the camera height fixed over the take (so a climb shows).
    floor_z = soles[..., 2].min()
    stance = None
    if "stance_t" in k:   # plants from lock_feet.py, in render frames
        stance = [(int(f), int(np.ceil(a * fps)), int(b * fps) + 1) for f, a, b in k["stance_t"]]
    climb = None
    if terrain == "stairs":
        given = k["stair_fit"] if "stair_fit" in k else None
        if given is not None:
            floor_z = float(given[3])
        geoms, climb, what = stair_flight(soles, floor_z, stance if stance is not None else plants(ankles, fps), *stair,
                                          given=given)
    elif terrain == "ladder":
        geoms, n = ladder(soles, floor_z, stance if stance is not None else plants(ankles, fps))
        what = f"ladder, {n} rungs"
    else:
        geoms = step_boxes(step_terrain(ankles, soles, floor_z, fps, stance), floor_z)
        what = f"{len(geoms)} step boxes"
    m = build_model(floor_z, geoms)
    adr = [m.joint(str(n)).qposadr[0] for n in k["joint_names"]]
    d = mujoco.MjData(m)
    root_z = k["root_pos"][:, 2]
    rise = root_z.max() - root_z.min()
    r = mujoco.Renderer(m, h, w)
    for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
        r.scene.flags[f] = 0
    cam = mujoco.MjvCamera()
    # look across the motion: perpendicular to the climb, else to the root's main direction of travel
    if climb is None:
        xy = k["root_pos"][:, :2] - k["root_pos"][:, :2].mean(0)
        climb = np.linalg.svd(xy, full_matrices=False)[2][0] if np.ptp(xy, axis=0).max() > 0.3 else np.array([0.0, -1.0])
    cam.distance, cam.elevation = 2.6 + 1.5 * rise, -8.0
    cam.azimuth = np.degrees(np.arctan2(climb[1], climb[0])) + 90.0
    cam_z = (root_z.max() + floor_z) / 2
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)],
                          stdin=subprocess.PIPE)
    for ti in tu:
        set_pose(m, d, k, adr, t, ti)
        cam.lookat[:] = (d.qpos[0], d.qpos[1], cam_z)
        r.update_scene(d, cam)
        ff.stdin.write(r.render().tobytes())
    ff.stdin.close()
    ff.wait()
    r.close()
    print(f"{out} ({tu[-1]:.1f} s, {len(tu)} frames, height change {root_z[-1] - root_z[0]:+.2f} m, "
          f"{what})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("takes", type=Path, nargs="+")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--terrain", choices=("steps", "ladder", "stairs"), default="steps")
    ap.add_argument("--rise", type=float, help="stairs: riser height, robot scale (m)")
    ap.add_argument("--run", type=float, help="stairs: tread run, nosing to nosing, robot scale (m)")
    ap.add_argument("--width", type=float, default=0.8, help="stairs: flight width, robot scale (m)")
    args = ap.parse_args()
    w, h = map(int, args.size.split("x"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = build_model()
    for take in args.takes:
        render_take(base, take, args.out_dir / f"{take.stem}.mp4", args.fps, w, h, args.terrain,
                    (args.rise or 0.0, args.run or 0.0, args.width))


if __name__ == "__main__":
    main()
