#!/usr/bin/env python
"""Render retargeted X2 takes to MP4 (offscreen, no viewer), with a side camera that follows the robot.

    python tools/pico/render_takes.py OUT_DIR data/<session>/x2/pico_from_<time>.npz [...] [--fps 25] [--size 640x480]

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


def build_model(floor_z: float = 0.0, steps: list[tuple[float, float, float, float, float]] = ()) -> mujoco.MjModel:
    """X2 + floor at floor_z + step boxes (x0, x1, y0, y1, top z)."""
    spec = mujoco.MjSpec.from_file(str(X2_XML))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.05], pos=[0, 0, floor_z],
                            rgba=[0.45, 0.45, 0.5, 1])
    for x0, x1, y0, y1, top in steps:
        hz = (top - floor_z) / 2
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, hz],
                                pos=[(x0 + x1) / 2, (y0 + y1) / 2, floor_z + hz], rgba=[0.75, 0.6, 0.4, 1], contype=0, conaffinity=0)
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


def step_terrain(ankles: np.ndarray, soles: np.ndarray, floor_z: float, fps: int) -> list[tuple]:
    """Steps under the raised plants, as (x0, x1, y0, y1, top z) boxes on a CELL grid. Solid by construction: each
    cell's top is never above the lowest any sole point ever gets over that cell. Each cell a raised plant's sole covers
    (grown by one cell) is raised to that plant's height (the lowest its sole gets while planted), or left at the floor
    if a sole passes lower over it at some other time; the highest plant that fits wins."""
    pts = soles.reshape(-1, 3)
    lo = pts[:, :2].min(0) - 2 * CELL
    shape = tuple(((pts[:, :2].max(0) - lo) / CELL).astype(int) + 3)
    cell = lambda p: tuple(((p[:, :2] - lo) / CELL).astype(int).T)
    env = np.full(shape, np.inf)
    np.minimum.at(env, cell(pts), pts[:, 2])
    top = np.full(shape, -np.inf)
    for f, i, j in plants(ankles, fps):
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


def render_take(base: mujoco.MjModel, take: Path, out: Path, fps: int, w: int, h: int) -> None:
    k = np.load(take)
    t = k["t"]
    tu = np.arange(0.0, t[-1], 1.0 / fps)
    ankles, soles = foot_tracks(base, k, tu)
    # Floor at the lowest the feet go (so a descent ends on it), a block under each raised plant (the steps used),
    # and the camera height fixed over the take (so a climb shows).
    floor_z = soles[..., 2].min()
    steps = step_terrain(ankles, soles, floor_z, fps)
    m = build_model(floor_z, steps)
    adr = [m.joint(str(n)).qposadr[0] for n in k["joint_names"]]
    d = mujoco.MjData(m)
    root_z = k["root_pos"][:, 2]
    rise = root_z.max() - root_z.min()
    r = mujoco.Renderer(m, h, w)
    for f in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
        r.scene.flags[f] = 0
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.6 + 1.5 * rise, 90.0, -8.0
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
          f"{len(steps)} step boxes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("takes", type=Path, nargs="+")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", default="640x480")
    args = ap.parse_args()
    w, h = map(int, args.size.split("x"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = build_model()
    for take in args.takes:
        render_take(base, take, args.out_dir / f"{take.stem}.mp4", args.fps, w, h)


if __name__ == "__main__":
    main()
