#!/usr/bin/env python
"""Two training sets from cleaned Pico stair takes (lock_feet.py --rise --run output): the same clips on two staircases.

    python tools/pico/build_stair_sets.py OUT_DIR TAG data/<session>/x2_locked/pico_from_<time>.npz [...] \\
        --rise 0.1232 --run 0.212 --width 0.82 --real-rise 0.18 --real-run 0.31 --real-width 1.2

- TAG: the robot-scale stairs, the ones the motion was fitted to (--rise / --run: the real stairs x the retarget's height
  ratio). One straight flight per clip, placed on its footholds (render_takes.fit_flight); clips and terrain match.
- TAG_real: the real-size stairs (--real-*), for the robot to learn to climb: the clips are the same motion, which does
  not fit them. Lined up with the clip's start: a clip that starts on the floor keeps step 1's riser where it was; one
  that starts on the landing (a descent) has the landing's edge where it was and its root raised by the extra height,
  so its first frames stand on the landing.

Per set: TAG.pkl (clip -> root_trans_offset (T,3), root_rot (T,4) xyzw, dof (T,31) MJCF order, fps 50, as
tools/pico/takes_to_clips.py), TAG_props.json (clip -> step boxes {kind, center, half, yaw}, each from the floor up to its
tread, the top one the landing, as data/train_sets/tp_stairs_*), TAG_meta.json (per clip: start, levels, steps, sizes,
checks). The floor is moved to z = 0. Clip names: pico_stairs_<time>.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import mujoco
import numpy as np

import render_takes as R

BLEND = 3            # frames at each end of a stance where lock_feet ramps the pin (BLEND_S at 50 fps)
CONTACT_TOL = 0.02   # a sole point more than this inside a box, or a planted sole more than this above its step, is flagged


def clip_arrays(m: mujoco.MjModel, k, dz: float) -> dict:
    """A take in the clip format, root height shifted by dz."""
    jn = [m.joint(j).name for j in range(1, m.njnt)]
    names = [str(n) for n in k["joint_names"]]
    q = k["root_quat_wxyz"]
    root = k["root_pos"].astype(np.float64).copy()
    root[:, 2] += dz
    return dict(root_trans_offset=root.astype(np.float32), root_rot=q[:, [1, 2, 3, 0]].astype(np.float32),
                dof=k["q"][:, [names.index(n) for n in jn]].astype(np.float32), fps=50)


def in_box(p: np.ndarray, b: dict) -> np.ndarray:
    """Penetration of each point into box b: the shortest way out through its top or a side (a toe touching a riser is
    a few mm in, not a whole riser); -inf where the point is not over the box, <= 0 where it is above it."""
    c, h, y = np.asarray(b["center"]), np.asarray(b["half"]), b["yaw"]
    d = p[:, :2] - c[:2]
    lx, ly = d @ [np.cos(y), np.sin(y)], d @ [-np.sin(y), np.cos(y)]
    over = (np.abs(lx) < h[0]) & (np.abs(ly) < h[1])
    down = c[2] + h[2] - p[:, 2]
    side = np.minimum(h[0] - np.abs(lx), h[1] - np.abs(ly))
    return np.where(over, np.where(down > 0, np.minimum(down, side), down), -np.inf)


def checks(soles: np.ndarray, stance, boxes: list[dict], dz: float) -> dict:
    """Contact quality against the boxes and the floor (z = 0), in cm: planted soles (stance frames less BLEND at each end,
    where lock_feet ramps the pin in and out) sinking or floating, and swinging soles sinking (toe scuffs)."""
    def sink(p):
        return np.max([np.maximum(in_box(p, b), 0) for b in boxes] + [np.maximum(-p[:, 2], 0)], axis=0).max()

    def surface(p):
        return np.max([np.where(in_box(p, b) > -np.inf, b["center"][2] + b["half"][2], 0.0) for b in boxes] +
                      [np.zeros(len(p))], axis=0)

    planted = np.zeros(soles.shape[:2], bool)
    for f, i, j in stance:
        planted[i + BLEND:j - BLEND, f] = True
    ps, pf, ss = [], [], []
    for fi in range(len(soles)):
        for f in range(2):
            p = soles[fi, f] + [0, 0, dz]
            if planted[fi, f]:
                ps.append(sink(p))
                pf.append((p[:, 2] - surface(p)).min())
            else:
                ss.append(sink(p))
    ps, pf, ss = np.array(ps), np.array(pf), np.array(ss)
    cm = lambda x: round(float(x) * 100, 1)
    return dict(planted_sink_max_cm=cm(ps.max()), planted_float_max_cm=cm(pf.max()),
                planted_frames_off_over_2cm=int(((ps > CONTACT_TOL) | (pf > CONTACT_TOL)).sum()),
                planted_frames=int(len(ps)), swing_sink_max_cm=cm(ss.max()),
                swing_frames_sink_over_2cm=int((ss > CONTACT_TOL).sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("tag")
    ap.add_argument("takes", type=Path, nargs="+")
    ap.add_argument("--rise", type=float, required=True)
    ap.add_argument("--run", type=float, required=True)
    ap.add_argument("--width", type=float, required=True)
    ap.add_argument("--real-rise", type=float, required=True)
    ap.add_argument("--real-run", type=float, required=True)
    ap.add_argument("--real-width", type=float, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    m = R.build_model()
    sets = {s: ({}, {}, {}) for s in (args.tag, args.tag + "_real")}
    for take in args.takes:
        k = np.load(take)
        name = "pico_stairs_" + take.stem.split("_")[-1]
        t = k["t"]
        _, soles = R.foot_tracks(m, k, t)
        fps = 1.0 / np.median(np.diff(t))
        stance = [(int(f), int(np.searchsorted(t, a)), int(np.searchsorted(t, b)) + 1) for f, a, b in k["stance_t"]]
        given = k["stair_fit"] if "stair_fit" in k else None     # the flight lock_feet.py pinned the feet to
        floor_z = float(given[3]) if given is not None else float(soles[..., 2].min())
        fl = R.fit_flight(soles, floor_z, stance, args.rise, args.run, given)
        if fl is None:
            print(f"skip {take.name}: too few raised footholds")
            continue
        top = fl["top"]
        first = min(stance, key=lambda s: s[1])
        start_level = int(round((soles[first[1]:first[2], first[0], :, 2].min() - floor_z) / args.rise))
        from_top = start_level >= top - 1
        levels = sorted({int(round((soles[i:j, f, :, 2].min() - floor_z) / args.rise)) for f, i, j in stance})
        # robot scale: as fitted, floor to 0
        box_r = R.flight_boxes(fl, args.width, floor_z=0.0)
        # real size, lined up with the start
        if from_top:
            s0 = fl["s0"] + (top - 1) * (args.run - args.real_run)
            dz_real = top * (args.real_rise - args.rise)
        else:
            s0, dz_real = fl["s0"], 0.0
        box_x = R.flight_boxes(fl, args.real_width, rise=args.real_rise, run=args.real_run, s0=s0, floor_z=0.0)
        info = dict(start="landing" if from_top else "floor", levels=levels, steps=top, seconds=round(float(t[-1]), 1),
                    footholds_vs_tread_centre_cm=dict(median=round(float(np.median(np.abs(fl["off"]))) * 100, 1),
                                                      worst=round(float(np.abs(fl["off"]).max()) * 100, 1)))
        for tag, boxes, dz, rise, run, width in ((args.tag, box_r, -floor_z, args.rise, args.run, args.width),
                                                  (args.tag + "_real", box_x, -floor_z + dz_real, args.real_rise,
                                                   args.real_run, args.real_width)):
            clips, props, meta = sets[tag]
            clips[name] = clip_arrays(m, k, dz)
            props[name] = [dict(kind="step", **b) for b in boxes]
            meta[name] = dict(info, rise=rise, run=run, width=width, root_dz=round(dz + floor_z, 3),
                              checks=checks(soles, stance, boxes, dz))
        c_r, c_x = sets[args.tag][2][name]["checks"], sets[args.tag + "_real"][2][name]["checks"]
        print(f"{name}: start on {info['start']}, {top} steps, levels {levels}; robot scale, planted: sink "
              f"{c_r['planted_sink_max_cm']} float {c_r['planted_float_max_cm']} cm, {c_r['planted_frames_off_over_2cm']}/"
              f"{c_r['planted_frames']} frames off > 2 cm; swing sink {c_r['swing_sink_max_cm']} cm "
              f"({c_r['swing_frames_sink_over_2cm']} frames)")
    for tag, (clips, props, meta) in sets.items():
        joblib.dump(clips, args.out_dir / f"{tag}.pkl")
        (args.out_dir / f"{tag}_props.json").write_text(json.dumps(props))
        (args.out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{tag}: {len(clips)} clips, {sum(len(c['dof']) for c in clips.values()) / 50:.0f} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
