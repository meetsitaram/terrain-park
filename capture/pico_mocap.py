#!/usr/bin/env python
"""Pico full-body mocap -> X2, shown kinematically (no physics, no SONIC).

The Pico (XRoboToolkit client app, body tracking "Full body" with the ankle
trackers) streams a 24-joint skeleton to the XRoboToolkit PC Service; this
script reads it, retargets every sample to X2 (morph + mink IK, see
src/x2_recorder/pico_mocap/x2_ik.py) and poses the robot in a MuJoCo viewer.

    python scripts/pico_mocap.py                       # live headset
    python scripts/pico_mocap.py --tape <raw.npz>      # replay a raw Pico tape
    python scripts/pico_mocap.py --skeleton-only       # raw Pico skeleton only, no retarget

The raw Pico skeleton (24 SMPL-topology joints, untouched) is drawn in blue
beside the robot, so capture and retarget problems can be told apart.

Calibration: stand straight with your arms hanging for a moment. The first
such frame sets your height ratio and the arm offsets. Press A to redo it.

Recording (9 in the viewer starts / stops and saves too):
    X   start (while recording: discard this take and start it again)    Y   stop and save
    (--rec-hold 0.8 makes X and Y long-presses)
Each action plays a spoken cue on this PC (capture/sounds/{started,restarted,stopped}.wav).
Each record is the full raw session at device rate (24-joint body, headset,
controllers, sticks, buttons, triggers), pico_tape layout + full_session flag:
    halloween/takes/raw/record_<stamp>.npz
Retarget it to an X2 take (start the record standing, arms relaxed):
    python scripts/pico_mocap.py --tape halloween/takes/raw/record_<stamp>.npz --headless 999
    -> halloween/takes/pico_<stamp>.npz  (t, q, joint_names, root pose; plays in sim_gantry)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import mujoco.viewer
import numpy as np

from pico_mocap_lib.x2_joints import DENSE_FPS, WHOLE_BODY_JOINT_NAMES
from pico_mocap_lib.sources import LiveSource, RecordControl, TapeSource, play_cue, save_tape
from pico_mocap_lib.x2_ik import X2_XML, X2Retargeter, body_to_frame, JOINT_NAMES, build_mocap_model, is_rest_pose, standing_problem

KEY_9 = 57
# SMPL-24 parent chain; drawing as in gwbc-supermimic view_pico_smpl_x2.py
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SKELETON_OFFSET = 1.0   # skeleton drawn this far to the robot's left (m)
FOOT_JOINT_ABOVE_SOLE = 0.03   # drawn foot sphere radius: sits on the floor instead of half in it


def skeleton_points(body: np.ndarray, floor_z: float, offset: float) -> np.ndarray:
    """Raw Pico joints (Unity) -> Z-up world points, floor at floor_z, shifted sideways."""
    J = np.array([body_to_frame(body)[n][0] for n in JOINT_NAMES])
    J[:, 2] -= floor_z
    J[:, 1] += offset
    return J


def tape_lowest_foot_z(path: Path) -> float:
    """Lowest Pico Foot joint height (Z-up) of a raw tape: 1st percentile of the per-sample lower foot (glitch-proof)."""
    d = np.load(path)
    bodies = d["body"][d["body_ok"].astype(bool)]
    z = [min(f["Left_Foot"][0][2], f["Right_Foot"][0][2]) for f in map(body_to_frame, bodies)]
    return float(np.percentile(z, 1))


def draw_skeleton(scn, J: np.ndarray) -> None:
    scn.ngeom = 0
    for j in range(len(J)):
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.03, 0, 0]),
                            J[j], np.eye(3).flatten(), np.array([0.2, 0.7, 1.0, 1.0]))
        scn.ngeom += 1
    for j, p in enumerate(PARENTS):
        if p < 0:
            continue
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).flatten(), np.array([0.9, 0.9, 0.9, 0.8]))
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, J[p], J[j])
        scn.ngeom += 1
SMOOTH_SIGMA_S = 0.04   # saved takes only; the raw tape keeps every sample


def build_view_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec.from_file(str(X2_XML))
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], rgba=[0.35, 0.35, 0.4, 1])
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    m = spec.compile()
    return m, mujoco.MjData(m)


def resample_smooth(t: np.ndarray, q: np.ndarray, sigma_s: float = SMOOTH_SIGMA_S) -> tuple[np.ndarray, np.ndarray]:
    """Irregular device-rate qpos -> uniform DENSE_FPS, Gaussian-smoothed (IK jitter)."""
    tu = np.arange(0.0, t[-1], 1.0 / DENSE_FPS)
    qu = np.stack([np.interp(tu, t, q[:, j]) for j in range(q.shape[1])], axis=1)
    sig = sigma_s * DENSE_FPS
    k = np.arange(-int(3 * sig), int(3 * sig) + 1)
    w = np.exp(-0.5 * (k / sig) ** 2)
    w /= w.sum()
    pad = np.pad(qu, ((len(k) // 2, len(k) // 2), (0, 0)), mode="edge")
    qs = np.stack([np.convolve(pad[:, j], w, mode="valid") for j in range(q.shape[1])], axis=1)
    qs[:, 3:7] /= np.linalg.norm(qs[:, 3:7], axis=1, keepdims=True)
    return tu, qs


class Take:
    def __init__(self, takes_dir: Path):
        self.takes_dir = takes_dir
        self.active = False
        self.count = 0

    def start(self) -> None:
        self.active, self.raw, self.t, self.q = True, [], [], []
        print("● REC")

    def add(self, row: dict, qpos: np.ndarray | None) -> None:
        self.raw.append(row)
        self.t.append(row["stamp_ns"] * 1e-9)
        if qpos is not None:
            self.q.append(qpos.copy())

    def stop(self) -> str:
        self.active = False
        if len(self.t) < 2:
            print("■ take too short, discarded")
            return "discarded"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = self.takes_dir / f"pico_{stamp}.npz"
        n = 2
        while out.exists():
            out = self.takes_dir / f"pico_{stamp}_{n}.npz"
            n += 1
        raw = self.takes_dir / "raw" / out.name
        raw.parent.mkdir(parents=True, exist_ok=True)
        save_tape(raw, self.raw)
        self.count += 1
        dur = self.t[-1] - self.t[0]
        if len(self.q) != len(self.t):   # skeleton-only (or retarget not calibrated for all of it)
            print(f"■ saved raw tape raw/{out.name} ({dur:.1f} s, {len(self.t)} samples)")
            return f"raw/{out.name}"
        t, q = resample_smooth(np.asarray(self.t) - self.t[0], np.asarray(self.q))
        np.savez_compressed(out, t=t, q=q[:, 7:], joint_names=np.array(WHOLE_BODY_JOINT_NAMES),
                            root_pos=q[:, :3], root_quat_wxyz=q[:, 3:7])
        print(f"■ saved {out.name} ({t[-1]:.1f} s, {len(t)} frames) + raw tape")
        return out.name


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tape", type=Path, nargs="+", default=None,
                    help="replay raw Pico tape(s) instead of the live headset; several play in a loop")
    ap.add_argument("--takes-dir", type=Path, default=Path("halloween/takes"))
    ap.add_argument("--headless", type=float, default=None, metavar="SECONDS",
                    help="(with --tape) no viewer: retarget for SECONDS and record it as one take")
    ap.add_argument("--skeleton-only", action="store_true",
                    help="show and record the raw Pico skeleton only (no retarget, no robot)")
    ap.add_argument("--rec-hold", type=float, default=0.0, metavar="SECONDS",
                    help="how long X / Y must be held to start / stop (gwbc-supermimic uses 0.8)")
    args = ap.parse_args()

    tapes = args.tape or []
    playing = {"i": 0}
    source = TapeSource(tapes[0]) if tapes else LiveSource()
    rt = X2Retargeter()
    if tapes:
        rt.lowest_foot_z = tape_lowest_foot_z(tapes[0])
    assert [rt.model.joint(rt.model.dof_jntid[i]).name for i in range(6, rt.model.nv)] == WHOLE_BODY_JOINT_NAMES
    take = Take(args.takes_dir)
    state = {"last": None, "prev_buttons": np.zeros(6, np.uint8), "msg": "", "qpos": None,
             "floor": None}

    def update() -> None:
        row = source.latest()
        if row is None or row["stamp_ns"] == state["last"]:
            return
        state["last"] = row["stamp_ns"]
        edge = (row["buttons"] > 0) & (state["prev_buttons"] == 0)
        state["prev_buttons"] = row["buttons"]
        # Buttons on every sample (recording itself is X/Y long-press in RecordControl,
        # run from the viewer loop; the recorder samples at device rate in LiveSource).
        live = isinstance(source, LiveSource)   # a tape replays its button presses too: no cues for those
        if edge[0]:  # A: recalibrate on the next rest pose
            rt.height_scale = None
            state["msg"] = "recalibrating: stand straight, arms hanging"
            if live:
                play_cue("recalibrating")
        if edge[1]:  # B: re-level the skeleton floor on the next body sample
            state["floor"] = None
            if live:
                play_cue("floor_reset")
        if not row["body_ok"]:
            state["msg"] = "no body tracking: check the trackers / Full body mode"
            return
        if isinstance(source, LiveSource) and not source.body_fresh():
            state["msg"] = ("body stream FROZEN: tracker panel -> Calibrate (all trackers), "
                            "re-enter the VR scene")
        if state.get("body") is not None and np.array_equal(row["body"], state["body"]):
            return   # controllers update faster than the body solve: nothing new to draw
        state["body"] = row["body"]
        # Skeleton floor: set from the first frame, and again whenever B is pressed with the feet flat.
        # Never a running minimum (one glitchy low frame left the skeleton floating for good) and
        # never per frame (that would hide raised feet).
        fr = body_to_frame(row["body"])
        foot_z = [fr[f][0][2] for f in ("Left_Foot", "Right_Foot")]
        if state["floor"] is None:
            state["floor"] = min(foot_z) - FOOT_JOINT_ABOVE_SOLE
            state["msg"] = "floor set at your feet"
        state["feet"] = [z - state["floor"] - FOOT_JOINT_ABOVE_SOLE for z in foot_z]
        if args.skeleton_only:
            if not state["msg"].startswith(("floor", "body stream")):
                state["msg"] = "skeleton only (B = feet flat -> set floor)"
            return
        if not rt.calibrated:
            frame = body_to_frame(row["body"])
            problem = standing_problem(frame)
            if problem or not is_rest_pose(frame):
                state["msg"] = problem or "calibrate: let your arms hang"
                return
            rt.calibrate(row["body"])
            state["msg"] = f"calibrated (height ratio {rt.height_scale:.2f})"
            if isinstance(source, LiveSource):
                play_cue("calibrated")
        state["qpos"] = rt.step(row["body"])
        if take.active:   # headless tape re-retarget only; live recording is the raw full session
            take.add(row, state["qpos"])

    if args.headless is not None:
        assert args.tape, "--headless needs --tape"
        source.restart()
        take.start()
        t_end = time.perf_counter() + args.headless
        while time.perf_counter() < t_end and not source.finished:
            update()
            time.sleep(0.002)
        if take.active:
            take.stop()
        return

    m, d = build_view_model()
    if args.skeleton_only:  # park the robot out of the way
        d.qpos[1] = -1.5
        mujoco.mj_forward(m, d)
    keys: list[int] = []
    rec = (RecordControl(source, args.takes_dir / "raw", hold_s=args.rec_hold)
           if isinstance(source, LiveSource) else None)
    if isinstance(source, TapeSource):
        source.restart()
    try:
        with mujoco.viewer.launch_passive(m, d, key_callback=keys.append) as viewer:
            viewer.cam.lookat[:] = (0, 0, 0.8)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.0, 160, -10
            while viewer.is_running():
                if tapes and source.finished:   # next tape in the loop; its first frame sets the floor
                    playing["i"] = (playing["i"] + 1) % len(tapes)
                    source = TapeSource(tapes[playing["i"]])
                    rt.lowest_foot_z = tape_lowest_foot_z(tapes[playing["i"]])
                    rt.height_scale = None   # recalibrate on the new tape's first rest pose, against its floor
                    state.update(last=None, body=None, floor=None)
                    print(f"[replay] {tapes[playing['i']].name}", flush=True)
                update()
                row = source.latest()
                if rec is not None and row is not None:
                    rec.tick(row["buttons"])
                while keys:
                    if keys.pop(0) == KEY_9 and rec is not None:   # keyboard stand-in: start / stop and save
                        if source.full_on:
                            rec.save()
                        else:
                            rec.start()
                with viewer.lock():
                    if state.get("body") is not None:
                        draw_skeleton(viewer.user_scn, skeleton_points(
                            state["body"], state["floor"], 0.0 if args.skeleton_only else SKELETON_OFFSET))
                    if state["qpos"] is not None and not args.skeleton_only:
                        d.qpos[:] = state["qpos"]
                        mujoco.mj_forward(m, d)
                    if rec is not None and source.full_on:
                        rec_txt = f"● REC take {rec.count + 1}: {time.time() - rec.t0_wall:.0f} s, {source.full_frames()} samples"
                    else:
                        rec_txt = "- (X to start)" if rec is not None else "-"
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                                      "source\nrecord\ntakes\nfeet (L/R)\n",
                                      f"{tapes[playing['i']].name if tapes else 'live'}\n{rec_txt}\n"
                                      f"{rec.count if rec else 0} this session\n"
                                      + ("{:+.2f} / {:+.2f} m".format(*state["feet"]) if state.get("feet") else "-")
                                      + f"\n{state['msg']}"))
                viewer.sync()
                time.sleep(0.005)
    except KeyboardInterrupt:   # without this, the SDK threads keep the process alive after Ctrl-C
        pass
    if rec is not None and source.full_on:   # window closed or Ctrl-C mid-record: keep it
        rec.save()
        time.sleep(2.0)   # let the background write finish
    source.close()


if __name__ == "__main__":
    main()
