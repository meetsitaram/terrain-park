"""Pico 24-joint body -> X2 (root pose + 31 joints) via morph + two-stage mink IK.

Ported from gwbc-supermimic (read-only source):
  * gear_sonic/scripts/pico_tape_to_x2_gmr.py      -- Unity transform, segment
    morph, arm-plane frames, elbow posture task
  * gear_sonic/scripts/tools/build_gmr_x2_asset.py -- X2 mocap model (dummy toe
    bodies, 4 ms timestep), IK table derived from GMR's xrobot_to_g1.json,
    rest-frame arm offset calibration
  * GMR motion_retarget.py                         -- the two-stage solve loop

The IK table (``sim/gmr/xrobot_to_x2.json``) is committed; ``build_ik_config``
regenerates it from a GMR checkout. Arm offsets and the human/robot height
ratio are calibrated per session from a frame where the operator stands
relaxed with the arms hanging (``X2Retargeter.calibrate``).
"""

from __future__ import annotations

import copy
import os
import json
import sys
from pathlib import Path

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as sRot, Slerp

HERE = Path(__file__).resolve().parent
# The X2 model (MJCF + meshes, 112 MB) is not in this repo. X2_XML env: the MJCF to use; else the copy capture/setup.sh puts in
# the venv (<venv>/share/x2); else agibot-x2-record-and-replay's sim/x2_ultra.xml (X2_RECORDER env or a sibling folder of this
# repo, as tools/_x2.py), else the worktree ~/Projects/x2-pico-capture.
def _find_x2_xml() -> Path:
    c = [os.environ.get("X2_XML"), Path(sys.prefix) / "share" / "x2" / "x2_ultra.xml",
         os.path.join(os.environ.get("X2_RECORDER", ""), "sim", "x2_ultra.xml") if os.environ.get("X2_RECORDER") else None,
         HERE.parents[2] / "agibot-x2-record-and-replay" / "sim" / "x2_ultra.xml", HERE.parents[2] / "agitbot-x2-record-and-replay" / "sim" / "x2_ultra.xml",
         Path.home() / "Projects" / "x2-pico-capture" / "sim" / "x2_ultra.xml"]
    for x in c:
        if x and Path(x).exists():
            return Path(x)
    raise FileNotFoundError("X2 model not found: run capture/setup.sh, or set X2_XML to x2_ultra.xml (with its meshes folder beside it)")
X2_XML = _find_x2_xml()
IK_CONFIG = HERE.parent / "config" / "xrobot_to_x2.json"

JOINT_NAMES = [
    "Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee",
    "Spine2", "Left_Ankle", "Right_Ankle", "Spine3", "Left_Foot",
    "Right_Foot", "Neck", "Left_Collar", "Right_Collar", "Head",
    "Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow",
    "Left_Wrist", "Right_Wrist", "Left_Hand", "Right_Hand",
]
_J = {n: i for i, n in enumerate(JOINT_NAMES)}

# Unity (left-handed Y-up) -> right-handed Z-up (XRobotStreamer convention).
_M_UNITY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
_Q_UNITY = sRot.from_matrix(_M_UNITY)

TOE_POS = [0.12, 0.0, -0.06]   # dummy toe body inside each ankle_roll link
FOOT_TARGET_Z = 0.018          # toe body height above the sole when standing flat
FOOT_ROLL_MAX = np.sin(np.radians(10))   # foot out of the knee plane the ankle roll can still give
FOOT_JOINT_H = 0.03            # Pico Foot joint above the floor, foot flat
FLOOR_BELOW_MIN = 0.02         # lower floors than this under the calibration feet are tracking noise, not a step down
LEG_TO_PELVIS_H = 0.965        # standing pelvis height / (pelvis-hip + thigh + shin), Pico, 16 tapes
FLAT_BAND = 0.08               # ankle this high above its flat height -> human foot pitch
MOCAP_TIMESTEP = 0.004        # mink integrates by opt.timestep; 1 ms lags fast folds

# Human joint -> (parent, robot segment): human directions, robot lengths.
# Legs are built separately (``_morph_leg``).
MORPH_CHAIN = [
    ("Spine3", "Pelvis", "torso"), ("Head", "Pelvis", "head"),
    ("Left_Shoulder", "Spine3", "left_clavicle"), ("Right_Shoulder", "Spine3", "right_clavicle"),
    ("Left_Elbow", "Left_Shoulder", "left_upper"), ("Right_Elbow", "Right_Shoulder", "right_upper"),
    ("Left_Wrist", "Left_Elbow", "left_fore"), ("Right_Wrist", "Right_Elbow", "right_fore"),
]


# ── Model ────────────────────────────────────────────────────────────────────


def build_mocap_model(xml: Path = X2_XML) -> mujoco.MjModel:
    """X2 MJCF with dummy toe bodies and a coarser timestep, for kinematics only."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.option.timestep = MOCAP_TIMESTEP
    for side in ("left", "right"):
        spec.body(f"{side}_ankle_roll_link").add_body(name=f"{side}_toe_link", pos=TOE_POS)
    return spec.compile()


def measure_segments(model: mujoco.MjModel) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def p(name):
        return data.xpos[model.body(name).id].copy()

    seg = {}
    pel = p("pelvis")
    for s in ("left", "right"):
        # Leg from the real hip pivot (hip_roll_link, at pelvis height):
        # hip_yaw_link sits 14 cm DOWN the thigh, so chaining the thigh off it
        # (as before) shortened the thigh to 18 cm and dropped the knee -- a
        # lifted leg's knee/toe targets landed 15 cm low and 14 cm short.
        seg[f"{s}_hip_off"] = p(f"{s}_hip_roll_link") - pel
        seg[f"{s}_hip_yaw_along"] = np.linalg.norm(p(f"{s}_hip_yaw_link") - p(f"{s}_hip_roll_link"))
        seg[f"{s}_thigh"] = np.linalg.norm(p(f"{s}_knee_link") - p(f"{s}_hip_roll_link"))
        seg[f"{s}_shin"] = np.linalg.norm(p(f"{s}_ankle_pitch_link") - p(f"{s}_knee_link"))
        seg[f"{s}_foot"] = np.linalg.norm(p(f"{s}_toe_link") - p(f"{s}_ankle_pitch_link"))
        # functional arm lengths from shoulder PITCH (top of the arm); clavicle
        # from the torso, not the pelvis (else the arm chain sags ~17 cm)
        seg[f"{s}_clavicle"] = np.linalg.norm(p(f"{s}_shoulder_pitch_link") - p("torso_link"))
        seg[f"{s}_upper"] = np.linalg.norm(p(f"{s}_elbow_link") - p(f"{s}_shoulder_pitch_link"))
        # forearm to the wrist CENTRE (pitch/roll joints), not wrist_yaw_link
        # halfway down it: the 12 cm "forearm" vs the human's 32 cm swung the
        # shoulder->hand direction 16 deg off the human's (hands drifted back)
        seg[f"{s}_fore"] = np.linalg.norm(p(f"{s}_wrist_pitch_link") - p(f"{s}_elbow_link"))
    seg["torso"] = np.linalg.norm(p("torso_link") - pel)
    seg["head"] = np.linalg.norm(p("head_pitch_link") - pel)
    seg["pelvis_h"] = pel[2] - min(p("left_toe_link")[2], p("right_toe_link")[2])
    foot = p("left_toe_link") - p("left_ankle_pitch_link")
    seg["foot_pitch"] = float(np.arcsin(-foot[2] / np.linalg.norm(foot)))   # ankle->toe, sole flat
    seg["ankle_h"] = float(p("left_ankle_pitch_link")[2] - p("left_toe_link")[2]) + FOOT_TARGET_Z
    # Shoulders are PLACED from the robot's rest geometry (pelvis frame), not
    # chained off the spine: X2's torso_link->shoulder vector is mostly UP,
    # a human Spine3->Shoulder vector mostly SIDEWAYS, so chaining put the
    # shoulders far out and low and every arm target 10-20 cm off.
    for s in ("left", "right"):
        seg[f"{s}_shoulder_off"] = p(f"{s}_shoulder_pitch_link") - pel
    seg["torso_off"] = p("torso_link") - pel
    return seg


# ── Human frames ─────────────────────────────────────────────────────────────


def body_to_frame(body: np.ndarray) -> dict:
    """(24, 7) Unity [x y z qx qy qz qw] -> {joint: [pos, quat_wxyz]} in Z-up."""
    frame = {}
    for j, name in enumerate(JOINT_NAMES):
        pos = _M_UNITY @ body[j, :3].astype(np.float64)
        quat = (_Q_UNITY * sRot.from_quat(body[j, [3, 4, 5, 6]].astype(np.float64))).as_quat(scalar_first=True)
        frame[name] = [pos, quat]
    return frame


def arm_plane_frames(S, E, W, lat_ref):
    """(upper-arm, forearm) frames as wxyz quats: x = segment, y = arm-plane normal.

    The plane normal is kept on the outward side of ``lat_ref`` (it flips sign
    between curls and reaches otherwise); a near-straight arm uses lat_ref."""
    u = (E - S) / max(np.linalg.norm(E - S), 1e-9)
    w = (W - E) / max(np.linalg.norm(W - E), 1e-9)
    n = np.cross(u, w)
    if np.linalg.norm(n) < 0.15:
        n = lat_ref - u * np.dot(lat_ref, u)
        if np.linalg.norm(n) < 1e-6:
            n = np.array([0.0, 1.0, 0.0])
    n = n / np.linalg.norm(n)
    if np.dot(n, lat_ref) < 0:
        n = -n

    def frame(x):
        z = np.cross(x, n)
        z = z / max(np.linalg.norm(z), 1e-9)
        return sRot.from_matrix(np.stack([x, n, z], axis=1)).as_quat(scalar_first=True)

    return frame(u), frame(w), n


def _trunk_rotation(frame: dict) -> np.ndarray:
    """Human upper-trunk orientation (x forward, y left, z up) from joint positions."""
    up = np.asarray(frame["Neck"][0]) - np.asarray(frame["Pelvis"][0])
    up = up / max(np.linalg.norm(up), 1e-9)
    lat = np.asarray(frame["Left_Shoulder"][0]) - np.asarray(frame["Right_Shoulder"][0])
    lat = lat - up * np.dot(lat, up)
    lat = lat / max(np.linalg.norm(lat), 1e-9)
    return np.stack([np.cross(lat, up), lat, up], axis=1)


def _morph_leg(frame: dict, seg: dict, out: dict, side: str) -> None:
    """Hip pivot placed on the human hip line; thigh, shin, foot along the human
    Hip->Knee, Knee->Ankle, Ankle->Foot directions with robot lengths, so knee
    flexion and thigh angle are the human's whatever the pose."""
    s = side.lower()
    lat = np.asarray(frame["Left_Hip"][0]) - np.asarray(frame["Right_Hip"][0])
    lat = lat / max(np.linalg.norm(lat), 1e-9)
    pivot = out["Pelvis"][0] + lat * seg[f"{s}_hip_off"][1]

    def unit(a, b):
        d = np.asarray(frame[b][0]) - np.asarray(frame[a][0])
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.array([0.0, 0.0, -1.0])

    thigh = unit(f"{side}_Hip", f"{side}_Knee")
    knee = pivot + thigh * seg[f"{s}_thigh"]
    ankle = knee + unit(f"{side}_Knee", f"{side}_Ankle") * seg[f"{s}_shin"]
    out[f"{side}_Hip"] = [pivot + thigh * seg[f"{s}_hip_yaw_along"], frame[f"{side}_Hip"][1]]
    out[f"{side}_Knee"] = [knee, frame[f"{side}_Knee"][1]]
    out[f"{side}_Ankle"] = [ankle, frame[f"{side}_Ankle"][1]]
    foot = unit(f"{side}_Ankle", f"{side}_Foot")
    out[f"{side}_Foot"] = [ankle + foot * seg[f"{s}_foot"], frame[f"{side}_Foot"][1]]
    # Lifted foot direction: X2 has no ankle yaw and +-15 deg ankle roll, so
    # the foot must (nearly) lie in the knee-hinge plane. Pico's toe-out put
    # the toe target outside it and the 100-weight toe then straightened or
    # twisted the knee. Hinge axis from the bent knee, the hip line when the
    # leg is straight. Used by _plant_foot once the foot is off the floor.
    shin = unit(f"{side}_Knee", f"{side}_Ankle")
    hinge = np.cross(thigh, shin)
    k = np.clip(np.linalg.norm(hinge) / np.sin(np.radians(20)), 0.0, 1.0)
    hinge = k * hinge / max(np.linalg.norm(hinge), 1e-9) * np.sign(np.dot(hinge, lat) + 1e-9) + (1 - k) * lat
    hinge = hinge - shin * np.dot(hinge, shin)
    hinge = hinge / max(np.linalg.norm(hinge), 1e-9)
    dn = np.dot(foot, hinge)
    lifted = foot - hinge * (dn - np.clip(dn, -FOOT_ROLL_MAX, FOOT_ROLL_MAX))
    out[f"{side}_FootLifted"] = [lifted / max(np.linalg.norm(lifted), 1e-9), None]


# Foot spacing (user, 2026-11-28: "even though my feet are touching each other at some points, the x2 feet are still wide apart -
# this can impact when stepping stones are small"). X2's hips are 0.27 m apart (a person's ~0.18), so human leg directions on robot
# hips keep the feet wide. The feet's sideways half-gap is mapped by stance instead: the person's calibration stance -> the robot's
# (hip_off), feet together (HUM_FOOT_HALF_MIN, foot half-width) -> robot feet just apart (ROBOT_FOOT_HALF_MIN), linear between and
# beyond; ankle and foot targets shift sideways (the IK bends the hip roll, which allows 13.5 deg inward).
HUM_FOOT_HALF_MIN = 0.05
ROBOT_FOOT_HALF_MIN = 0.07


def _foot_spacing(frame: dict, seg: dict, out: dict) -> None:
    # optional (user: "i like the wide feet apart stance ... we can do two different retargets one with feet wide apart and another
    # with feet close to each other like the human stance"): X2_FOOT_SPACING=human turns it on; default keeps the wide stance
    hum_neutral = seg.get("hum_foot_half")
    if not hum_neutral or os.environ.get("X2_FOOT_SPACING", "wide") != "human":
        return
    lat = np.asarray(frame["Left_Hip"][0]) - np.asarray(frame["Right_Hip"][0])
    lat[2] = 0.0; lat = lat / max(np.linalg.norm(lat), 1e-9)
    h_half = 0.5 * float(np.dot(np.asarray(frame["Left_Foot"][0]) - np.asarray(frame["Right_Foot"][0]), lat))
    r_neutral = abs(float(seg["left_hip_off"][1]))
    k = (r_neutral - ROBOT_FOOT_HALF_MIN) / max(hum_neutral - HUM_FOOT_HALF_MIN, 1e-3)
    want = ROBOT_FOOT_HALF_MIN + (h_half - HUM_FOOT_HALF_MIN) * k
    have = 0.5 * float(np.dot(out["Left_Foot"][0] - out["Right_Foot"][0], lat))
    shift = 0.5 * (want - have) if h_half > 0 else 0.0          # crossed feet: leave as is
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        for j in ("Ankle", "Foot"):
            out[f"{side}_{j}"][0] = out[f"{side}_{j}"][0] + sg * shift * lat


def morph_frame(frame: dict, seg: dict, height_scale: float, prev_normals: dict) -> dict:
    """Robot segment lengths along human directions; arm rotations rebuilt from geometry."""
    out = {"Pelvis": [np.asarray(frame["Pelvis"][0]) * height_scale, frame["Pelvis"][1]]}
    for side in ("Left", "Right"):
        _morph_leg(frame, seg, out, side)
    _foot_spacing(frame, seg, out)
    trunk = _trunk_rotation(frame)
    for joint, parent, key in MORPH_CHAIN:
        if joint in ("Left_Shoulder", "Right_Shoulder"):
            off = seg[f"{joint.split('_')[0].lower()}_shoulder_off"]
            out[joint] = [out["Pelvis"][0] + trunk @ off, frame[joint][1]]
            continue
        d = np.asarray(frame[joint][0]) - np.asarray(frame[parent][0])
        n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else np.array([0.0, 0.0, -1.0])
        out[joint] = [out[parent][0] + d * seg[key], frame[joint][1]]
    lat = np.asarray(frame["Left_Shoulder"][0]) - np.asarray(frame["Right_Shoulder"][0])
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        ref = prev_normals.get(side, lat * sgn)   # temporally coherent normal sign
        q_up, q_fore, n_used = arm_plane_frames(*(np.asarray(frame[f"{side}_{j}"][0])
                                                  for j in ("Shoulder", "Elbow", "Wrist")), ref)
        prev_normals[side] = n_used
        out[f"{side}_Shoulder"][1] = q_up
        out[f"{side}_Elbow"][1] = q_fore
    return out


def standing_problem(frame: dict) -> str | None:
    """Why this frame can't calibrate (height ratio + floor), or None if standing straight.

    Calibrating seated set the floor at chair height and the height ratio from
    a ~0.5 m 'leg', which stretched the robot."""
    feet = min(frame["Left_Foot"][0][2], frame["Right_Foot"][0][2])
    if frame["Pelvis"][0][2] - feet < 0.5 * (frame["Head"][0][2] - feet):
        return "stand up straight to calibrate"
    for side in ("Left", "Right"):
        h, k, f = (np.asarray(frame[f"{side}_{j}"][0]) for j in ("Hip", "Knee", "Foot"))
        u, v = h - k, f - k
        if np.degrees(np.arccos(np.clip(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9), -1, 1))) < 150:
            return "straighten your legs to calibrate"
    return None


def is_rest_pose(frame: dict, slack: float = 0.25) -> bool:
    """Arms hanging: both wrists no higher than `slack` above the pelvis joint.

    Pico's pelvis joint sits near the hip line, and relaxed hands holding
    controllers end up 15-20 cm above it, so strictly "below the pelvis" never
    triggers live."""
    return max(frame["Left_Wrist"][0][2], frame["Right_Wrist"][0][2]) < frame["Pelvis"][0][2] + slack


# ── Retargeter ───────────────────────────────────────────────────────────────


class X2Retargeter:
    """Stateful per-frame solver (warm-started from the previous frame)."""

    def __init__(self, config_path: Path = IK_CONFIG, iters: int = 2, damping: float = 0.5):
        self.model = build_mocap_model()
        self.seg = measure_segments(self.model)
        self.base_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.iters = iters
        self.damping = damping
        self.height_scale: float | None = None
        self.ground_z: float | None = None
        # Lowest Pico Foot joint height (human, Z-up) of the whole motion, when known ahead (a tape). Feet are kept
        # above the floor, so a stair descent calibrated on the top step would stop its feet there and kneel; with
        # this set, calibration puts the floor at the lowest level instead (floor_below: human m under the feet).
        self.lowest_foot_z: float | None = None
        self.floor_below = 0.0
        self._normals: dict = {}
        self._build(self.base_cfg)

    @property
    def calibrated(self) -> bool:
        return self.height_scale is not None

    def _build(self, cfg: dict) -> None:
        self.cfg = cfg
        self.configuration = mink.Configuration(self.model)
        self.limits = [mink.ConfigurationLimit(self.model)]
        self.tasks: list[list] = [[], []]
        self.task_of: list[dict] = [{}, {}]
        self.pos_off: dict = {}
        self.rot_off: dict = {}
        for k, table in enumerate(("ik_match_table1", "ik_match_table2")):
            for link, (human, pw, rw, pos_off, rot_off) in cfg[table].items():
                if pw == 0 and rw == 0:
                    continue
                task = mink.FrameTask(frame_name=link, frame_type="body", position_cost=pw,
                                      orientation_cost=rw, lm_damping=1)
                self.tasks[k].append(task)
                self.task_of[k][human] = task
                if k == 0:  # GMR applies table-1 offsets to both stages
                    self.pos_off[human] = np.asarray(pos_off, dtype=np.float64)
                    self.rot_off[human] = sRot.from_quat(rot_off, scalar_first=True)
        # Elbow flex pinned to the human's elbow angle (the one convention-free
        # arm quantity), appended to both stages.
        cost = np.zeros(self.model.nv)
        self._elbow_q = {s: self.model.jnt_qposadr[self.model.joint(f"{s.lower()}_elbow_joint").id]
                         for s in ("Left", "Right")}
        for s in ("Left", "Right"):
            cost[self.model.jnt_dofadr[self.model.joint(f"{s.lower()}_elbow_joint").id]] = 8.0
        self.posture = mink.PostureTask(self.model, cost=cost)
        for tasks in self.tasks:
            tasks.append(self.posture)
        self.scale_keys = set(cfg["human_scale_table"])

    def calibrate(self, body: np.ndarray, warmup: int = 20, floor_z: float | None = None) -> None:
        """Rest sample (standing, arms hanging) -> height ratio + arm rot offsets.

        Then solves the rest pose a few times so the first live frame starts
        converged instead of jumping from the zero pose.

        ``floor_z`` (human floor height, Z-up = Unity y, m) calibrates from ANY
        pose, e.g. seated: the height ratio then comes from the leg segment
        lengths (pose-independent) and the floor is the given one."""
        frame = body_to_frame(body)
        if floor_z is None:
            hum_pelvis_h = frame["Pelvis"][0][2] - min(frame["Left_Foot"][0][2], frame["Right_Foot"][0][2])
            if hum_pelvis_h < 0.4:
                raise ValueError(f"implausible pelvis height {hum_pelvis_h:.2f} m: stand up straight")
        else:
            hum_pelvis_h = LEG_TO_PELVIS_H * np.mean([
                sum(np.linalg.norm(np.asarray(frame[b][0]) - np.asarray(frame[a][0]))
                    for a, b in (("Pelvis", f"{s}_Hip"), (f"{s}_Hip", f"{s}_Knee"), (f"{s}_Knee", f"{s}_Foot")))
                for s in ("Left", "Right")])
        self.height_scale = float(self.seg["pelvis_h"] / hum_pelvis_h)
        lat = np.asarray(frame["Left_Hip"][0]) - np.asarray(frame["Right_Hip"][0]); lat[2] = 0.0; lat = lat / max(np.linalg.norm(lat), 1e-9)
        self.seg["hum_foot_half"] = max(0.5 * float(np.dot(np.asarray(frame["Left_Foot"][0]) - np.asarray(frame["Right_Foot"][0]), lat)), HUM_FOOT_HALF_MIN + 0.02)
        # standing: re-taken from the first solved (rest) frame; else from the
        # given floor (Pico Foot joint ~3 cm above it when flat)
        self.ground_z = None if floor_z is None else (floor_z + FOOT_JOINT_H) * self.height_scale - FOOT_TARGET_Z
        drop = (0.0 if self.lowest_foot_z is None
                else min(frame["Left_Foot"][0][2], frame["Right_Foot"][0][2]) - self.lowest_foot_z)
        self.floor_below = drop if floor_z is None and drop > FLOOR_BELOW_MIN else 0.0

        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        yaw = sRot.from_quat(frame["Pelvis"][1], scalar_first=True).as_euler("zyx")[0]
        r_yaw = sRot.from_euler("z", yaw)
        cfg = copy.deepcopy(self.base_cfg)

        def set_offset(link: str, human_q) -> None:
            r_link = sRot.from_quat(data.xquat[self.model.body(link).id], scalar_first=True)
            off = (sRot.from_quat(human_q, scalar_first=True).inv() * r_yaw * r_link).as_quat(scalar_first=True)
            for tbl in ("ik_match_table1", "ik_match_table2"):
                if link in cfg[tbl]:
                    cfg[tbl][link][4] = [float(v) for v in off]

        lat = frame["Left_Shoulder"][0] - frame["Right_Shoulder"][0]
        for side, sgn in (("Left", -1.0), ("Right", 1.0)):
            q_up, q_fore, _ = arm_plane_frames(*(frame[f"{side}_{j}"][0] for j in ("Shoulder", "Elbow", "Wrist")),
                                               lat * sgn)
            set_offset(f"{side.lower()}_shoulder_yaw_link", q_up)
            set_offset(f"{side.lower()}_elbow_link", q_fore)
            set_offset(f"{side.lower()}_wrist_pitch_link", frame[f"{side}_Wrist"][1])
        set_offset("head_pitch_link", frame["Head"][1])
        self._normals = {}
        self._build(cfg)
        for _ in range(warmup):
            self.step(body)

    def _targets(self, frame: dict) -> dict:
        """GMR update_targets: root-relative scale table, local offsets, feet to ground."""
        root_pos = frame["Pelvis"][0]
        out = {}
        for name in self.scale_keys:
            pos, quat = frame[name]
            s = self.cfg["human_scale_table"][name]
            p = s * root_pos if name == "Pelvis" else (pos - root_pos) * s + root_pos * self.cfg["human_scale_table"]["Pelvis"]
            if name in self.rot_off:
                r = sRot.from_quat(quat, scalar_first=True) * self.rot_off[name]
                quat = r.as_quat(scalar_first=True)
                p = p + r.apply(self.pos_off[name])
            out[name] = [p, quat]
        # Ground ONCE (fixed at calibration), not per frame like GMR: per-frame
        # grounding pins the lowest foot to the floor and erases jumps, lifted
        # legs and hanging moves.
        if self.ground_z is None:
            self.ground_z = (min(v[0][2] for k, v in out.items() if "Foot" in k) - FOOT_TARGET_Z
                             - self.floor_below * self.height_scale)
        for v in out.values():
            v[0] = v[0] - np.array([0.0, 0.0, self.ground_z])
        for side in ("Left", "Right"):
            if f"{side}_Ankle" in out:
                foot = out[f"{side}_Foot"]
                foot[1] = self._plant_foot(out[f"{side}_Ankle"][0], foot[0], foot[1],
                                           frame[f"{side}_FootLifted"][0], side.lower())
        return out

    def _plant_foot(self, ankle: np.ndarray, toe: np.ndarray, quat: np.ndarray, lifted: np.ndarray,
                    side: str) -> np.ndarray:
        """Sole flat near the floor, human foot (in the knee plane) once lifted; nothing below the floor.

        Pico's Ankle->Foot pitch wanders 12-40 deg and its foot roll up to
        ~12 deg while the foot is planted (no foot tracker), which tilted the
        robot sole 10-15 deg on the floor. Returns the toe rotation target."""
        ankle[2] = max(ankle[2], self.seg["ankle_h"])
        w = np.clip((ankle[2] - self.seg["ankle_h"]) / FLAT_BAND, 0.0, 1.0)
        d = toe - ankle
        horiz = np.array([d[0], d[1], 0.0])
        nh = np.linalg.norm(horiz)
        d = lifted
        if nh > 1e-6:
            p = self.seg["foot_pitch"]
            flat = horiz / nh * np.cos(p) - np.array([0.0, 0.0, np.sin(p)])
            d = w * lifted + (1 - w) * flat
            d = d / max(np.linalg.norm(d), 1e-9)
        toe[:] = ankle + d * self.seg[f"{side}_foot"]
        toe[2] = max(toe[2], FOOT_TARGET_Z)
        r = sRot.from_quat(quat, scalar_first=True)
        r_flat = sRot.from_euler("z", r.as_euler("zyx")[0])   # heading only (toe frame = world at rest)
        return Slerp([0.0, 1.0], sRot.concatenate([r_flat, r]))(w).as_quat(scalar_first=True)

    def step(self, body: np.ndarray) -> np.ndarray:
        """One Pico body sample (24, 7, Unity) -> mocap qpos (7 root + 31 joints)."""
        assert self.calibrated, "call calibrate() with a rest frame first"
        frame = morph_frame(body_to_frame(body), self.seg, self.height_scale, self._normals)
        q = self.configuration.q.copy()
        for side in ("Left", "Right"):
            S, E, W = (np.asarray(frame[f"{side}_{j}"][0]) for j in ("Shoulder", "Elbow", "Wrist"))
            u, v = S - E, W - E
            c = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
            q[self._elbow_q[side]] = np.clip(-(np.pi - np.arccos(np.clip(c, -1, 1))), -2.35, 0.0)
        self.posture.set_target(q)
        targets = self._targets(frame)
        for k in range(2):
            for human, task in self.task_of[k].items():
                pos, quat = targets[human]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat), pos))
        dt = self.model.opt.timestep
        for _ in range(self.iters):
            for tasks in self.tasks:
                err = self._error(tasks)
                for _ in range(10):
                    vel = mink.solve_ik(self.configuration, tasks, dt, "daqp", self.damping, limits=self.limits)
                    self.configuration.integrate_inplace(vel, dt)
                    new = self._error(tasks)
                    if err - new <= 1e-3:
                        break
                    err = new
        return self.configuration.q.copy()

    def _error(self, tasks) -> float:
        return float(np.linalg.norm(np.concatenate([t.compute_error(self.configuration) for t in tasks])))


# ── IK table generation (one-off; output is committed) ───────────────────────

# G1 link -> X2 link for rows transferred from GMR's xrobot_to_g1.json.
_LINK_MAP = {n: n for n in (
    "pelvis", "left_hip_yaw_link", "right_hip_yaw_link", "left_knee_link", "right_knee_link",
    "left_toe_link", "right_toe_link", "torso_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link")}
_LINK_MAP.update({f"{s}_wrist_yaw_link": f"{s}_wrist_pitch_link" for s in ("left", "right")})
ANKLE_WEIGHT = 30
_WEIGHTS = {  # x2 link -> (pos_weight, rot_weight), both stages
    "left_wrist_pitch_link": (15, 0), "right_wrist_pitch_link": (15, 0),
    "left_elbow_link": (5, 0), "right_elbow_link": (5, 0),
    # off: a position target here is wrong (the human Shoulder joint is the
    # TOP of the arm, ~10 cm above shoulder_yaw_link), and the arm-plane
    # rotation target fought the wrist/elbow positions -- dropping it cut the
    # wrist error 10.6 -> 3.7 cm on session seg01. Elbow + wrist positions
    # already fix the arm plane.
    "left_shoulder_yaw_link": (0, 0), "right_shoulder_yaw_link": (0, 0),
    # Legs by POSITION (hip_yaw, knee, ankle, toe from the morphed chain), not
    # by the G1/XRobot joint-rotation convention: the Pico knee quaternion is
    # ~straight while its skeleton is bent, so the rotation targets held the
    # robot knee 11-15 deg straighter than the human in every tape.
    "left_hip_yaw_link": (50, 0), "right_hip_yaw_link": (50, 0),
    "left_knee_link": (50, 0), "right_knee_link": (50, 0),
}


def build_ik_config(gmr_root: Path, out: Path = IK_CONFIG) -> Path:
    """Derive the X2 table from GMR's G1 one: offset_x2 = offset_g1 * R_g1_rest^-1 * R_x2_rest."""
    g1_json = json.loads((gmr_root / "general_motion_retargeting/ik_configs/xrobot_to_g1.json").read_text())

    def rest_quats(model):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return {model.body(b).name: data.xquat[b].copy() for b in range(model.nbody)}

    g1_rest = rest_quats(mujoco.MjModel.from_xml_path(str(gmr_root / "assets/unitree_g1/g1_mocap_29dof.xml")))
    x2_rest = rest_quats(build_mocap_model())

    def remap(table: dict) -> dict:
        res = {}
        for g1_link, (human, pw, rw, pos_off, rot_off) in table.items():
            x2_link = _LINK_MAP.get(g1_link)
            if x2_link is None:
                continue
            off = (sRot.from_quat(rot_off, scalar_first=True)
                   * sRot.from_quat(g1_rest[g1_link], scalar_first=True).inv()
                   * sRot.from_quat(x2_rest[x2_link], scalar_first=True))
            pw, rw = _WEIGHTS.get(x2_link, (pw, rw))
            res[x2_link] = [human, pw, rw, [0.0, 0.0, 0.0],
                            [round(float(v), 10) for v in off.as_quat(scalar_first=True)]]
        # X2-only head target, rotation only (else the 2 head DoFs drift)
        h_off = (sRot.from_quat(g1_json["ik_match_table1"]["torso_link"][4], scalar_first=True)
                 * sRot.from_quat(g1_rest["pelvis"], scalar_first=True).inv()
                 * sRot.from_quat(x2_rest["head_pitch_link"], scalar_first=True))
        res["head_pitch_link"] = ["Head", 0, 3, [0.0, 0.0, 0.0],
                                  [round(float(v), 10) for v in h_off.as_quat(scalar_first=True)]]
        # X2-only ankle targets: ankle + toe positions fix the shin AND the foot
        # pitch geometrically (no ankle target let the foot swing about the toe)
        for s in ("left", "right"):
            res[f"{s}_ankle_pitch_link"] = [f"{s.capitalize()}_Ankle", ANKLE_WEIGHT, 0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
        return res

    cfg = {
        "robot_root_name": "pelvis",
        "human_root_name": "Pelvis",
        "ground_height": 0.0,
        "human_height_assumption": 1.8,
        "use_ik_match_table1": True,
        "use_ik_match_table2": True,
        # all 1.0: the morph owns proportions; the table only filters joints
        "human_scale_table": {k: 1.0 for k in [*g1_json["human_scale_table"], "Head", "Left_Ankle", "Right_Ankle"]},
        "ik_match_table1": remap(g1_json["ik_match_table1"]),
        "ik_match_table2": remap(g1_json["ik_match_table2"]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out
