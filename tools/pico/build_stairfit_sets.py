"""A training set from tools/fit/gen_stairfit.py --captured output: the accepted clips, their left / right mirrors, the
flight under each as solid boxes, and a meta file that says what each clip is and how clean its steps are.

    python tools/pico/build_stairfit_sets.py OUT_DIR NAME GEN_PREFIX LEGS.json --method "real-fit|generated" [--max-jvel 16]

Writes OUT_DIR/NAME.pkl (clip -> root_trans_offset, root_rot xyzw, dof in MJCF order, fps 50), NAME_props.json (clip ->
`step` boxes {center, half, yaw}: each stands on the floor (z = 0) up to its tread, the last one is the landing; meant to
be SOLID BOXES in the simulator) and NAME_meta.json (per clip: method, source take and its seconds, direction, risers,
rise / tread / width, mirrored or not, and stair_metrics.py's numbers). Mirrors are `<clip>_mir` (tools/mirror map).
Clips the generator rejected are not in the set; clips over --max-jvel are left out and printed.
"""
import argparse, json, os, sys
import numpy as np, joblib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "fit"))
import stairfit_lib as SF, stair_metrics as M

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("out_dir"); ap.add_argument("name"); ap.add_argument("gen"); ap.add_argument("legs")
ap.add_argument("--method", required=True); ap.add_argument("--max-jvel", type=float, default=16.0)
A = ap.parse_args()
MIR = json.load(open(os.path.join(HERE, "..", "mirror", "x2_mirror_map.json"))); PERM, SIGN = np.array(MIR["perm"]), np.array(MIR["sign"], float)
C = joblib.load(A.gen + ".pkl"); P = json.load(open(A.gen + "_props.json")); LEGS = json.load(open(A.legs))
REP = {a["name"]: a for a in json.load(open(A.gen + "_report.json"))["accepted"]}
kin = SF.Kin(); clips, props, meta = {}, {}, {}
for n in sorted(C):
    c, r, leg = C[n], REP[n], LEGS[REP[n]["source"]]
    m = M.measure(kin, c, P[n]); m.pop("plant_list")
    if m["max_jvel"] > A.max_jvel:
        print("left out %s: %.1f rad/s (%s)" % (n, m["max_jvel"], m["max_jvel_joint"])); continue
    base = dict(method=A.method, take=leg["take"], take_seconds=[leg["t0"], leg["t1"]], direction=r["direction"], risers=r["risers"],
                rise=r["rise"], tread=r["tread"], width=r["width"], lead_foot=leg.get("lead_foot"))
    clips[n] = dict(root_trans_offset=np.asarray(c["root_trans_offset"], np.float32), root_rot=np.asarray(c["root_rot"], np.float32), dof=np.asarray(c["dof"], np.float32), fps=50)
    props[n] = P[n]; meta[n] = dict(base, mirrored=False, metrics=m)
    Pm = clips[n]["root_trans_offset"].copy(); Pm[:, 1] *= -1
    Qm = clips[n]["root_rot"].copy(); Qm[:, 0] *= -1; Qm[:, 2] *= -1
    cm = dict(root_trans_offset=Pm, root_rot=Qm, dof=(clips[n]["dof"][:, PERM] * SIGN).astype(np.float32), fps=50)
    pm = [dict(b, center=[b["center"][0], -b["center"][1], b["center"][2]], yaw=-b["yaw"]) for b in P[n]]
    mm = M.measure(kin, cm, pm); mm.pop("plant_list")
    clips[n + "_mir"], props[n + "_mir"], meta[n + "_mir"] = cm, pm, dict(base, mirrored=True, metrics=mm)
os.makedirs(A.out_dir, exist_ok=True); o = os.path.join(A.out_dir, A.name)
joblib.dump(clips, o + ".pkl", compress=3); json.dump(props, open(o + "_props.json", "w")); json.dump(meta, open(o + "_meta.json", "w"), indent=1)
sizes = sorted({tuple(round(x, 3) for x in b["half"]) for v in props.values() for b in v})
s = M.summary({k: v["metrics"] for k, v in meta.items()})
print("%s: %d clips (with mirrors), %.0f s, %d boxes of %d sizes" % (A.name, len(clips), sum(len(c["dof"]) for c in clips.values()) / 50, sum(len(v) for v in props.values()), len(sizes)))
print("SUMMARY", json.dumps(s))
