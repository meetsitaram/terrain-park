"""The crossings on flat ground, no props (the stepping rhythm without a pit), with left / right mirrors.
    python build_flat_sets.py CROSS_DESLID.pkl OUT_DIR TAG      -> OUT_DIR/<TAG>_cross_flat.pkl + _props.json"""
import json, os, sys, joblib, numpy as np
src, out, tag = sys.argv[1:4]
M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mirror", "x2_mirror_map.json"))); perm, sign = np.array(M["perm"]), np.array(M["sign"], float)
C = joblib.load(src); O, Pp = {}, {}
for n, c in C.items():
    k = "%s_cross_flat_%s" % (tag, n); O[k] = dict(c); Pp[k] = []
    P = np.array(c["root_trans_offset"]); P[:, 1] *= -1; Q = np.array(c["root_rot"]); Q[:, 0] *= -1; Q[:, 2] *= -1
    O[k + "_mir"] = dict(c, root_trans_offset=P.astype(np.float32), root_rot=Q.astype(np.float32), dof=(np.asarray(c["dof"])[:, perm] * sign).astype(np.float32)); Pp[k + "_mir"] = []
joblib.dump(O, f"{out}/{tag}_cross_flat.pkl"); json.dump(Pp, open(f"{out}/{tag}_cross_flat_props.json", "w")); print(tag, len(O), "flat crossings")
