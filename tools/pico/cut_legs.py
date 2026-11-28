"""Stepping takes -> walking legs: keeps takes that walk (root path > 1.5 m) and cuts each at its turnarounds (yaw change over
100 deg within 2 s, cut at the slowest moment), keeping legs of at least 1.5 s and 1 m. For gen_stonefit.py: an out-and-back take
walks over the same spots twice, so its stances merge into a path; a leg crosses once.
    python cut_legs.py STONES_CLIPS.pkl OUT_FULL.pkl          (step 1: the walking takes, whole)
    python cut_legs.py --legs FULL_DESLID.pkl OUT_LEGS.pkl    (step 2, after deslide.py: the legs)"""
import sys, joblib, numpy as np
legs = sys.argv[1] == "--legs"; src, out = sys.argv[-2], sys.argv[-1]
C = joblib.load(src); O = {}
for n, c in C.items():
    P, Q = c["root_trans_offset"], c["root_rot"]; T = len(P)
    if not legs:
        if np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum() > 1.5:
            O[n] = c
        continue
    x, y, z, w = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]; yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    sp = np.linalg.norm(np.gradient(P[:, :2], axis=0), axis=1) * 50
    turns = []; t = 0
    while t < T - 100:
        if abs(yaw[t + 100] - yaw[t]) > np.radians(100):
            s, e = t, t + 100; turns.append(s + int(np.argmin(sp[s:e]))); t = e
        else:
            t += 10
    cuts = [0] + turns + [T - 1]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        if b - a < 75 or np.linalg.norm(P[b, :2] - P[a, :2]) < 1.0:
            continue
        O["%s_leg%d" % (n.replace("pico_from_", ""), i)] = dict(root_trans_offset=P[a:b + 1], root_rot=Q[a:b + 1], dof=c["dof"][a:b + 1], fps=50, src=n, t0_s=a / 50)
joblib.dump(O, out); print(len(O), "legs" if legs else "walking takes", "from", len(C))
