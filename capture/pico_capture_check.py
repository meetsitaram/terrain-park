#!/usr/bin/env python
"""Capture-quality report for raw Pico records (no SDK; reads files only).

    python scripts/pico_capture_check.py halloween/takes/raw/record_*.npz [--step-cm 8.9]

Per record: real body update rate (distinct skeletons/s, not stream samples),
dropouts, foot jitter while still, and -- with --step-cm -- the measured step
height of each foot vs the known block height plus floor drift after stepping
back down. Heights are relative to the take's first second (standing on the floor).
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from pico_mocap_lib.x2_ik import body_to_frame


def foot_heights(body: np.ndarray) -> np.ndarray:
    f = body_to_frame(body)
    return np.array([f["Left_Foot"][0][2], f["Right_Foot"][0][2], f["Pelvis"][0][2]])


def report(path: Path, step_cm: float | None) -> None:
    d = np.load(path)
    ok = d["body_ok"].astype(bool)
    t = (d["stamp_ns"] - d["stamp_ns"][0]) * 1e-9
    body = d["body"]
    new = np.r_[True, np.any(body[1:] != body[:-1], axis=(1, 2))] & ok   # distinct skeletons
    tb, bb = t[new], body[new]
    gaps = np.diff(tb)
    print(f"\n{path.name}: {t[-1]:.1f} s")
    print(f"  stream {len(t) / t[-1]:.0f} samples/s | body {len(tb) / t[-1]:.0f} updates/s"
          f" | longest body gap {gaps.max() * 1000:.0f} ms, gaps >100 ms: {(gaps > 0.1).sum()}")
    H = np.array([foot_heights(b) for b in bb])           # (N, 3) L foot, R foot, pelvis z
    base = np.median(H[tb < 1.0], axis=0)
    rel = (H - base) * 100                                 # cm above the start pose
    # jitter: frame-to-frame foot motion in the stillest 1 s window
    v = np.abs(np.diff(H[:, :2], axis=0)).max(axis=1)
    win = max(1, int(len(tb) / t[-1]))
    still = np.convolve(v, np.ones(win) / win, mode="valid")
    i = int(still.argmin())
    print(f"  foot jitter when still: {np.std(H[i:i + win, :2], axis=0).max() * 1000:.1f} mm std"
          f" (pelvis {np.std(H[i:i + win, 2]) * 1000:.1f} mm)")
    if step_cm is not None:
        for k, side in ((0, "left"), (1, "right")):
            up = rel[:, k]
            top = np.percentile(up, 95)
            print(f"  {side:5s} foot: highest plateau {top:5.1f} cm (block {step_cm:.1f} cm)"
                  f" | end vs start {np.median(up[tb > tb[-1] - 1.0]):+5.1f} cm")
        print(f"  pelvis: highest {np.percentile(rel[:, 2], 95):5.1f} cm"
              f" | end vs start {np.median(rel[tb > tb[-1] - 1.0, 2]):+5.1f} cm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+")
    ap.add_argument("--step-cm", type=float, default=None, help="known block height (a 4x4 is 8.9 cm)")
    args = ap.parse_args()
    for pat in args.records:
        for p in sorted(glob.glob(pat)) or [pat]:
            report(Path(p), args.step_cm)


if __name__ == "__main__":
    main()
