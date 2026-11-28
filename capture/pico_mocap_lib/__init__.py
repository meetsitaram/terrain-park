"""Pico full-body mocap -> X2 joint angles, without a balance policy.

Ported from gwbc-supermimic's SONIC Pico stack (pico_tape_to_x2_gmr.py +
tools/build_gmr_x2_asset.py), keeping only capture and retargeting:

  sources   -- XRoboToolkit SDK live stream (24-joint body tracking) or a
               recorded Pico tape (.npz from gear_sonic pico_tape.py)
  x2_ik     -- segment-wise skeleton morph to X2 proportions, then GMR-style
               two-stage mink IK on the X2 MJCF -> root pose + 31 joints
"""
