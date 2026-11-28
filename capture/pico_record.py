#!/usr/bin/env python
"""Record raw Pico sessions with no viewer and no retarget (no MuJoCo, no IK): the low-power recorder.

    python capture/pico_record.py --takes-dir data/<session>

Same recording controls, cues and tapes as pico_mocap.py: X start (while recording: discard and start again), Y stop
and save, spoken "recording / restarted / stopped". A (recalibrate) and B (reset the floor) are spoken too
("recalibrating" / "floor reset"); nothing is retargeted live, but a press during a take is in the tape and the
retarget acts on it at that point. Tapes:
<takes-dir>/raw/record_<date>_<time>.npz, retargeted later with tools/pico/retarget_batch.sh. Body tracking changes are
printed. Ctrl-C saves a take in progress.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pico_mocap_lib.sources import LiveSource, RecordControl, play_cue

STATUS_TEXT = {"ok": "body ok", "lost": "no body tracking (trackers / Full body mode)",
               "frozen": "body stream FROZEN (recalibrate the trackers)"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--takes-dir", type=Path, required=True)
    ap.add_argument("--rec-hold", type=float, default=0.0, metavar="SECONDS",
                    help="how long X / Y must be held to start / stop")
    args = ap.parse_args()

    source = LiveSource()
    rec = RecordControl(source, args.takes_dir / "raw", hold_s=args.rec_hold)
    print("[record] no viewer: X start | X while recording: discard + restart | Y stop and save | "
          "A recalibrate | B reset floor | Ctrl-C quit")
    status, last_status_t, prev_ab = None, 0.0, (False, False)
    try:
        while True:
            row = source.latest()
            if row is not None:
                rec.tick(row["buttons"])
                now = "lost" if not row["body_ok"] else "frozen" if not source.body_fresh() else "ok"
                if now != status:
                    print(f"[record] {STATUS_TEXT[now]}")
                    status = now
                ab = (bool(row["buttons"][0]), bool(row["buttons"][1]))
                if ab[0] and not prev_ab[0]:
                    play_cue("recalibrating")
                if ab[1] and not prev_ab[1]:
                    play_cue("floor_reset")
                prev_ab = ab
            elif time.monotonic() - last_status_t > 5.0:
                print("[record] waiting for the headset (XRoboToolkit app: Connect, Send on)")
                last_status_t = time.monotonic()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    if source.full_on:
        rec.save()
        time.sleep(2.0)   # let the background write finish
    source.close()


if __name__ == "__main__":
    main()
