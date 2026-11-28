"""Pico sample sources, full-session recorder and X/Y record control.

Capture is ported from gwbc-supermimic (read-only source), not re-designed:

  * ``LiveSource``      -- LiveSmplSource in gear_sonic/scripts/live_pico_smpl_teleop.py:
                           device-rate poll thread, body-freshness check (the SDK can
                           re-serve a frozen body while controllers stay live), and the
                           FULL-SESSION recorder that appends every device sample with
                           every control (``_full_append`` / ``start_full`` / ``stop_full``).
  * ``RecordControl``   -- the X/Y press grammar + ``_ButtonDebounce`` phantom
                           filter from gear_sonic/scripts/pico_intent_sender.py:
                           X starts, X while recording discards the take and restarts it,
                           Y stops and saves; wrong-state and early-release presses are
                           logged, and each action plays a spoken cue on this PC (``play_cue``).

Tapes use the pico_tape layout (gear_sonic/utils/teleop/pico_tape.py), plus
``full_session=True`` and metadata, so that repo's tools read them unchanged:

  stamp_ns  ()        device timestamp
  body      (24, 7)   Unity frame, [x y z qx qy qz qw] per SMPL-topology joint
  body_ok   ()        body tracking valid
  headset / lctrl / rctrl  (7,)
  axes      (4,)      [lx, ly, rx, ry]
  buttons   (6,)      [A, B, X, Y, l_click, r_click]
  analog    (4,)      [l_trigger, r_trigger, l_grip, r_grip]
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

FIELDS = ("stamp_ns", "body", "body_ok", "headset", "lctrl", "rctrl", "axes", "buttons", "analog")
BUTTONS = ("a", "b", "x", "y", "l_click", "r_click")
REC_HOLD_S = 0.8   # pico_intent_sender: long-press so a tap can't start/stop a record
SOUNDS_DIR = Path(__file__).resolve().parent.parent / "sounds"


def play_cue(name: str) -> None:
    """Play sounds/<name>.wav on this PC without blocking the viewer; silent if no player is installed."""
    wav = SOUNDS_DIR / f"{name}.wav"
    exe = next((p for p in map(shutil.which, ("pw-play", "paplay", "aplay")) if p), None)
    if exe is None or not wav.exists():
        return
    subprocess.Popen([exe, str(wav)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class LiveSource:
    """Device-rate poller over xrobotoolkit_sdk with a full-session recorder."""

    def __init__(self):
        import xrobotoolkit_sdk as xrt

        self.xrt = xrt
        xrt.init()  # once per process: a second init aborts the SDK
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._stop = threading.Event()
        self.full_on = False
        self._full: dict[str, list] = {k: [] for k in FIELDS}
        self._full_last_stamp = None
        self._last_stamp = None
        # Body freshness: track when the body last changed and how many
        # consecutive reads were byte-identical (a real human never is).
        self._last_append_t = 0.0
        self._prev_body = None
        self._same_streak = 0
        self._thread = threading.Thread(target=self._run, daemon=True, name="pico-xrt")
        self._thread.start()

    def _row(self, stamp: int) -> dict:
        x = self.xrt
        body_ok = bool(x.is_body_data_available())
        body = (np.asarray(x.get_body_joints_pose(), np.float32) if body_ok
                else np.zeros((24, 7), np.float32))
        lx, ly = x.get_left_axis()
        rx, ry = x.get_right_axis()
        return {
            "stamp_ns": stamp, "body": body, "body_ok": body_ok,
            "headset": np.asarray(x.get_headset_pose(), np.float32),
            "lctrl": np.asarray(x.get_left_controller_pose(), np.float32),
            "rctrl": np.asarray(x.get_right_controller_pose(), np.float32),
            "axes": np.asarray([lx, ly, rx, ry], np.float32),
            "buttons": np.asarray([x.get_A_button(), x.get_B_button(), x.get_X_button(), x.get_Y_button(),
                                   x.get_left_axis_click(), x.get_right_axis_click()], np.uint8),
            "analog": np.asarray([x.get_left_trigger(), x.get_right_trigger(),
                                  x.get_left_grip(), x.get_right_grip()], np.float32),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            stamp = self.xrt.get_time_stamp_ns()
            if stamp and stamp != self._last_stamp:
                self._last_stamp = stamp
                row = self._row(int(stamp))
                if self.full_on and stamp != self._full_last_stamp:
                    self._full_last_stamp = stamp
                    for k in FIELDS:
                        self._full[k].append(row[k])
                if row["body_ok"]:
                    if self._prev_body is not None and np.array_equal(row["body"], self._prev_body):
                        self._same_streak += 1
                    else:
                        self._same_streak = 0
                        self._last_append_t = time.monotonic()
                    self._prev_body = row["body"]
                with self._lock:
                    self._latest = row
            time.sleep(0.004)

    def latest(self) -> dict | None:
        with self._lock:
            return self._latest

    def body_fresh(self, max_age_s: float = 1.2, max_same: int = 50) -> bool:
        """Body stream alive: changed within max_age_s and not max_same identical reads in a row
        (live_pico_smpl_teleop thresholds: Wi-Fi drops body frames in sub-second bursts)."""
        if self._last_append_t <= 0.0:
            return False
        return time.monotonic() - self._last_append_t < max_age_s and self._same_streak < max_same

    # -- full-session recorder ------------------------------------------------
    def start_full(self) -> None:
        for v in self._full.values():
            v.clear()
        self._full_last_stamp = None
        self.full_on = True

    def full_frames(self) -> int:
        return len(self._full["stamp_ns"])

    def stop_full(self, path: Path, on_written=None, **meta) -> int:
        """Write the session tape in the background (a compressed save stalls ~1 s). Returns count."""
        self.full_on = False
        n = len(self._full["stamp_ns"])
        if n == 0:
            return 0
        arrays = {k: np.asarray(v) for k, v in self._full.items()}
        for v in self._full.values():
            v.clear()

        def _write() -> None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays, full_session=True, **meta)
                print(f"[session] record written: {path} ({n} samples)", flush=True)
                if on_written is not None:
                    on_written(path)
            except Exception as e:
                print(f"[session] record write FAILED: {path} ({e!r})", flush=True)

        threading.Thread(target=_write, name="session-record-write", daemon=False).start()
        return n

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.xrt.close()
        except Exception:
            pass


class _ButtonDebounce:
    """Pico SDK phantom filter: a button's new state must persist `ticks` polls
    (a single physical A press can report transient B/X/Y for 1-2 ticks)."""

    def __init__(self, ticks: int = 3):
        self.ticks = ticks
        self._stable = [False] * 4
        self._cand = [False] * 4
        self._cnt = [0] * 4

    def update(self, raw) -> tuple[bool, ...]:
        for i, r in enumerate(raw):
            if r == self._stable[i]:
                self._cnt[i] = 0
                self._cand[i] = r
            else:
                if r != self._cand[i]:
                    self._cand[i] = r
                    self._cnt[i] = 1
                else:
                    self._cnt[i] += 1
                if self._cnt[i] >= self.ticks:
                    self._stable[i] = r
                    self._cnt[i] = 0
        return tuple(self._stable)


class RecordControl:
    """X starts a full-session record, X while recording discards it and starts over, Y stops and writes it
    (each press held hold_s)."""

    def __init__(self, src: LiveSource, out_dir: Path, on_written=None, hold_s: float = REC_HOLD_S):
        self.src = src
        self.hold_s = hold_s   # 0 = a single (debounced) press
        self.out_dir = out_dir
        self.on_written = on_written
        self.debounce = _ButtonDebounce(ticks=3)
        self.x_hold = self.y_hold = 0.0
        self.x_fired = self.y_fired = False
        self.t0_wall = 0.0
        self.count = 0
        self.last_msg = ""

    def _say(self, msg: str) -> None:
        self.last_msg = msg
        print(msg, flush=True)

    def save(self) -> Path:
        """Stop the running record and write it (unique name, background write)."""
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out, n = self.out_dir / f"record_{stamp}.npz", 2
        used = self.__dict__.setdefault("_used", set())   # writes are async: exists() can lag
        while out.exists() or out in used:
            out, n = self.out_dir / f"record_{stamp}_{n}.npz", n + 1
        used.add(out)
        samples = self.src.stop_full(out, on_written=self.on_written, t0_wall_unix_s=self.t0_wall)
        self.count += 1
        self._say(f"[session] STOPPED take {self.count} - {samples} samples -> {out}")
        play_cue("stopped")
        return out

    def start(self) -> None:
        self.t0_wall = time.time()
        self.src.start_full()
        self._say(f"[session] REC: RECORDING take {self.count + 1} - Y stops and saves, X discards and restarts")
        play_cue("started")

    def restart(self) -> None:
        """Drop the take being recorded (nothing is written) and start it again."""
        dropped = self.src.full_frames()
        self.t0_wall = time.time()
        self.src.start_full()
        self._say(f"[session] RESTARTED take {self.count + 1} - discarded {dropped} samples")
        play_cue("restarted")

    def tick(self, raw_buttons) -> None:
        """raw_buttons: [A, B, X, Y, ...] from the latest sample; call every viewer tick."""
        a, b, x, y = self.debounce.update([bool(v) for v in raw_buttons[:4]])
        now = time.monotonic()
        if a or b:  # a chord is in progress: X/Y belong to it, not to the recorder
            self.x_hold = self.y_hold = 0.0
            self.x_fired = self.y_fired = True
        x_prev, y_prev = (0.0, 0.0) if (a or b) else (self.x_hold, self.y_hold)
        self.x_hold = 0.0 if (a or b) else (self.x_hold if (x and self.x_hold) else (now if x else 0.0))
        self.y_hold = 0.0 if (a or b) else (self.y_hold if (y and self.y_hold) else (now if y else 0.0))
        if self.x_hold and now - self.x_hold >= self.hold_s and not self.x_fired:
            self.x_fired = True
            if self.src.full_on:
                self.restart()
            else:
                self.start()
        if self.y_hold and now - self.y_hold >= self.hold_s and not self.y_fired:
            self.y_fired = True
            if not self.src.full_on:
                self._say("[session] Y pressed but NO recording is in progress - press X to start one")
            else:
                self.save()
        if not x:
            if x_prev and not self.x_fired and now - x_prev < self.hold_s:
                what = "RESTART" if self.src.full_on else "START"
                self._say(f"[session] X released after {now - x_prev:.1f} s - hold X {self.hold_s:.1f} s to {what}")
            self.x_fired = False
        if not y:
            if y_prev and not self.y_fired and self.src.full_on and now - y_prev < self.hold_s:
                self._say(f"[session] Y released after {now - y_prev:.1f} s - hold Y {self.hold_s:.1f} s to STOP")
            self.y_fired = False


class TapeSource:
    """Replays a recorded tape on the wall clock (headset-free testing)."""

    def __init__(self, path: str | Path, loop: bool = False):
        d = np.load(path)
        self._d = {k: d[k] for k in FIELDS}
        self._t = (self._d["stamp_ns"] - self._d["stamp_ns"][0]) * 1e-9
        self.duration = float(self._t[-1])
        self.loop = loop
        self._t0 = time.perf_counter()

    def restart(self) -> None:
        """Play from the first sample now (setup between opening and the first read must not eat the tape's start)."""
        self._t0 = time.perf_counter()

    def at(self, t: float) -> dict:
        if self.loop:
            t = t % max(self.duration, 1e-6)
        i = int(np.clip(np.searchsorted(self._t, t, side="right") - 1, 0, len(self._t) - 1))
        return {k: v[i] for k, v in self._d.items()}

    def latest(self) -> dict:
        return self.at(time.perf_counter() - self._t0)

    @property
    def finished(self) -> bool:
        return not self.loop and time.perf_counter() - self._t0 > self.duration

    def close(self) -> None:
        pass


def pressed(row: dict, name: str) -> bool:
    return bool(row["buttons"][BUTTONS.index(name)])


def save_tape(path: str | Path, rows: list[dict]) -> None:
    np.savez_compressed(Path(path), **{k: np.asarray([r[k] for r in rows]) for k in FIELDS})
