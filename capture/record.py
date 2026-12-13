"""Record a synchronised take from all cameras to data/<session>/<take>/.

The cameras run in software-trigger mode: every tick, the script fires TriggerSoftware on all
cameras at once from parallel threads, so they expose ~0.1 ms apart (median). Frames are saved as raw Bayer
(one cam<i>.bayer file per camera, frames concatenated); run debayer.py afterwards for PNGs.

    python record.py                          # 10 s take at 30 fps after a 5 s countdown
    python record.py --seconds 2 --name calib_start
    python record.py --fps 5 --seconds 60 --name charuco --preview --countdown 10

After each take it prints dropped frames and the measured sync spread between cameras, and
writes everything (settings read back, per-frame timestamps, sync stats) to meta.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import queue
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import PySpin

from spin import Camera, Rig, load_settings, set_feature

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
WARMUP_FRAMES = 5
GRAB_TIMEOUT_MS = 200
LATCH_SAMPLES = 20


# ---------------------------------------------------------------- sound (you can't watch the screen)

def beep(kind: str = "tick") -> None:
    """Non-blocking cue: tick = countdown, go = recording starts, done = recording stopped."""
    if platform.system() == "Darwin" and shutil.which("afplay"):
        sound = {"tick": "Tink", "go": "Glass", "done": "Submarine"}[kind]
        subprocess.Popen(["afplay", f"/System/Library/Sounds/{sound}.aiff"])
    elif platform.system() == "Windows":
        import winsound
        freq, ms = {"tick": (800, 100), "go": (1200, 300), "done": (500, 500)}[kind]
        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()
    else:
        print("\a", end="", flush=True)


# ---------------------------------------------------------------- camera setup

def setup_software_trigger(camera: Camera) -> None:
    # TriggerSource can only change while TriggerMode is Off.
    camera.set("TriggerMode", "Off")
    try:
        # The frame-rate limiter would otherwise make the camera ignore triggers that arrive early.
        camera.set("AcquisitionFrameRateEnable", False)
    except RuntimeError:
        pass
    camera.set("TriggerSelector", "FrameStart")
    camera.set("TriggerSource", "Software")
    camera.set("TriggerMode", "On")


def clock_offset(camera: Camera) -> dict:
    """Offset between the camera's clock and the host clock (both ns).

    Latches the camera timestamp several times and keeps the sample with the shortest USB round
    trip; its uncertainty is ±rtt/2. host_time = camera_time - offset.
    """
    nodemap = camera.cam.GetNodeMap()
    latch = PySpin.CCommandPtr(nodemap.GetNode("TimestampLatch"))
    # SFNC names the latched value TimestampLatchValue; the Blackfly S puts it in Timestamp.
    for name in ("TimestampLatchValue", "Timestamp"):
        node = nodemap.GetNode(name)
        if node is not None and PySpin.IsReadable(node):
            value = PySpin.CIntegerPtr(node)
            break
    else:
        raise RuntimeError("camera has no readable latched timestamp")
    best = None
    for _ in range(LATCH_SAMPLES):
        t0 = time.perf_counter_ns()
        latch.Execute()
        t1 = time.perf_counter_ns()
        cam_ns = value.GetValue()
        if best is None or t1 - t0 < best["rtt_ns"]:
            best = {"offset_ns": cam_ns - (t0 + t1) // 2, "rtt_ns": t1 - t0, "host_ns": (t0 + t1) // 2}
    return best


def clock_offsets(rig: Rig) -> list[dict] | None:
    """clock_offset for every camera, or None (with a warning) if the cameras can't latch."""
    try:
        return [clock_offset(c) for c in rig.cameras]
    except Exception as e:  # noqa: BLE001 - sync stats are a bonus; never lose a take over them
        print(f"  warning: can't read camera clocks ({e}); only the trigger spread will be reported")
        return None


def read_back(camera: Camera, names: list[str]) -> dict:
    out = {}
    for name in names:
        try:
            out[name] = camera.get(name)
        except Exception as e:  # noqa: BLE001 - record what failed instead of aborting the take
            out[name] = f"<{e}>"
    for channel in ("Red", "Blue"):
        out[f"BalanceRatio{channel}"] = camera.balance_ratio(channel)
    return out


# ---------------------------------------------------------------- recording

class Writer(threading.Thread):
    """Appends raw frames for one camera to a file, off the trigger loop."""

    def __init__(self, path: Path):
        super().__init__(daemon=True)
        self.file = open(path, "wb")
        self.queue: queue.Queue[bytes | None] = queue.Queue()

    def run(self) -> None:
        while (data := self.queue.get()) is not None:
            self.file.write(data)
        self.file.close()


class Trigger:
    """Fires TriggerSoftware on every camera at once, one thread per camera.

    Each command is a ~1 ms USB round trip. Sent one after another, the 4 cameras started
    exposing ~4 ms apart; from parallel threads the round trips overlap and the spread drops to
    ~0.1 ms median (measured 2026-12-10 through the hub + dock on the Mac).
    """

    def __init__(self, rig: Rig):
        self._cmds = [PySpin.CCommandPtr(c.cam.GetNodeMap().GetNode("TriggerSoftware")) for c in rig.cameras]
        n = len(self._cmds)
        self._go = threading.Barrier(n + 1)
        self._done = threading.Barrier(n + 1)
        self._times: list[tuple[int, int]] = [(0, 0)] * n
        self._errors: list[Exception | None] = [None] * n
        self._stop = False
        self._threads = [threading.Thread(target=self._worker, args=(i,), daemon=True) for i in range(n)]
        for t in self._threads:
            t.start()

    def _worker(self, i: int) -> None:
        while True:
            self._go.wait()
            if self._stop:
                return
            t0 = time.perf_counter_ns()
            try:
                self._cmds[i].Execute(False)  # no read-back verify: saves a USB round trip
                self._errors[i] = None
            except Exception as e:  # noqa: BLE001 - reported to the caller below
                self._errors[i] = e
            self._times[i] = (t0, time.perf_counter_ns())
            self._done.wait()

    def __call__(self) -> list[tuple[int, int]]:
        """Fire all cameras. Returns host (before, after) ns per camera."""
        self._go.wait()
        self._done.wait()
        for i, e in enumerate(self._errors):
            if e is not None:
                print(f"  warning: trigger on cam{i} failed: {e}")
        return list(self._times)

    def close(self) -> None:
        self._stop = True
        self._go.wait()
        for t in self._threads:
            t.join()
        self._cmds.clear()  # drop node pointers before the cameras are released

    def __enter__(self) -> Trigger:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def grab_raw(camera: Camera) -> tuple[np.ndarray, int, int] | None:
    """(bayer HxW uint8, camera timestamp ns, camera frame id), or None if lost/incomplete."""
    try:
        image = camera.cam.GetNextImage(GRAB_TIMEOUT_MS)
    except PySpin.SpinnakerException:
        return None
    try:
        if image.IsIncomplete():
            return None
        return image.GetNDArray().copy(), image.GetTimeStamp(), image.GetFrameID()
    finally:
        image.Release()


def preflight(rig: Rig, trigger: Trigger) -> tuple[int, int]:
    """Trigger a few frames, check every camera answers. Returns (height, width)."""
    shape = None
    for _ in range(WARMUP_FRAMES):
        trigger()
        for c in rig.cameras:
            got = grab_raw(c)
            if got is None:
                raise RuntimeError(f"cam{c.index} (SN {c.serial}) returned no frame during preflight")
            shape = got[0].shape
        time.sleep(0.05)
    return shape


def check_disk_space(data_dir: Path, n_cams: int, frames: int, frame_bytes: int = 1280 * 1024) -> None:
    """Refuse to start a take that won't fit (raw, plus the same again for PNGs later)."""
    need = n_cams * frames * frame_bytes
    probe = data_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    print(f"  disk: {free / 1e9:.1f} GB free, this take needs {need / 1e9:.1f} GB raw (+ about as much for PNGs)")
    if free < need * 1.2:
        raise SystemExit("not enough disk space for this take; free some space or use --data-dir")
    if free < need * 4:
        print("  WARNING: room for only a few more takes like this")


def next_take_dir(session_dir: Path, name: str | None) -> Path:
    if name:
        path = session_dir / name
        if path.exists():
            raise SystemExit(f"{path} already exists; pick another --name")
        return path
    n = 1
    while (session_dir / f"take_{n:02d}").exists():
        n += 1
    return session_dir / f"take_{n:02d}"


def sync_stats(frames: dict[int, list[dict]], offsets_start: list[dict], offsets_end: list[dict],
               n_cams: int) -> dict:
    """Per-tick spread of exposure start times across cameras, mapped to the host clock.

    Each camera's clock offset is interpolated linearly between the start and end latches to
    remove clock drift. Accuracy is limited by the latch round trip (reported as latch_rtt_us).
    """
    def to_host(cam: int, cam_ns: int) -> float:
        a, b = offsets_start[cam], offsets_end[cam]
        # Interpolate the offset over host time; host time ≈ cam_ns - offset_a for the weight.
        span = b["host_ns"] - a["host_ns"]
        w = min(max((cam_ns - a["offset_ns"] - a["host_ns"]) / span, 0.0), 1.0) if span else 0.0
        return cam_ns - (a["offset_ns"] + w * (b["offset_ns"] - a["offset_ns"]))

    exposure_spread, trigger_spread = [], []
    for tick, entries in frames.items():
        if len(entries) != n_cams:
            continue
        if offsets_start and offsets_end:
            hosts = [to_host(e["cam"], e["timestamp_ns"]) for e in entries]
            exposure_spread.append((max(hosts) - min(hosts)) / 1e3)
        trigger_spread.append(entries[0]["trigger_spread_us"])

    def summary(values: list[float]) -> dict:
        if not values:
            return {}
        s = sorted(values)
        return {"median_us": round(statistics.median(s), 1),
                "p95_us": round(s[min(len(s) - 1, int(0.95 * len(s)))], 1),
                "max_us": round(s[-1], 1)}

    if not (offsets_start and offsets_end):
        return {"exposure_spread": {}, "trigger_call_spread": summary(trigger_spread),
                "latch_rtt_us": [], "clock_drift_ppm": []}
    drift = [round((e["offset_ns"] - s["offset_ns"]) / max(e["host_ns"] - s["host_ns"], 1) * 1e6, 2)
             for s, e in zip(offsets_start, offsets_end)]
    return {
        "exposure_spread": summary(exposure_spread),
        "trigger_call_spread": summary(trigger_spread),
        "latch_rtt_us": [round(o["rtt_ns"] / 1e3, 1) for o in offsets_start + offsets_end],
        "clock_drift_ppm": drift,
    }


def record(rig: Rig, trigger: Trigger, take_dir: Path, fps: float, seconds: float, countdown: int,
           preview: bool = False) -> dict:
    n_cams = len(rig.cameras)
    n_ticks = round(fps * seconds)
    period_ns = round(1e9 / fps)

    height, width = preflight(rig, trigger)
    take_dir.mkdir(parents=True)
    writers = [Writer(take_dir / f"cam{c.index}.bayer") for c in rig.cameras]
    for w in writers:
        w.start()

    view = None
    if preview:
        from preview import Preview  # imports OpenCV; only needed with --preview
        view = Preview(n_cams)
    # Refresh the preview at about 5 Hz; at high fps that costs late ticks, so use it for calibration.
    view_every = max(1, round(fps / 5))

    for i in range(countdown, 0, -1):
        print(f"  {i}...", flush=True)
        beep("tick")
        second_end = time.perf_counter() + 1
        while (left := second_end - time.perf_counter()) > 0:
            if view is None:
                time.sleep(left)
                continue
            trigger()  # live frames to aim the board; not saved
            view.update([(got or (None,))[0] for got in (grab_raw(c) for c in rig.cameras)],
                        f"starting in {i}", count=False)
            time.sleep(max(0.0, min(0.2, second_end - time.perf_counter())))

    offsets_start = clock_offsets(rig)
    beep("go")
    print(f"  RECORDING {seconds:g} s", flush=True)

    frames: dict[int, list[dict]] = {}
    per_cam: list[list[dict]] = [[] for _ in rig.cameras]
    late_ticks = 0
    t_start = time.perf_counter_ns() + 50_000_000  # first tick 50 ms after "go"
    latest: list[np.ndarray | None] = [None] * n_cams
    for tick in range(n_ticks):
        target = t_start + tick * period_ns
        while (now := time.perf_counter_ns()) < target:
            if target - now > 2_000_000:
                time.sleep((target - now - 1_000_000) / 1e9)
        if now - target > period_ns // 2:
            late_ticks += 1

        trig = trigger()
        trigger_spread_us = (max(t1 for _, t1 in trig) - min(t0 for t0, _ in trig)) / 1e3
        for c, writer, (t0, t1) in zip(rig.cameras, writers, trig):
            got = grab_raw(c)
            if got is None:
                continue
            bayer, ts, frame_id = got
            writer.queue.put(bayer.tobytes())
            latest[c.index] = bayer
            entry = {"cam": c.index, "tick": tick, "timestamp_ns": ts, "frame_id": frame_id,
                     "trigger_host_ns": (t0 + t1) // 2, "trigger_spread_us": round(trigger_spread_us, 1)}
            per_cam[c.index].append(entry)
            frames.setdefault(tick, []).append(entry)
        if view is not None and tick % view_every == 0:
            view.update(latest, f"REC {seconds - tick / fps:4.0f} s left", count=True)

    offsets_end = clock_offsets(rig)
    beep("done")
    for w in writers:
        w.queue.put(None)
    for w in writers:
        w.join()
    if view is not None:
        print("board coverage (grid cells with enough board views):\n" + view.summary())
        view.close(save_to=take_dir / "preview.jpg")

    complete = sum(1 for e in frames.values() if len(e) == n_cams)
    return {
        "width": width,
        "height": height,
        "pixel_format": "BayerRG8",
        "fps": fps,
        "ticks": n_ticks,
        "complete_ticks": complete,
        "late_ticks": late_ticks,
        "dropped_per_cam": [n_ticks - len(p) for p in per_cam],
        "sync": sync_stats(frames, offsets_start, offsets_end, n_cams),
        "clock_offsets": {"start": offsets_start, "end": offsets_end},
        # Per camera, one entry per saved frame, in file order: frame k of cam<i>.bayer is
        # frames[i][k] and was taken at tick frames[i][k]["tick"].
        "frames": [[{k: e[k] for k in ("tick", "timestamp_ns", "frame_id", "trigger_host_ns")} for e in p]
                   for p in per_cam],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", default=datetime.now().strftime("%Y%m%d"),
                        help="folder under data/ (default: today's date)")
    parser.add_argument("--name", help="take folder name (default: take_01, take_02, ...)")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--countdown", type=int, default=5, help="seconds of beeps before recording")
    parser.add_argument("--note", default="", help="free text saved in meta.json (subject, action, ...)")
    parser.add_argument("--preview", action="store_true",
                        help="live 2x2 window with ChArUco detection + coverage (for calibration takes)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="where sessions go (default: <repo>/data); e.g. an external SSD")
    args = parser.parse_args()

    settings = load_settings()
    take_dir = next_take_dir(args.data_dir / args.session, args.name)
    print(f"take: {take_dir}")
    check_disk_space(args.data_dir, n_cams=len(settings.get("cameras") or {}) or 4,
                     frames=round(args.fps * args.seconds))

    with Rig(settings) as rig:
        for c in rig.cameras:
            setup_software_trigger(c)
        rig.start(newest_only=False)

        started = datetime.now().isoformat(timespec="seconds")
        with Trigger(rig) as trigger:
            meta = record(rig, trigger, take_dir, args.fps, args.seconds, args.countdown, args.preview)
        meta.update({
            "take": take_dir.name,
            "session": args.session,
            "note": args.note,
            "started": started,
            "cameras": [{"index": c.index, "serial": c.serial,
                         "settings": read_back(c, list(settings["features"]))} for c in rig.cameras],
        })
        for c in rig.cameras:
            c.set("TriggerMode", "Off")

    (take_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    sync = meta["sync"]
    print(f"\nsaved {take_dir}")
    print(f"  complete frame sets: {meta['complete_ticks']}/{meta['ticks']}"
          f"   dropped per cam: {meta['dropped_per_cam']}   late ticks: {meta['late_ticks']}")
    print(f"  exposure spread between cameras: {sync['exposure_spread']}")
    print(f"  trigger call spread (host):      {sync['trigger_call_spread']}")
    print(f"  clock latch round trips (us):    {sync['latch_rtt_us']}")
    if meta["complete_ticks"] < meta["ticks"]:
        print("  WARNING: some frames were dropped; consider recording this take again", file=sys.stderr)


if __name__ == "__main__":
    main()
