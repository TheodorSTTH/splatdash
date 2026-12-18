"""Turn a recorded take (raw Bayer from record.py) into PNGs for the training pipeline.

    python debayer.py ../data/20261210/take_01            # one take
    python debayer.py ../data/20261210/*                  # every take in a session

Writes <take>/cam<i>/frame_<tick>.png. Only ticks where every camera got a frame are written,
so frame_00042.png in every cam folder is the same moment. Use --all to also keep incomplete ticks.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# The sensor is RGGB (PixelFormat BayerRG8). OpenCV names Bayer codes differently from GenICam:
# COLOR_BayerRG2BGR would swap red and blue here. The RGGB alias is the unambiguous name.
BAYER_TO_BGR = getattr(cv2, "COLOR_BayerRGGB2BGR_EA", cv2.COLOR_BayerBG2BGR_EA)


def debayer_take(take: Path, keep_incomplete: bool = False) -> int:
    meta = json.loads((take / "meta.json").read_text())
    w, h = meta["width"], meta["height"]
    per_cam = meta["frames"]
    ticks_per_cam = [[e["tick"] for e in frames] for frames in per_cam]
    if keep_incomplete:
        wanted = set().union(*map(set, ticks_per_cam))
    else:
        wanted = set.intersection(*map(set, ticks_per_cam))

    jobs = []
    for cam, ticks in enumerate(ticks_per_cam):
        raw = np.memmap(take / f"cam{cam}.bayer", dtype=np.uint8, mode="r").reshape(-1, h, w)
        if len(raw) != len(ticks):
            raise RuntimeError(f"{take}: cam{cam}.bayer has {len(raw)} frames, meta.json lists {len(ticks)}")
        out = take / f"cam{cam}"
        out.mkdir(exist_ok=True)
        jobs += [(raw, k, out / f"frame_{tick:05d}.png") for k, tick in enumerate(ticks) if tick in wanted]

    def write(job) -> None:
        raw, k, path = job
        cv2.imwrite(str(path), cv2.cvtColor(np.asarray(raw[k]), BAYER_TO_BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])

    with ThreadPoolExecutor() as pool:
        list(pool.map(write, jobs))
    return len(wanted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("takes", nargs="+", type=Path)
    parser.add_argument("--all", action="store_true", help="also write ticks where some camera dropped the frame")
    args = parser.parse_args()
    for take in args.takes:
        if not (take / "meta.json").exists():
            print(f"skip {take} (no meta.json)")
            continue
        n = debayer_take(take, args.all)
        print(f"{take}: {n} frames per camera")


if __name__ == "__main__":
    main()
