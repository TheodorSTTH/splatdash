"""Live 2x2 view of all cameras, for matching brightness and colour between them.

Put a white or grey sheet where every camera sees it. Click on the sheet in each tile to move
that camera's measuring box there (it starts in the centre). Then:

  + / -     exposure up / down on all cameras (x1.25)
  ] / [     gain up / down on all cameras (1 dB)
  w         white-balance each camera on its centre box (press 2-3 times; it converges)
  s         save a snapshot: full-res PNGs + the settings read back from each camera
  c         commit exposure, gain, per-camera white balance and the serial -> cam index
            mapping to settings.json
  q / Esc   quit

Match the aperture rings by hand until the "vs avg" brightness numbers are within a few %.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from spin import Camera, Rig, load_settings, save_settings

WINDOW = "splatdash: match cameras (q to quit)"
ROI = 200  # side of the centre box in full-res pixels
CLIP_LEVEL = 250
SNAPSHOT_DIR = Path(__file__).with_name("snapshots")


def roi_origin(shape: tuple[int, ...], centre: tuple[int, int] | None, size: int = ROI) -> tuple[int, int]:
    """Top-left (x, y) of the measuring box around `centre` (image centre if None), kept inside the image."""
    h, w = shape[:2]
    cx, cy = centre if centre is not None else (w // 2, h // 2)
    return min(max(cx - size // 2, 0), w - size), min(max(cy - size // 2, 0), h - size)


def roi_stats(bgr: np.ndarray, centre: tuple[int, int] | None = None, size: int = ROI) -> tuple[np.ndarray, float]:
    """Mean RGB in the measuring box, and the fraction of its pixels with a clipped channel."""
    x0, y0 = roi_origin(bgr.shape, centre, size)
    crop = bgr[y0 : y0 + size, x0 : x0 + size]
    mean_rgb = crop.reshape(-1, 3).mean(axis=0)[::-1]
    clipped = float((crop >= CLIP_LEVEL).any(axis=2).mean())
    return mean_rgb, clipped


def luminance(rgb: np.ndarray) -> float:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def white_balance_step(rgb: np.ndarray, red: float, blue: float) -> tuple[float, float]:
    """New Red/Blue balance ratios that make the measured grey patch neutral.
    Gamma makes this inexact, so it's applied a few times to converge."""
    r, g, b = (max(float(v), 1.0) for v in rgb)
    return red * g / r, blue * g / b


def read_camera_info(c: Camera) -> dict:
    return {
        "serial": c.serial,
        "ExposureTime": c.get_float("ExposureTime"),
        "Gain": c.get_float("Gain"),
        "BalanceRatio": {ch: c.balance_ratio(ch) for ch in ("Red", "Blue")},
    }


def draw_tile(
    bgr: np.ndarray | None, index: int, info: dict, stats, avg_lum: float, size: tuple[int, int], centre=None
) -> np.ndarray:
    tw, th = size
    if bgr is None:
        tile = np.zeros((th, tw, 3), np.uint8)
        cv2.putText(tile, f"cam{index}: no frame", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return tile
    h, w = bgr.shape[:2]
    tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    sx, sy = tw / w, th / h
    bx, by = roi_origin(bgr.shape, centre)
    x0, y0 = int(bx * sx), int(by * sy)
    cv2.rectangle(tile, (x0, y0), (x0 + int(ROI * sx), y0 + int(ROI * sy)), (0, 255, 255), 2)

    rgb, clipped = stats
    lum = luminance(rgb)
    rel = (lum / avg_lum - 1) * 100 if avg_lum > 0 else 0.0
    lines = [
        (f"cam{index}  SN {info['serial']}", (255, 255, 255)),
        (f"RGB {rgb[0]:.0f} {rgb[1]:.0f} {rgb[2]:.0f}   lum {lum:.0f} ({rel:+.1f}% vs avg)", (255, 255, 255)),
        (f"exp {info['ExposureTime']:.0f} us   gain {info['Gain']:.1f} dB", (200, 200, 200)),
        (f"WB R {info['BalanceRatio']['Red']:.2f}  B {info['BalanceRatio']['Blue']:.2f}", (200, 200, 200)),
    ]
    if clipped > 0.01:
        lines.append((f"CLIPPED {clipped * 100:.0f}% of box: lower exposure/aperture", (0, 0, 255)))
    band = tile[: 12 + 24 * len(lines)]
    band[:] = (band * 0.35).astype(np.uint8)  # darken behind the text so it's readable on any scene
    for i, (text, colour) in enumerate(lines):
        cv2.putText(tile, text, (10, 24 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
    return tile


def compose_grid(tiles: list[np.ndarray], cols: int = 2) -> np.ndarray:
    rows = math.ceil(len(tiles) / cols)
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (rows * cols - len(tiles))
    return np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])


def save_snapshot(rig: Rig, frames: list, infos: list[dict], stats: list) -> Path:
    out = SNAPSHOT_DIR / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    record = {"settings_file": rig.settings, "cameras": {}}
    for c, frame, info, st in zip(rig.cameras, frames, infos, stats):
        if frame is not None:
            cv2.imwrite(str(out / f"cam{c.index}.png"), frame)
        record["cameras"][f"cam{c.index}"] = {
            **info,
            "roi_mean_rgb": None if st is None else [round(float(v), 1) for v in st[0]],
        }
    (out / "settings.json").write_text(json.dumps(record, indent=2) + "\n")
    return out


def commit_settings(rig: Rig, infos: list[dict]) -> None:
    s = rig.settings
    s["features"]["ExposureTime"] = round(infos[0]["ExposureTime"], 1)
    s["features"]["Gain"] = round(infos[0]["Gain"], 2)
    wb = s.setdefault("white_balance", {})
    for info in infos:
        wb[info["serial"]] = {ch: round(v, 3) for ch, v in info["BalanceRatio"].items()}
    s["cameras"] = {c.serial: c.index for c in rig.cameras}
    save_settings(s)


TILE = (640, 512)
COLS = 2


def main() -> None:
    settings = load_settings()
    with Rig(settings) as rig:
        for c in rig.cameras:
            print(f"cam{c.index}: SN {c.serial}")
        rig.start(newest_only=True)
        infos = [read_camera_info(c) for c in rig.cameras]
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        centres: list[tuple[int, int] | None] = [None] * len(rig.cameras)
        full_size: list[tuple[int, int]] = [(1280, 1024)] * len(rig.cameras)

        def on_mouse(event, x, y, flags, param):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            i = (y // TILE[1]) * COLS + x // TILE[0]
            if i < len(centres):
                w, h = full_size[i]
                centres[i] = (int((x % TILE[0]) * w / TILE[0]), int((y % TILE[1]) * h / TILE[1]))

        cv2.setMouseCallback(WINDOW, on_mouse)

        while True:
            frames = [rig.grab_bgr(c) for c in rig.cameras]
            for i, f in enumerate(frames):
                if f is not None:
                    full_size[i] = (f.shape[1], f.shape[0])
            stats = [None if f is None else roi_stats(f, ctr) for f, ctr in zip(frames, centres)]
            lums = [luminance(st[0]) for st in stats if st is not None]
            avg_lum = sum(lums) / len(lums) if lums else 0.0
            tiles = [
                draw_tile(f, c.index, info, st, avg_lum, TILE, ctr)
                for c, f, info, st, ctr in zip(rig.cameras, frames, infos, stats, centres)
            ]
            cv2.imshow(WINDOW, compose_grid(tiles, COLS))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key in (ord("+"), ord("="), ord("-")):
                factor = 1.25 if key != ord("-") else 1 / 1.25
                for c in rig.cameras:
                    c.set_float("ExposureTime", infos[0]["ExposureTime"] * factor)
            elif key in (ord("]"), ord("[")):
                step = 1.0 if key == ord("]") else -1.0
                for c in rig.cameras:
                    c.set_float("Gain", infos[0]["Gain"] + step)
            elif key == ord("w"):
                for c, info, st in zip(rig.cameras, infos, stats):
                    if st is None:
                        continue
                    red, blue = white_balance_step(st[0], info["BalanceRatio"]["Red"], info["BalanceRatio"]["Blue"])
                    c.set_balance_ratio("Red", red)
                    c.set_balance_ratio("Blue", blue)
            elif key == ord("s"):
                print(f"saved snapshot to {save_snapshot(rig, frames, infos, stats)}")
            elif key == ord("c"):
                commit_settings(rig, infos)
                print("wrote exposure, gain, white balance and camera mapping to settings.json")
            else:
                continue
            infos = [read_camera_info(c) for c in rig.cameras]

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
