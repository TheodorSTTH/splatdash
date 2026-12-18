"""Live 2x2 preview for record.py --preview, with ChArUco detection and image coverage.

Each tile shows one camera at half resolution. Detected board corners are drawn in green, and the
image is split into a GRID x GRID grid that turns from red (no board views yet) through yellow to
green (enough views) while recording, so you can see where to move the board next.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

WINDOW = "splatdash: record preview"
GRID = 4
MIN_CORNERS = 8          # a frame counts for calibration with at least this many corners
FRAMES_PER_CELL = 4      # cell is green after this many usable frames put a corner in it
BOARD_PATH = Path(__file__).with_name("charuco.json")
BAYER_TO_BGR = cv2.COLOR_BayerBG2BGR  # = RGGB in GenICam naming; fast bilinear is fine for a preview


def load_board(path: Path = BOARD_PATH) -> cv2.aruco.CharucoBoard:
    c = json.loads(path.read_text())
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c["dictionary"]))
    return cv2.aruco.CharucoBoard((c["squares_x"], c["squares_y"]), c["square_m"], c["marker_m"], dictionary)


class Preview:
    def __init__(self, n_cams: int):
        self.detector = cv2.aruco.CharucoDetector(load_board())
        self.cover = np.zeros((n_cams, GRID, GRID), int)
        self.usable = [0] * n_cams
        self.image: np.ndarray | None = None
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 1024)

    def update(self, bayers: list[np.ndarray | None], status: str, count: bool) -> None:
        """Show the latest frame of every camera. count=True adds detections to the coverage grid."""
        tiles = []
        for cam, bayer in enumerate(bayers):
            if bayer is None:
                tiles.append(np.zeros((512, 640, 3), np.uint8))
                continue
            h, w = bayer.shape
            tile = cv2.resize(cv2.cvtColor(bayer, BAYER_TO_BGR), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            corners, ids, _, _ = self.detector.detectBoard(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY))
            n = 0 if ids is None else len(ids)
            if count and n >= MIN_CORNERS:
                self.usable[cam] += 1
                th, tw = tile.shape[:2]
                cells = {(min(int(y / th * GRID), GRID - 1), min(int(x / tw * GRID), GRID - 1))
                         for x, y in corners.reshape(-1, 2)}
                for r, c in cells:
                    self.cover[cam, r, c] += 1
            self._draw_grid(tile, self.cover[cam])
            if n:
                # OpenCV 5 returns (N, 2) corners; the draw function wants (N, 1, 2).
                cv2.aruco.drawDetectedCornersCharuco(tile, corners.reshape(-1, 1, 2), ids.reshape(-1, 1), (0, 255, 0))
            done = int((self.cover[cam] >= FRAMES_PER_CELL).sum())
            label = f"cam{cam}  corners {n:2d}  usable frames {self.usable[cam]}  cells {done}/{GRID * GRID}"
            cv2.putText(tile, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(tile, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            tiles.append(tile)
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        image = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.putText(image, status, (image.shape[1] // 2 - 120, image.shape[0] // 2 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
        cv2.putText(image, status, (image.shape[1] // 2 - 120, image.shape[0] // 2 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
        self.image = image
        cv2.imshow(WINDOW, image)
        cv2.waitKey(1)

    @staticmethod
    def _draw_grid(tile: np.ndarray, cover: np.ndarray) -> None:
        th, tw = tile.shape[:2]
        overlay = tile.copy()
        for r in range(GRID):
            for c in range(GRID):
                v = cover[r, c]
                color = (0, 0, 255) if v == 0 else (0, 220, 255) if v < FRAMES_PER_CELL else (0, 200, 0)
                p0 = (c * tw // GRID, r * th // GRID)
                p1 = ((c + 1) * tw // GRID - 1, (r + 1) * th // GRID - 1)
                cv2.rectangle(overlay, p0, p1, color, -1)
                cv2.rectangle(tile, p0, p1, color, 1)
        cv2.addWeighted(overlay, 0.15, tile, 0.85, 0, dst=tile)

    def summary(self) -> str:
        lines = []
        for cam in range(len(self.usable)):
            missing = [(r, c) for r in range(GRID) for c in range(GRID) if self.cover[cam, r, c] < FRAMES_PER_CELL]
            lines.append(f"  cam{cam}: {self.usable[cam]} usable frames, "
                         f"{GRID * GRID - len(missing)}/{GRID * GRID} grid cells covered"
                         + (f" (missing row,col: {missing})" if missing else ""))
        return "\n".join(lines)

    def close(self, save_to: Path | None = None) -> None:
        if save_to is not None and self.image is not None:
            cv2.imwrite(str(save_to), self.image)
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)
