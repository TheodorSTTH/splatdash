"""Calibrate the rig from ChArUco recordings: per-camera intrinsics + camera poses.

    python calibrate_charuco.py ../data/20261213

Uses <session>/charuco (handheld board) and <session>/calib_start (board lying on the table):

1. Intrinsics (K + distortion) per camera from every handheld view with enough corners.
2. Camera poses in the *table frame*: the static board in calib_start, seen by every camera, defines
   the world (origin at the board's first corner, metres, z = table normal).
3. Cross-check: camera-to-camera poses from handheld frames where two cameras see the board at the
   same moment, compared with the table-frame poses. Agreement within a few mm / tenths of a degree
   means the calibration is consistent.

Writes <session>/calibration.json (OpenCV convention: x_cam = R @ x_world + t).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from preview import load_board

MIN_CORNERS = 8
BAYER_TO_BGR = getattr(cv2, "COLOR_BayerRGGB2BGR_EA", cv2.COLOR_BayerBG2BGR_EA)


def frames(take: Path, cam: int):
    meta = json.loads((take / "meta.json").read_text())
    w, h = meta["width"], meta["height"]
    raw = np.memmap(take / f"cam{cam}.bayer", dtype=np.uint8, mode="r").reshape(-1, h, w)
    for k, entry in enumerate(meta["frames"][cam]):
        yield entry["tick"], cv2.cvtColor(cv2.cvtColor(np.asarray(raw[k]), BAYER_TO_BGR), cv2.COLOR_BGR2GRAY)


def detect(detector, board, gray) -> tuple[np.ndarray, np.ndarray] | None:
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    obj, img = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 1, 3).astype(np.float32), img.reshape(-1, 1, 2).astype(np.float32)


def to_T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def calibrate_intrinsics(views, size):
    K0 = np.array([[1250, 0, size[0] / 2], [0, 1250, size[1] / 2], [0, 0, 1]], float)
    objs, imgs = [v[0] for v in views], [v[1] for v in views]
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, K0, None, flags=flags)
    # Drop the worst 10% of views (motion blur, a bent board) and refit.
    errs = [np.sqrt(np.mean(np.sum((i.reshape(-1, 2) - cv2.projectPoints(o, r, t, K, dist)[0].reshape(-1, 2)) ** 2, 1)))
            for o, i, r, t in zip(objs, imgs, rvecs, tvecs)]
    keep = np.argsort(errs)[: max(5, int(len(errs) * 0.9))]
    rms, K, dist, _, _ = cv2.calibrateCamera([objs[j] for j in keep], [imgs[j] for j in keep], size, K, dist,
                                             flags=flags)
    return rms, K, dist, len(keep)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--charuco", default="charuco", help="handheld board take")
    parser.add_argument("--static", default="calib_start", help="take with the board lying on the table")
    parser.add_argument("--intrinsics-from", nargs="*", type=Path, default=[],
                        help="extra handheld takes (e.g. from an earlier session with untouched lenses) whose "
                             "views are added to the intrinsics fit only")
    args = parser.parse_args()

    board = load_board()
    detector = cv2.aruco.CharucoDetector(board)
    meta = json.loads((args.session / args.charuco / "meta.json").read_text())
    size = (meta["width"], meta["height"])
    n_cams = len(meta["frames"])

    # 1. intrinsics + per-tick board poses from the handheld take
    cams, handheld = [], [dict() for _ in range(n_cams)]
    for cam in range(n_cams):
        views = {tick: v for tick, gray in frames(args.session / args.charuco, cam)
                 if (v := detect(detector, board, gray)) is not None}
        extra = [v for take in args.intrinsics_from for _, gray in frames(take, cam)
                 if (v := detect(detector, board, gray)) is not None]
        rms, K, dist, used = calibrate_intrinsics(list(views.values()) + extra, size)
        for tick, (obj, img) in views.items():
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist)
            if ok:
                handheld[cam][tick] = to_T(rvec, tvec)  # board -> cam
        cams.append({"K": K, "dist": dist, "rms": rms, "views": used})
        print(f"cam{cam}: intrinsics from {used} views, rms {rms:.2f} px, "
              f"fx {K[0, 0]:.0f} fy {K[1, 1]:.0f} cx {K[0, 2]:.0f} cy {K[1, 2]:.0f} k1 {dist[0, 0]:+.3f}")

    # 2. poses in the table frame from the static board (median over the frames of the take)
    print()
    for cam, c in enumerate(cams):
        poses, errs = [], []
        for _, gray in frames(args.session / args.static, cam):
            v = detect(detector, board, gray)
            if v is None:
                continue
            ok, rvec, tvec = cv2.solvePnP(v[0], v[1], c["K"], c["dist"])
            if ok:
                proj = cv2.projectPoints(v[0], rvec, tvec, c["K"], c["dist"])[0]
                errs.append(np.sqrt(np.mean(np.sum((proj - v[1]).reshape(-1, 2) ** 2, 1))))
                poses.append((rvec.ravel(), tvec.ravel(), len(v[0])))
        if not poses:
            raise SystemExit(f"cam{cam}: the table board isn't detected in {args.static}")
        rvec = np.median([p[0] for p in poses], axis=0)
        tvec = np.median([p[1] for p in poses], axis=0)
        c["T"] = to_T(rvec, tvec)  # world (table board) -> cam
        centre = -c["T"][:3, :3].T @ c["T"][:3, 3]
        c["centre"] = centre
        print(f"cam{cam}: table board {poses[0][2]} corners, rms {np.median(errs):.2f} px, "
              f"camera at ({centre[0]:+.3f}, {centre[1]:+.3f}, {centre[2]:+.3f}) m, "
              f"{np.linalg.norm(centre):.2f} m from the board corner")

    # 3. cross-check against handheld frames seen by two cameras at once
    print("\npair     shared  table-frame vs handheld (median): rotation   translation   baseline")
    worst = 0.0
    for a in range(n_cams):
        for b in range(a + 1, n_cams):
            shared = sorted(set(handheld[a]) & set(handheld[b]))
            if len(shared) < 3:
                print(f"cam{a}-cam{b}   {len(shared):4d}  (too few shared views)")
                continue
            T_ab_table = cams[b]["T"] @ np.linalg.inv(cams[a]["T"])  # cam a -> cam b
            drot, dtr = [], []
            for tick in shared:
                T_ab = handheld[b][tick] @ np.linalg.inv(handheld[a][tick])
                D = np.linalg.inv(T_ab_table) @ T_ab
                drot.append(rot_deg(D[:3, :3]))
                dtr.append(np.linalg.norm(T_ab[:3, 3] - T_ab_table[:3, 3]))
            base = np.linalg.norm(cams[a]["centre"] - cams[b]["centre"])
            worst = max(worst, float(np.median(dtr)))
            print(f"cam{a}-cam{b}   {len(shared):4d}  {np.median(drot):8.2f} deg  {1000 * np.median(dtr):8.1f} mm"
                  f"   {1000 * base:6.0f} mm")

    out = {
        "convention": "OpenCV: x_cam = R @ x_world + t; world = table ChArUco board frame, metres",
        "image_size": list(size),
        "board": json.loads(Path(__file__).with_name("charuco.json").read_text()),
        "cameras": [{"index": i, "K": c["K"].tolist(), "dist": c["dist"].ravel().tolist(),
                     "R": c["T"][:3, :3].tolist(), "t": c["T"][:3, 3].tolist(),
                     "centre": c["centre"].tolist(), "intrinsics_rms_px": c["rms"], "views": c["views"]}
                    for i, c in enumerate(cams)],
        "sources": {"handheld": args.charuco, "static": args.static,
                    "intrinsics_from": [str(t) for t in args.intrinsics_from]},
    }
    (args.session / "calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {args.session / 'calibration.json'}")


if __name__ == "__main__":
    main()
