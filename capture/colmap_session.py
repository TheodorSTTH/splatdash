"""Final calibration of a session: COLMAP on the phone photos + frame 0 of every Blackfly take.

    python colmap_session.py ../data/20261213

The Blackfly intrinsics are held fixed at the ChArUco values from calibration.json (from one frame each,
COLMAP pushed some focal lengths 5-10% off). The phone photos get their own, refined intrinsics.
Every take is registered separately, so each take gets its own Blackfly poses (cameras can shift a
fraction of a pixel during a session). The model is then scaled and oriented with the ChArUco board
lying on the table in the --static take:

    world = table board frame, metres, origin at the board's first inner corner, z up (out of the table)

Writes <session>/colmap/ (database, images/ with links, sparse/metric/ = the aligned model) and
<session>/colmap/poses.json (every Blackfly image: K, distortion, OpenCV world->camera R, t, centre).
Needs <session>/phone/ (optional), <session>/calibration.json and the takes. Takes ~10 min on an M1.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from preview import load_board

BAYER_TO_BGR = getattr(cv2, "COLOR_BayerRGGB2BGR_EA", cv2.COLOR_BayerBG2BGR_EA)
# OpenCV board frame has z pointing into the table; rotate 180 deg about x so z points up.
Z_UP = np.diag([1.0, -1.0, -1.0])


def first_frame(take: Path, cam: int) -> tuple[int, np.ndarray]:
    """(tick, BGR image) of the first tick where every camera has a frame."""
    meta = json.loads((take / "meta.json").read_text())
    ticks = [[e["tick"] for e in f] for f in meta["frames"]]
    tick = min(set.intersection(*map(set, ticks)))
    k = ticks[cam].index(tick)
    w, h = meta["width"], meta["height"]
    raw = np.memmap(take / f"cam{cam}.bayer", dtype=np.uint8, mode="r", offset=k * w * h, shape=(h, w))
    return tick, cv2.cvtColor(np.asarray(raw), BAYER_TO_BGR)


def blackfly_takes(session: Path) -> list[str]:
    """Takes with a static camera rig worth registering (not the handheld ChArUco takes)."""
    return sorted(p.name for p in session.iterdir()
                  if (p / "meta.json").exists() and not p.name.startswith("charuco"))


def pose(img: pycolmap.Image) -> np.ndarray:
    T = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    return T.matrix()  # 3x4 [R | t]


def triangulate_board(rec: pycolmap.Reconstruction, session: Path, take: str) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the table board's corners (seen in `take`) with the COLMAP poses -> (COLMAP xyz, board xyz)."""
    board = load_board()
    detector = cv2.aruco.CharucoDetector(board)
    obs: dict[int, list] = {}
    by_name = {img.name: img for img in rec.images.values()}
    for cam in range(4):
        img = by_name.get(f"blackfly/{take}_cam{cam}.png")
        if img is None:
            continue
        _, bgr = first_frame(session / take, cam)
        corners, ids, _, _ = detector.detectBoard(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        norm = img.camera.cam_from_img(corners.reshape(-1, 2).astype(np.float64))
        for i, xy in zip(ids.ravel(), norm):
            obs.setdefault(int(i), []).append((pose(img), xy))
    ids = sorted(i for i, o in obs.items() if len(o) >= 2)
    pts = []
    for i in ids:
        A = np.concatenate([[x * P[2] - P[0], y * P[2] - P[1]] for P, (x, y) in obs[i]])
        X = np.linalg.svd(A)[2][-1]
        pts.append(X[:3] / X[3])
    return np.array(pts), np.asarray(board.getChessboardCorners(), float)[ids]


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) with dst ~= s * R @ src + t, least squares (pycolmap.estimate_sim3d gave None here)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / a.var(0).sum())
    return s, R, md - s * R @ ms


def rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--static", default="calib_start",
                        help="empty-table take whose board defines the world frame. Use one recorded with the board "
                             "where it lay for the phone photos and takes (2026-12-13: calib_check, because the "
                             "board was picked up for the ChArUco take after calib_start)")
    parser.add_argument("--max-image-size", type=int, default=1600, help="SIFT extraction size (phone photos)")
    parser.add_argument("--reuse", action="store_true",
                        help="skip COLMAP and redo only the alignment + reports from the model in colmap/sparse/")
    args = parser.parse_args()
    session = args.session.resolve()
    calib = json.loads((session / "calibration.json").read_text())

    ws = session / "colmap"
    images = ws / "images"
    (images / "blackfly").mkdir(parents=True, exist_ok=True)
    db_path = ws / "database.db"
    t0 = time.time()
    if args.reuse:
        recs = {int(p.name): pycolmap.Reconstruction(p) for p in (ws / "sparse").iterdir() if p.name.isdigit()}
        rec = max(recs.values(), key=lambda r: r.num_reg_images())
        align_and_report(rec, session, calib, args.static, ws, t0)
        return
    db_path.unlink(missing_ok=True)

    # 1. images: links to the phone photos, frame 0 of every take per camera
    phone = []
    if (session / "phone").is_dir():
        link = images / "phone"
        if not link.exists():
            link.symlink_to(Path("..") / ".." / "phone")
        phone = sorted(f"phone/{p.name}" for p in (session / "phone").iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    takes = blackfly_takes(session)
    for take in takes:
        for cam in range(4):
            out = images / "blackfly" / f"{take}_cam{cam}.png"
            if not out.exists():
                cv2.imwrite(str(out), first_frame(session / take, cam)[1])
    print(f"{len(phone)} phone photos, {len(takes)} takes x 4 Blackflies: {', '.join(takes)}")

    # 2. features: phone photos grouped by size (AUTO), one fixed camera per Blackfly
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = args.max_image_size
    ext.sift.max_num_features = 8192
    if phone:
        ro = pycolmap.ImageReaderOptions()
        ro.camera_model = "OPENCV"
        pycolmap.extract_features(db_path, images, image_names=phone, camera_mode=pycolmap.CameraMode.AUTO,
                                  reader_options=ro, extraction_options=ext)
    for c in calib["cameras"]:
        K, d = np.array(c["K"]), c["dist"]
        ro = pycolmap.ImageReaderOptions()
        ro.camera_model = "FULL_OPENCV"  # k1 k2 p1 p2 k3 k4 k5 k6: same model as OpenCV's 5 coefficients
        ro.camera_params = ",".join(map(str, [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *d[:5], 0, 0, 0]))
        pycolmap.extract_features(db_path, images, image_names=[f"blackfly/{t}_cam{c['index']}.png" for t in takes],
                                  camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, extraction_options=ext)
    db = pycolmap.Database.open(db_path)
    bf_cameras = {img.camera_id for img in db.read_all_images() if img.name.startswith("blackfly/")}
    db.close()
    print(f"features {time.time() - t0:.0f}s", flush=True)

    # 3. match + map, Blackfly intrinsics constant
    pycolmap.match_exhaustive(db_path)
    print(f"matching {time.time() - t0:.0f}s", flush=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.constant_cameras = bf_cameras
    (ws / "sparse").mkdir(exist_ok=True)
    recs = pycolmap.incremental_mapping(db_path, images, ws / "sparse", opts)
    if not recs:
        raise SystemExit("COLMAP found no reconstruction")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    print(f"mapping {time.time() - t0:.0f}s: {rec.num_reg_images()}/{len(phone) + 4 * len(takes)} images, "
          f"{rec.num_points3D()} points, {rec.compute_mean_reprojection_error():.2f} px")
    for i, r in recs.items():
        if r is not rec:
            print(f"  (separate model with {r.num_reg_images()} images ignored)")
    names = {img.name for img in rec.images.values()}
    missing = [f"{t}_cam{c}" for t in takes for c in range(4) if f"blackfly/{t}_cam{c}.png" not in names]
    if missing:
        print("WARNING: not registered:", ", ".join(missing))
    for img in rec.images.values():  # check that the Blackfly intrinsics really stayed fixed
        if img.name.startswith("blackfly/"):
            K = np.array(calib["cameras"][int(img.name[-5])]["K"])
            if not np.allclose(img.camera.params[:4], [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], atol=1e-3):
                print(f"WARNING: {img.name} intrinsics changed to {np.round(img.camera.params[:4], 1)}")

    align_and_report(rec, session, calib, args.static, ws, t0)


def align_and_report(rec, session: Path, calib: dict, static: str, ws: Path, t0: float) -> None:
    # 4. metric, z-up world from the table board
    tri, obj = triangulate_board(rec, session, static)
    if len(tri) < 6:
        raise SystemExit(f"only {len(tri)} board corners triangulated in {static}")
    scale, R, t = umeyama(tri, obj)
    resid = np.linalg.norm(scale * tri @ R.T + t - obj, axis=1)
    rec.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(Z_UP @ R), Z_UP @ t))
    print(f"board alignment: {len(tri)} corners, scale {scale:.4f} m/unit, "
          f"residual median {1000 * np.median(resid):.2f} mm, max {1000 * resid.max():.2f} mm")
    out = ws / "sparse" / "metric"
    out.mkdir(parents=True, exist_ok=True)
    rec.write(out)

    # 5. poses per take + checks
    poses = {}
    for img in rec.images.values():
        if not img.name.startswith("blackfly/"):
            continue
        take, cam = img.name[len("blackfly/"):-len(".png")].rsplit("_cam", 1)
        P = pose(img)
        c = calib["cameras"][int(cam)]
        poses.setdefault(take, {})[int(cam)] = {
            "K": c["K"], "dist": c["dist"], "R": P[:, :3].tolist(), "t": P[:, 3].tolist(),
            "centre": (-P[:, :3].T @ P[:, 3]).tolist(),
        }
    (ws / "poses.json").write_text(json.dumps({
        "convention": "OpenCV: x_cam = R @ x_world + t, pixels distorted (undistort with K, dist = OpenCV 5-coef)",
        "world": "metres; table ChArUco board frame (origin at its first inner corner), z up out of the table",
        "image_size": calib["image_size"],
        "static": static,
        "takes": {t: {str(k): v for k, v in sorted(cams.items())} for t, cams in sorted(poses.items())},
    }, indent=1) + "\n")

    ref = poses.get(static, {})
    print(f"\ncamera movement vs {static} (centre mm / rotation deg)")
    print("take          " + "".join(f"     cam{c}      " for c in range(4)))
    for take in sorted(poses):
        row = []
        for c in range(4):
            a, b = poses[take].get(c), ref.get(c)
            if a is None or b is None:
                row.append("       -       ")
                continue
            d = 1000 * np.linalg.norm(np.subtract(a["centre"], b["centre"]))
            r = rot_deg(np.array(a["R"]) @ np.array(b["R"]).T)
            row.append(f"{d:6.1f} {r:6.3f}  ")
        print(f"{take:13s} " + "".join(row))
    print("\nbaselines vs ChArUco calibration.json (independent of where each put the board):")
    cc = {c["index"]: np.array(c["centre"]) for c in calib["cameras"]}
    for a in sorted(ref):
        for b in sorted(ref):
            if a < b:
                col = 1000 * np.linalg.norm(np.subtract(ref[a]["centre"], ref[b]["centre"]))
                cha = 1000 * np.linalg.norm(cc[a] - cc[b])
                print(f"  cam{a}-cam{b}: {col:7.1f} mm vs {cha:7.1f} mm ({col - cha:+.1f})")
    print(f"\nwrote {out} and {ws / 'poses.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
