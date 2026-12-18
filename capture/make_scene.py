"""Turn a calibrated session into nerfstudio-format scenes for training (run colmap_session.py first).

    python make_scene.py ../data/20261213 static                  # background: phone photos + empty-table Blackfly frames
    python make_scene.py ../data/20261213 take_02 --ticks 50:200  # one take, every Blackfly frame in the range

Writes <session>/scenes/<name>/:
    transforms.json      nerfstudio format, PINHOLE (images are undistorted), per-frame intrinsics,
                         world = metres, table board frame, z up. Take frames also carry "time" (tick) and
                         "camera" (0-3); the static scene's frames carry "camera" ("phone" or 0-3).
    images/ images_2/ images_4/ images_8/   undistorted 1280x1024 images and smaller copies
    sparse_pc.ply        COLMAP points (static scene: points seen by the static images only;
                         a take: those plus the points from the take's own frame 0)
    masks/               (takes only) 255 where the frame differs from the empty table (the --static take),
                         i.e. the moving object, its shadow and anything else added to the scene

Phone photos are undistorted, centre-cropped from 4:3 to 5:4 and resized to 1280x1024 so that every image
in a scene has the same size (load_nerfstudio requires it).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from colmap_session import BAYER_TO_BGR, pose

DOWNSCALES = (1, 2, 4, 8)
MASK_THRESHOLD = 30  # 0-255 difference (after a blur) that counts as "changed"


class Undistorter:
    """Undistort (and optionally crop/resize) one COLMAP camera to a pinhole camera of size `out_size`."""

    def __init__(self, cam: pycolmap.Camera, out_size: tuple[int, int]):
        p = np.asarray(cam.params, float)
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
        model = cam.model.name
        dist = p[4:9] if model == "FULL_OPENCV" else p[4:8] if model == "OPENCV" else None
        if dist is None:
            raise ValueError(f"camera model {model} not supported")
        W, H = out_size
        # Downscale big (phone) images first so the remap doesn't alias: crop region ~= output size.
        crop_w = min(cam.width, cam.height * W / H)
        self.pre = W / crop_w if crop_w > 1.5 * W else 1.0
        size = (round(cam.width * self.pre), round(cam.height * self.pre))
        K_in = K.copy()
        K_in[:2] *= self.pre
        # Largest pinhole view with no black borders (alpha=0), then centre-crop to W:H and scale.
        newK, _ = cv2.getOptimalNewCameraMatrix(K_in, dist, size, 0, size)
        cw, ch = min(size[0], size[1] * W / H), min(size[1], size[0] * H / W)
        x0, y0 = (size[0] - cw) / 2, (size[1] - ch) / 2
        s = W / cw
        self.K = np.array([[newK[0, 0] * s, 0, (newK[0, 2] - x0) * s],
                           [0, newK[1, 1] * s, (newK[1, 2] - y0) * s], [0, 0, 1]])
        self.size = size
        self.maps = cv2.initUndistortRectifyMap(K_in, dist, None, self.K, out_size, cv2.CV_16SC2)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        if self.pre != 1.0:
            bgr = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)
        return cv2.remap(bgr, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def c2w_opengl(img: pycolmap.Image) -> list:
    P = pose(img)
    c2w = np.eye(4)
    c2w[:3, :3] = P[:, :3].T
    c2w[:3, 3] = -P[:, :3].T @ P[:, 3]
    c2w[:3, 1:3] *= -1  # OpenCV (y down, z forward) -> OpenGL/nerfstudio (y up, z back)
    return c2w.tolist()


def frames_of(take: Path, ticks: tuple[int, int] | None):
    """(tick, [raw frame per camera]) for ticks where every camera has a frame."""
    meta = json.loads((take / "meta.json").read_text())
    w, h = meta["width"], meta["height"]
    per_cam = [{e["tick"]: k for k, e in enumerate(f)} for f in meta["frames"]]
    raws = [np.memmap(take / f"cam{c}.bayer", dtype=np.uint8, mode="r").reshape(-1, h, w) for c in range(len(per_cam))]
    for tick in sorted(set.intersection(*(set(p) for p in per_cam))):
        if ticks is None or ticks[0] <= tick < ticks[1]:
            yield tick, [raws[c][per_cam[c][tick]] for c in range(len(per_cam))]


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    data = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = xyz, rgb
    path.write_bytes(header.encode() + data.tobytes())


def mask(frame: np.ndarray, empty: np.ndarray) -> np.ndarray:
    d = cv2.absdiff(cv2.GaussianBlur(frame, (7, 7), 0), cv2.GaussianBlur(empty, (7, 7), 0)).max(axis=2)
    m = (d > MASK_THRESHOLD).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("name", help='"static" or a take name, e.g. take_02')
    parser.add_argument("--ticks", help="take only: start:end tick range (end exclusive), default all")
    parser.add_argument("--png", action="store_true", help="lossless PNG instead of JPEG (quality 95), ~5x bigger")
    args = parser.parse_args()
    session = args.session.resolve()
    rec = pycolmap.Reconstruction(session / "colmap" / "sparse" / "metric")
    by_name = {img.name: img for img in rec.images.values()}
    size = tuple(json.loads((session / "calibration.json").read_text())["image_size"])
    out = session / "scenes" / args.name
    for d in DOWNSCALES:
        (out / ("images" if d == 1 else f"images_{d}")).mkdir(parents=True, exist_ok=True)
    ext = ".png" if args.png else ".jpg"
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if args.png else [cv2.IMWRITE_JPEG_QUALITY, 95]
    undistorters: dict[int, Undistorter] = {}

    def undistorter(img: pycolmap.Image) -> Undistorter:
        if img.camera_id not in undistorters:
            undistorters[img.camera_id] = Undistorter(img.camera, size)
        return undistorters[img.camera_id]

    def entry(img: pycolmap.Image, name: str, **extra) -> dict:
        K = undistorter(img).K
        return {"file_path": f"images/{name}{ext}", "transform_matrix": c2w_opengl(img),
                "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": size[0], "h": size[1], **extra}

    def save(name: str, bgr: np.ndarray) -> None:
        for d in DOWNSCALES:
            im = bgr if d == 1 else cv2.resize(bgr, (size[0] // d, size[1] // d), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / ("images" if d == 1 else f"images_{d}") / f"{name}{ext}"), im, params)

    def blackfly(take: str, cam: int) -> pycolmap.Image:
        img = by_name.get(f"blackfly/{take}_cam{cam}.png")
        if img is None:
            raise SystemExit(f"{take} cam{cam} isn't in the COLMAP model; run colmap_session.py (again)")
        return img

    frames, jobs = [], []
    # Empty-table takes recorded in the same scene state as the phone photos and takes: the --static take of
    # colmap_session.py and calib_end (calib_start can differ, e.g. the board was moved after it on 2026-12-13).
    ref = json.loads((session / "colmap" / "poses.json").read_text())["static"]
    static_takes = list(dict.fromkeys([ref, "calib_end"]))
    static_ids = {i.image_id for i in rec.images.values()
                  if i.name.startswith("phone/") or i.name.startswith(tuple(f"blackfly/{t}_" for t in static_takes))}
    point_ids = static_ids
    if args.name == "static":
        for img in sorted(rec.images.values(), key=lambda i: i.name):
            if img.name.startswith("phone/"):
                name = "phone_" + Path(img.name).stem
                frames.append(entry(img, name, camera="phone"))
                path = session / img.name
                jobs.append((name, img, lambda p=path: cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)))
        for take in static_takes:
            if not (session / take).exists():
                continue
            _, raws = next(frames_of(session / take, None))
            for cam, raw in enumerate(raws):
                img = blackfly(take, cam)
                name = f"{take}_cam{cam}"
                frames.append(entry(img, name, camera=cam))
                jobs.append((name, img, lambda r=raw: cv2.cvtColor(np.asarray(r), BAYER_TO_BGR)))
    else:
        take = session / args.name
        ticks = tuple(int(v) for v in args.ticks.split(":")) if args.ticks else None
        imgs = [blackfly(args.name, cam) for cam in range(4)]
        point_ids = static_ids | {i.image_id for i in imgs}
        _, empty_raws = next(frames_of(session / ref, None))
        empties = [undistorter(imgs[c])(cv2.cvtColor(np.asarray(r), BAYER_TO_BGR)) for c, r in enumerate(empty_raws)]
        (out / "masks").mkdir(exist_ok=True)
        for tick, raws in frames_of(take, ticks):
            for cam, raw in enumerate(raws):
                name = f"frame_{tick:05d}_cam{cam}"
                frames.append(entry(imgs[cam], name, camera=cam, time=tick))
                jobs.append((name, imgs[cam], lambda r=raw: cv2.cvtColor(np.asarray(r), BAYER_TO_BGR)))
        if not frames:
            raise SystemExit(f"no frames in {args.ticks}")

    def run(job) -> None:
        name, img, load = job
        bgr = undistorter(img)(load())
        save(name, bgr)
        if args.name != "static":
            cam = int(name[-1])
            cv2.imwrite(str(out / "masks" / f"{name}.png"), mask(bgr, empties[cam]))

    for img in {j[1].camera_id: j[1] for j in jobs}.values():  # build the maps before the threads start
        undistorter(img)
    with ThreadPoolExecutor() as pool:
        for k, _ in enumerate(pool.map(run, jobs), 1):
            if k % 100 == 0 or k == len(jobs):
                print(f"\r{k}/{len(jobs)} images", end="", flush=True)
    print()

    pts = [p for p in rec.points3D.values() if any(e.image_id in point_ids for e in p.track.elements)]
    write_ply(out / "sparse_pc.ply", np.array([p.xyz for p in pts]), np.array([p.color for p in pts]))
    (out / "transforms.json").write_text(json.dumps({
        "camera_model": "PINHOLE",
        "world": "metres; table ChArUco board frame (origin at its first inner corner), z up out of the table",
        "source": {"session": session.name, "scene": args.name, "ticks": args.ticks},
        "ply_file_path": "sparse_pc.ply",
        "frames": frames,
    }, indent=1) + "\n")
    print(f"wrote {out}: {len(frames)} images, {len(pts)} points")


if __name__ == "__main__":
    main()
