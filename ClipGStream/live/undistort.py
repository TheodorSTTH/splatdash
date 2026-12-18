"""Undistort the live run's frames in place, clip by clip, between the camera server and the trainer.

  python -m live.undistort --run /dev/shm/clipgs_live/<run>      (live/pipeline.py starts it after calibration)

live/sfm.py estimates each lens's distortion from the scene (COLMAP RADIAL model) and writes
<run>/sparse/0/undistort.json: per camera image name, the distorted camera (K, dist: OpenCV k1 k2 p1 p2) and the
undistorted pinhole camera K_new at the same image size (cropped so that no pixel is blank). sparse/0/cameras.txt
holds K_new, so training sees ideal pinhole cameras.

For clip k: wait for <run>/clips/KKKK.json (the server's), remap every camXX.jpg of its frames
(cv2.remap, bilinear), re-encode (JPEG quality --quality) and replace the file, then write <run>/clips/KKKK.ready
(the trainer's ready signal when frames are undistorted). About 3 ms of CPU per 640x480 image, spread over --workers
threads (OpenCV releases the GIL): 10 cameras x 25 fps is about 0.8 of a core, and a clip is ready ~0.2 s after the
server finishes it.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time

import cv2
import numpy as np


def log(msg):
    print(f'{time.strftime("%H:%M:%S")} [undistort] {msg}', flush=True)


def load_maps(run):
    with open(os.path.join(run, 'sparse', '0', 'undistort.json')) as f:
        u = json.load(f)
    maps = {}
    for name, c in u['cameras'].items():
        K, dist, Kn = np.array(c['K']), np.array(c['dist']), np.array(c['K_new'])
        w, h = c['size']
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, Kn, (w, h), cv2.CV_16SC2)
        maps[name] = (m1, m2, (w, h))
    return maps


def undistort_file(path, m, quality):
    m1, m2, (w, h) = m
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'cannot decode {path}')
    if (img.shape[1], img.shape[0]) != (w, h):
        raise ValueError(f'{path} is {img.shape[1]}x{img.shape[0]}, the calibration is {w}x{h}')
    out = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ok, enc = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    tmp = path + '.tmp'
    enc.tofile(tmp)
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--quality', type=int, default=95)
    p.add_argument('--parent', type=int, help='exit when this process is gone')
    a = p.parse_args()
    cv2.setNumThreads(1)
    maps = load_maps(a.run)
    log(f'{len(maps)} cameras: {", ".join(sorted(maps))}')
    pool = concurrent.futures.ThreadPoolExecutor(a.workers)
    clips = os.path.join(a.run, 'clips')
    k, t_idle = 0, time.monotonic()
    while True:
        man = os.path.join(clips, f'{k:04d}.json')
        ready = os.path.join(clips, f'{k:04d}.ready')
        if os.path.exists(os.path.join(a.run, 'STOP')):
            log('STOP file: stopping')
            return
        if a.parent and not os.path.exists(f'/proc/{a.parent}'):
            log('parent gone: stopping')
            return
        if os.path.exists(ready):                         # restarted: this clip is done
            k += 1
            continue
        if not os.path.exists(man):
            time.sleep(0.01)
            continue
        t0 = time.perf_counter()
        m = json.load(open(man))
        jobs, missing = [], 0
        for j in range(*m['frames']):
            d = os.path.join(a.run, f'frame{j:06d}', 'images')
            try:
                names = sorted(os.listdir(d))
            except FileNotFoundError:            # deleted by the server's RAM cap (the trainer is far behind)
                missing += 1
                continue
            for name in names:
                if name.endswith('.jpg'):
                    if name not in maps:
                        sys.exit(f'[undistort] {d}/{name}: no such camera in the calibration')
                    jobs.append(pool.submit(undistort_file, os.path.join(d, name), maps[name], a.quality))
        for f in jobs:
            try:
                f.result()
            except FileNotFoundError:
                missing += 1
        dt = time.perf_counter() - t0
        if missing:
            log(f'clip {k}: {missing} frames or images were deleted before they were undistorted')
        write_json(ready, dict(clip=k, images=len(jobs), missing=missing, undistort_s=round(dt, 3),
                               written=time.time()))
        if k < 3 or k % 50 == 0:
            log(f'clip {k}: {len(jobs)} images in {dt:.2f} s')
        k += 1


if __name__ == '__main__':
    main()
