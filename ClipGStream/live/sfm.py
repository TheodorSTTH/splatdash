"""Calibrate the rig from the live stream: COLMAP SfM + a fast dense point cloud on one frame of clip 0, written as
the reference clip's inputs (what data_process/custom_dataset steps 2-6 make offline).

Dense settings: photometric patch-match at <= 800 px (as the N3DV "fast" cloud of logs/densecmp_queue.sh), but with a
window step of 2 pixels. On 12 N3DV cameras at 640x480 (clip 0 trained with camera 0 held out, 800 iterations):
  window step 1, 3 iterations (the N3DV "fast" cloud)   21.0 s   39k points -> 19k anchors   30.83 dB  LPIPS 0.106
  window step 2, 3 iterations (default)                  9.0 s   32k points -> 32k anchors   31.29 dB  LPIPS 0.099
  window step 2, 2 iterations (--pm-iterations 2)        6.4 s   27k points -> 27k anchors   30.86 dB  LPIPS 0.107
  4 source images instead of all, window step 2          6.1 s   13k points                  29.71 dB  LPIPS 0.156
  no dense cloud: the SfM points only                    0 s      1k points                  27.93 dB  LPIPS 0.296
The default cloud is then capped at 25k points by coarser voxels (--max-points; 31.37 dB, LPIPS 0.103 on another SfM
run of the same frames), because 32k reference anchors made every later clip 0.1 s slower.

  .venv/bin/python -m live.sfm --run /dev/shm/clipgs_live/<name> [--frame 12]

Writes, in <run>:
  sparse/0/{cameras,images}.txt   the cameras (PINHOLE, in camXX order), scaled to N3DV's scene scale (below)
  plys/0.ply                      the dense cloud, scaled and voxel-downsampled (0.012): clip 0's initial anchors
  sfm/                            COLMAP workspace (database, models, depth maps) and sfm/report.json
Camera model: PINHOLE. The stream frames are trained as they arrive, so the calibration must not need undistortion; a
lens with strong distortion would need the frames undistorted on the way in (not done).

Scale: a COLMAP reconstruction has an arbitrary scale, but ClipGStream's absolute lengths (anchor voxel size, spawn
noise, the 0.012 voxel downsampling, hash-grid resolution over the scene box) were tuned on N3DV sear_steak. The model
is therefore scaled so the cameras' median scene depth (median over cameras of the median depth of the dense points
each one sees) equals N3DV sear_steak's, 17.46.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import importlib.util

import numpy as np

# scene/colmap_loader.py without the scene package (whose __init__ imports torch: 3 s)
_spec = importlib.util.spec_from_file_location(
    'colmap_loader', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scene', 'colmap_loader.py'))
_cl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cl)
qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary = (_cl.qvec2rotmat, _cl.read_extrinsics_binary,
                                                               _cl.read_intrinsics_binary)

COLMAP = os.environ.get('COLMAP_BIN', '/data/gs/tools/colmap/bin/colmap')
N3DV_MEDIAN_DEPTH = 17.46   # data/n3dv_sear_steak cameras on data/n3dv_densecmp/fast/plys/0.ply
VOXEL = 0.012               # data/n3dv_densecmp/voxel.py (step 6 of the offline preparation)
MAX_POINTS = 25000          # clip 0's anchors: N3DV's live clip 0 had 25k (logs/ref_clip0.sh), which the ~1 s per clip
                            # settings were tuned with; 32k made every later clip 0.1 s slower (1.05 s, falling behind)


class SfMError(RuntimeError):
    pass


def colmap(log, *args):
    t = time.perf_counter()
    with open(log, 'a') as f:
        f.write(f'\n$ colmap {" ".join(args)}\n')
        f.flush()
        r = subprocess.run([COLMAP, *args], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SfMError(f'colmap {args[0]} failed (exit {r.returncode}), see {log}')
    return time.perf_counter() - t


def median_depth(cams, exts, pts):
    """Median over cameras of the median depth of the points each camera sees."""
    meds = []
    for e in exts:
        c = cams[e.camera_id]
        R, t = qvec2rotmat(e.qvec), np.asarray(e.tvec)
        X = pts @ R.T + t
        z = X[:, 2]
        fx, fy, cx, cy = c.params[:4] if c.model == 'PINHOLE' else (c.params[0], c.params[0], *c.params[1:3])
        with np.errstate(divide='ignore', invalid='ignore'):
            u, v = fx * X[:, 0] / z + cx, fy * X[:, 1] / z + cy
        ok = (z > 0) & (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        if ok.sum() > 100:
            meds.append(float(np.median(z[ok])))
    if not meds:
        raise SfMError('no camera sees the dense point cloud')
    return float(np.median(meds))


def write_model_txt(d, cams, exts, s):
    """cameras.txt + images.txt (poses scaled by s) in d; scene/dataset_readers reads these when there is no .bin."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'cameras.txt'), 'w') as f:
        f.write('# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n')
        for cid in sorted(cams):
            c = cams[cid]
            f.write(f'{cid} {c.model} {c.width} {c.height} {" ".join(repr(float(p)) for p in c.params)}\n')
    with open(os.path.join(d, 'images.txt'), 'w') as f:
        f.write('# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] (none)\n')
        for e in exts:
            q, t = e.qvec, np.asarray(e.tvec) * s
            f.write(f'{e.id} {" ".join(repr(float(x)) for x in q)} {" ".join(repr(float(x)) for x in t)} '
                    f'{e.camera_id} {e.name}\n\n')


def calibrate(run, frame=None, shared_intrinsics=False, pm_iterations=3, max_points=MAX_POINTS, log=print):
    """SfM + dense cloud from one frame of clip 0 of the live run; returns the report dict (also sfm/report.json)."""
    from plyfile import PlyData
    import open3d as o3d

    T = {}
    t_all = time.perf_counter()
    clip0 = json.load(open(os.path.join(run, 'clips', '0000.json')))
    n_cams = clip0['cams']
    if frame is None:      # the frame of clip 0 with the fewest repeated images (then the one in the middle)
        rep = np.array([c['repeat'] for c in clip0['per_cam'].values()]).sum(0)
        mid = len(rep) // 2
        frame = clip0['frames'][0] + min(range(len(rep)), key=lambda i: (rep[i], abs(i - mid)))
    W = os.path.join(run, 'sfm')
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    clog = os.path.join(W, 'colmap.log')
    src = os.path.join(run, f'frame{frame:06d}', 'images')
    img = os.path.join(W, 'images')
    shutil.copytree(src, img)
    names = sorted(os.listdir(img))
    log(f'[sfm] frame {frame}: {len(names)} images, COLMAP log {clog}')

    db = os.path.join(W, 'database.db')
    T['features'] = colmap(clog, 'feature_extractor', '--database_path', db, '--image_path', img,
                           '--ImageReader.camera_model', 'PINHOLE',
                           '--ImageReader.single_camera', '1' if shared_intrinsics else '0',
                           '--FeatureExtraction.use_gpu', '1')
    T['matching'] = colmap(clog, 'exhaustive_matcher', '--database_path', db, '--FeatureMatching.use_gpu', '1')
    raw = os.path.join(W, 'sparse')
    os.makedirs(raw)
    T['mapper'] = colmap(clog, 'mapper', '--database_path', db, '--image_path', img, '--output_path', raw,
                         '--Mapper.ba_global_function_tolerance', '0.000001')
    models = sorted(os.listdir(raw))
    if not models:
        raise SfMError(f'COLMAP found no reconstruction: the cameras share too few features ({clog})')
    best = max(models, key=lambda m: len(read_extrinsics_binary(os.path.join(raw, m, 'images.bin'))))
    reg = sorted(e.name for e in read_extrinsics_binary(os.path.join(raw, best, 'images.bin')))
    if len(reg) < len(names):
        raise SfMError(f'COLMAP registered {len(reg)} of {len(names)} cameras (missing: '
                       f'{", ".join(sorted(set(names) - set(reg)))}); {len(models)} separate model(s). '
                       'The cameras need more overlap or texture, or calibrate offline and pass --calib.')
    log(f'[sfm] all {len(reg)} cameras registered ({T["features"]:.1f} + {T["matching"]:.1f} + {T["mapper"]:.1f} s)')

    D = os.path.join(W, 'dense')
    T['undistort'] = colmap(clog, 'image_undistorter', '--image_path', img, '--input_path', os.path.join(raw, best),
                            '--output_path', D, '--output_type', 'COLMAP')
    T['patch_match'] = colmap(clog, 'patch_match_stereo', '--workspace_path', D, '--workspace_format', 'COLMAP',
                              '--PatchMatchStereo.max_image_size', '800', '--PatchMatchStereo.geom_consistency', '0',
                              '--PatchMatchStereo.window_step', '2',
                              '--PatchMatchStereo.num_iterations', str(pm_iterations))
    fused = os.path.join(D, 'fused.ply')
    T['fusion'] = colmap(clog, 'stereo_fusion', '--workspace_path', D, '--workspace_format', 'COLMAP',
                         '--input_type', 'photometric', '--output_path', fused)
    log(f'[sfm] dense cloud ({T["undistort"]:.1f} + {T["patch_match"]:.1f} + {T["fusion"]:.1f} s)')

    t = time.perf_counter()
    cams = read_intrinsics_binary(os.path.join(D, 'sparse', 'cameras.bin'))
    exts = read_extrinsics_binary(os.path.join(D, 'sparse', 'images.bin'))     # sorted by camera number
    for e in exts:
        c = cams[e.camera_id]
        if c.model != 'PINHOLE':
            raise SfMError(f'undistorted camera model is {c.model}, expected PINHOLE')
    sizes = {(cams[e.camera_id].width, cams[e.camera_id].height) for e in exts}
    pcd = o3d.io.read_point_cloud(fused)
    n_fused = len(pcd.points)
    if n_fused < 1000:
        raise SfMError(f'dense cloud has only {n_fused} points')
    med = median_depth(cams, exts, np.asarray(pcd.points))
    s = N3DV_MEDIAN_DEPTH / med
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points) * s)
    voxel = VOXEL
    down = pcd.voxel_down_sample(voxel_size=voxel)
    while len(down.points) > max_points:          # coarser voxels until at most max_points (even spacing, unlike
        voxel *= 1.1                              # the loader's every-n-th-point --ratio)
        down = pcd.voxel_down_sample(voxel_size=voxel)
    pcd = down
    os.makedirs(os.path.join(run, 'plys'), exist_ok=True)
    ply = os.path.join(run, 'plys', '0.ply')
    o3d.io.write_point_cloud(ply, pcd)
    PlyData.read(ply, mmap=False).write(ply)     # as step 6 / voxel.py: through plyfile, which the loader reads with
    sp = os.path.join(run, 'sparse')
    if os.path.islink(sp):
        os.remove(sp)
    shutil.rmtree(sp, ignore_errors=True)
    write_model_txt(os.path.join(sp, '0'), cams, exts, s)
    T['scale_voxel'] = time.perf_counter() - t
    T['total'] = time.perf_counter() - t_all
    cents = np.array([-qvec2rotmat(e.qvec).T @ (np.asarray(e.tvec) * s) for e in exts])
    rep = dict(frame=frame, cams=len(exts), image_sizes=sorted(sizes), shared_intrinsics=shared_intrinsics,
               pm_iterations=pm_iterations,
               focal=[float(cams[e.camera_id].params[0]) for e in exts][:1 if shared_intrinsics else None],
               median_depth_colmap=med, scale=s, fused_points=n_fused, anchors_points=len(pcd.points), voxel=voxel,
               camera_spread=float(np.max(np.linalg.norm(cents - cents.mean(0), axis=1))),
               times_s={k: round(v, 2) for k, v in T.items()})
    json.dump(rep, open(os.path.join(W, 'report.json'), 'w'), indent=1)
    log(f'[sfm] done in {T["total"]:.1f} s: scale x{s:.3f}, {n_fused} fused -> {len(pcd.points)} points after voxel '
        f'{voxel:.4f}; camera spread {rep["camera_spread"]:.2f} (N3DV 6.03)')
    return rep


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--frame', type=int, help='frame to calibrate on (default: clip 0 frame with fewest repeats)')
    p.add_argument('--shared-intrinsics', action='store_true',
                   help='one focal length for all cameras (default: one per camera, which was twice as accurate on '
                        'N3DV, mean camera position error 0.023 vs 0.049 for a rig 6 units across)')
    p.add_argument('--pm-iterations', type=int, default=3, help='patch-match iterations (2: 2.6 s faster, -0.4 dB)')
    p.add_argument('--max-points', type=int, default=MAX_POINTS, help='clip 0 anchors at most (coarser voxels above)')
    a = p.parse_args()
    try:
        calibrate(a.run, a.frame, a.shared_intrinsics, a.pm_iterations, a.max_points)
    except SfMError as e:
        sys.exit(f'[sfm] FAILED: {e}')
