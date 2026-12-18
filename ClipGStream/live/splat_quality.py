"""Quality of what the viewer gets, against the trained model and the camera images.

For one clip of a finished live run (its frames still in <run>/frameNNNNNN), render at every rig camera:
  model    the decoded Gaussians as the trainer renders them (fp32 after the bf16 decoder)
  packed   after spark's 16-byte packing (fp16 centres, 8-bit colour/opacity/log-scale, 24-bit quaternion)
  pruned   packed, without the Gaussians below an opacity threshold
PSNR against the camera image (training views: an upper bound, but the same for every variant) and against the
model's own render (what packing / pruning loses).

  python -m live.splat_quality --run /dev/shm/clipgs_live/<run> --clip 43
"""
import argparse
import math
import os

import numpy as np
import torch
from PIL import Image

from live import splats as S


def rig_cameras(run, scale_hw=1):
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat
    from scene.cameras import MiniCam
    from utils.graphics_utils import getWorld2View2, getProjectionMatrix, focal2fov
    ext = read_extrinsics_text(os.path.join(run, 'sparse', '0', 'images.txt'))
    intr = read_intrinsics_text(os.path.join(run, 'sparse', '0', 'cameras.txt'))
    cams = []
    for e in sorted(ext, key=lambda e: e.name):
        c = intr[e.camera_id]
        w, h = c.width // scale_hw, c.height // scale_hw
        fx, fy = c.params[0] / scale_hw, c.params[1] / scale_hw
        R, T = np.transpose(qvec2rotmat(e.qvec)), np.array(e.tvec)
        fovx, fovy = focal2fov(fx, w), focal2fov(fy, h)
        wv = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        proj = getProjectionMatrix(znear=0.01, zfar=100, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
        full = wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
        cams.append((e.name, MiniCam(w, h, fovy, fovx, 0.01, 100, wv, full, 0)))
    return cams


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean()))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--clip', type=int, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[0, 12, 24])
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.02, 0.05, 0.1, 0.2])
    a = p.parse_args()
    from gaussian_renderer import render_splats
    pipe = argparse.Namespace(debug=False)
    bg = torch.zeros(3, device='cuda')
    L = S.ClipLoader(os.path.join(a.run, 'model'))
    pc = L.load(a.clip)
    cams = rig_cameras(a.run)
    rows = {}
    for i in a.frames:
        d = S.decode(pc, i)
        pk = S.pack(*d)
        u = S.unpack(pk)
        variants = {'model': d, 'packed': u}
        for th in a.thresholds:
            keep = u[2] >= th
            variants[f'opacity>={th}'] = tuple(t[keep] for t in u)
        img_dir = os.path.join(a.run, f'frame{S.CLIP_SIZE * a.clip + i:06d}', 'images')
        for name, cam in cams:
            gt = torch.from_numpy(np.asarray(Image.open(os.path.join(img_dir, name)).convert('RGB'))).cuda()
            gt = gt.permute(2, 0, 1).float() / 255
            ref = None
            for v, (xyz, rgb, op, sc, q) in variants.items():
                img = render_splats(cam, (xyz, rgb, op[:, None], sc, q), pipe, bg).clamp(0, 1)
                if ref is None:
                    ref = img
                r = rows.setdefault(v, dict(n=[], gt=[], model=[]))
                r['n'].append(xyz.shape[0]); r['gt'].append(psnr(img, gt))
                if v != 'model':
                    r['model'].append(psnr(img, ref))
    print(f'clip {a.clip}, frames {a.frames}, {len(cams)} cameras')
    print(f'{"variant":<16}{"splats":>9}{"MB/frame":>10}{"PSNR vs image":>15}{"PSNR vs model":>15}')
    for v, r in rows.items():
        n = np.mean(r['n'])
        vm = f'{np.mean(r["model"]):.2f}' if r['model'] else '-'
        print(f'{v:<16}{n:>9.0f}{16 * n / 1e6:>10.2f}{np.mean(r["gt"]):>15.2f}{vm:>15}')


if __name__ == '__main__':
    main()
