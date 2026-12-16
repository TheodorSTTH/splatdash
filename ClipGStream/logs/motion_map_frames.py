"""Figures of the motion maps (utils/motion_map.py) for a few cameras / clips.
Columns: GT frame | per-frame motion map d_t | clip motion map (mean of d over the clip's 25 frames, the 2D signal a
backprojection would use) | spawn density with a long tail (20 % of the budget uniform, 80 % proportional to motion), log scale."""
import sys, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, '.')
from utils.motion_map import motion_magnitude, MOTION_TAU
import os
R = os.environ.get('DATA', 'data/n3dv_sear_steak')
OUT = os.environ.get('OUT', 'output/motion_maps')
CASES = eval(os.environ.get('CASES', '[(3, 1), (8, 5), (10, 12)]'))
os.makedirs(OUT, exist_ok=True)
def load(f, cam):
    im = Image.open(f'{R}/frame{f:06d}/images/cam{cam:02d}.jpg'); im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(255)
FLOOR = 0.2
for clip, cam in CASES:
    ts = (0, 12, 24)
    imgs = torch.stack([load(clip * 25 + t, cam) for t in range(25)]).cuda()
    d = motion_magnitude(imgs)[:, 0].cpu()
    dc = d.mean(0)
    dn = (dc - dc.median()).clamp(min=0)   # camera's noise level subtracted
    p = FLOOR / dc.numel() + (1 - FLOOR) * dn / dn.sum()
    fig, ax = plt.subplots(len(ts), 4, figsize=(22, 4.4 * len(ts)))
    for r, t in enumerate(ts):
        ax[r, 0].imshow(imgs[t].permute(1, 2, 0).cpu()); ax[r, 0].set_title(f'GT  cam{cam:02d}  frame {clip * 25 + t} (clip {clip}, t={t})')
        ax[r, 1].imshow(d[t], cmap='inferno', vmin=0, vmax=0.15); ax[r, 1].contour(d[t] > MOTION_TAU, levels=[0.5], colors='cyan', linewidths=0.6)
        ax[r, 1].set_title(f'motion map d_t = blur|I_t - clip median|   (cyan: d > {MOTION_TAU}, {(d[t] > MOTION_TAU).float().mean() * 100:.1f}% of pixels)')
        if r == 0:
            ax[r, 2].imshow(dc, cmap='inferno', vmin=0, vmax=0.08); ax[r, 2].set_title('clip motion map: mean of d over 25 frames')
            im = ax[r, 3].imshow(np.log10(p * p.numel()), cmap='viridis', vmin=-1, vmax=2)
            ax[r, 3].set_title(f'spawn density: noise subtracted, {int(FLOOR * 100)}% uniform floor (log10 x uniform)'); fig.colorbar(im, ax=ax[r, 3], fraction=0.035)
            top = torch.sort(p.flatten(), descending=True).values.cumsum(0)
            k = int((top < 0.5).sum()) + 1
            ax[r, 3].set_xlabel(f'half of the new anchors land in the top {k / p.numel() * 100:.1f}% of pixels')
        else:
            ax[r, 2].axis('off'); ax[r, 3].axis('off')
        for a in ax[r, :2]: a.set_xticks([]); a.set_yticks([])
    for a in (ax[0, 2], ax[0, 3]): a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); out = f'{OUT}/clip{clip:02d}_cam{cam:02d}.png'; plt.savefig(out, dpi=70); print(out)
