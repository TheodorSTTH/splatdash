"""Training-resolution schedules for source clips (env CLIPGS_RES), used by trainSourceClip.py.

A schedule maps the iteration to a downscale s >= 1 (an integer, except DashGaussian's first level): that iteration renders at (H // s, W // s) with the same
field of view, against the ground truth downsampled the same way (bilinear with antialiasing, as DashGaussian does).
Evaluation and test renders are untouched (full resolution).

  CLIPGS_RES unset / 'full'   every iteration at full resolution (default, unchanged).
  CLIPGS_RES='fixed:4@0,2@100,1@200'
                               piecewise constant: s = 4 from iteration 0, 2 from 100, 1 from 200.
  CLIPGS_RES='dash' (+ CLIPGS_RES_UNTIL=200, CLIPGS_RES_IMAGES=34)
                               DashGaussian's frequency-based resolution scheduler (Chen et al., CVPR 2025;
                               utils/schedule_utils.TrainingScheduler of github.com/YouyuChen0207/DashGaussian, ported
                               unchanged except for its inputs): the start scale is the largest (<= 8) at which a
                               centred window of each training image's FFT magnitude still holds 1/4 of its energy;
                               32 levels are placed at times proportional to log(captured energy), 1/s^2 is
                               interpolated linearly between levels, s is floored to an integer, and full resolution is
                               reached at CLIPGS_RES_UNTIL (DashGaussian: densify_until_iter). DashGaussian uses all
                               training images for the spectrum; here CLIPGS_RES_IMAGES evenly spaced ones (the clip's
                               views x frames of a fixed camera rig), to keep the per-clip setup short.
"""
import copy
import math
import os

import torch
import torch.nn.functional as F


class FixedSchedule:
    def __init__(self, spec):
        steps = []
        for part in spec.split(','):
            s, it = part.split('@')
            steps.append((int(it), int(s)))
        self.steps = sorted(steps)
        assert self.steps[0][0] == 0, 'the first step must start at iteration 0'
        self.desc = 'fixed ' + ', '.join(f'1/{s} from {it}' for it, s in self.steps)

    def scale(self, iteration):
        s = 1
        for it, sc in self.steps:
            if iteration >= it:
                s = sc
        return s


class DashSchedule:
    """DashGaussian TrainingScheduler, resolution part only (resolution_mode == 'freq')."""

    def __init__(self, images, increase_reso_until):
        self.start_significance_factor = 4
        self.max_reso_scale = 8
        self.reso_sample_num = 32
        self.increase_reso_until = increase_reso_until
        self.next_i = 2
        self._init(images)
        steps, last = [], None
        for it in range(increase_reso_until + 1):
            sc = self.scale(it)
            sc = round(sc, 2) if isinstance(sc, float) else sc
            if sc != last:
                steps.append(f'1/{sc}@{it}'); last = sc
        self.desc = f'dash ({", ".join(steps)}; levels from {len(images)} images)'

    def _init(self, original_images):
        def compute_win_significance(significance_map, scale):
            h, w = significance_map.shape[-2:]
            c = ((h + 1) // 2, (w + 1) // 2)
            win_size = (int(h / scale), int(w / scale))
            return significance_map[..., c[0] - win_size[0] // 2: c[0] + win_size[0] // 2,
                                    c[1] - win_size[1] // 2: c[1] + win_size[1] // 2].sum().item()

        def scale_solver(significance_map, target_significance):
            L, R, T = 0., 1., 64
            for _ in range(T):
                mid = (L + R) / 2
                if compute_win_significance(significance_map, 1 / mid) < target_significance:
                    L = mid
                else:
                    R = mid
            return 1 / mid

        scene_freq_image = None
        for img in original_images:
            img_fft_centered = torch.fft.fftshift(torch.fft.fft2(img), dim=(-2, -1))
            mod = (img_fft_centered.real.square() + img_fft_centered.imag.square()).sqrt()
            scene_freq_image = mod if scene_freq_image is None else scene_freq_image + mod
            e_total = mod.sum().item()
            self.max_reso_scale = min(self.max_reso_scale, scale_solver(mod, e_total / self.start_significance_factor))

        modulation_func = math.log
        self.reso_scales, self.reso_level_significance, self.reso_level_begin = [], [], []
        scene_freq_image /= len(original_images)
        E_total = scene_freq_image.sum().item()
        E_min = compute_win_significance(scene_freq_image, self.max_reso_scale)
        self.reso_level_significance.append(E_min)
        self.reso_scales.append(self.max_reso_scale)
        self.reso_level_begin.append(0)
        for i in range(1, self.reso_sample_num - 1):
            self.reso_level_significance.append((E_total - E_min) * i / (self.reso_sample_num - 1) + E_min)
            self.reso_scales.append(scale_solver(scene_freq_image, self.reso_level_significance[-1]))
            self.reso_level_significance[-2] = modulation_func(self.reso_level_significance[-2] / E_min)
            self.reso_level_begin.append(int(self.increase_reso_until * self.reso_level_significance[-2]
                                             / modulation_func(E_total / E_min)))
        self.reso_level_significance.append(modulation_func(E_total / E_min))
        self.reso_scales.append(1.)
        self.reso_level_significance[-2] = modulation_func(self.reso_level_significance[-2] / E_min)
        self.reso_level_begin.append(int(self.increase_reso_until * self.reso_level_significance[-2]
                                         / modulation_func(E_total / E_min)))
        self.reso_level_begin.append(self.increase_reso_until)

    def scale(self, iteration):
        if iteration >= self.increase_reso_until:
            return 1
        if iteration < self.reso_level_begin[1]:
            return self.reso_scales[0]                    # as upstream: the first level's scale is not floored
        i = 1
        while iteration >= self.reso_level_begin[i + 1]:
            i += 1
        i_now, i_nxt = self.reso_level_begin[i: i + 2]
        s_lst, s_now = self.reso_scales[i - 1: i + 1]
        scale = (1 / ((iteration - i_now) / (i_nxt - i_now) * (1 / s_now ** 2 - 1 / s_lst ** 2) + 1 / s_lst ** 2)) ** 0.5
        return max(1, int(scale))


def from_env(train_cams):
    """The schedule CLIPGS_RES asks for, or None for full resolution throughout."""
    spec = os.environ.get('CLIPGS_RES', 'full')
    if spec == 'full':
        return None
    if spec.startswith('fixed:'):
        return FixedSchedule(spec[len('fixed:'):])
    if spec == 'dash':
        until = int(os.environ.get('CLIPGS_RES_UNTIL', '200'))
        n = int(os.environ.get('CLIPGS_RES_IMAGES', '34'))
        idx = sorted({round(i * (len(train_cams) - 1) / max(n - 1, 1)) for i in range(n)})
        with torch.no_grad():
            imgs = [train_cams[i].original_image.cuda() for i in idx]
            # DashGaussian averages the images' spectra, so they must share a size; undistorted views differ by a
            # few pixels (N3DV: 1327-1334 wide), so centre-crop all of them to the smallest
            h = min(int(im.shape[-2]) for im in imgs); w = min(int(im.shape[-1]) for im in imgs)
            imgs = [im[..., (im.shape[-2] - h) // 2:(im.shape[-2] - h) // 2 + h, (im.shape[-1] - w) // 2:(im.shape[-1] - w) // 2 + w]
                    for im in imgs]
            return DashSchedule(imgs, until)
    raise ValueError(f'CLIPGS_RES={spec!r}')


def downscaled_view(cam, s):
    """A shallow copy of camera `cam` that renders at 1/s resolution (same field of view) with its ground truth
    downsampled to match (on the GPU). s == 1 returns cam itself."""
    if s <= 1:
        return cam
    gt = cam.original_image.cuda()
    small = F.interpolate(gt[None], scale_factor=1 / s, mode='bilinear', recompute_scale_factor=True, antialias=True)[0]
    v = copy.copy(cam)
    v.original_image = small
    v.image_height, v.image_width = int(small.shape[1]), int(small.shape[2])
    v.res_scale = s
    return v
