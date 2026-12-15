"""CLIPGS_GPU_IMAGES=1: every training view of the clip on the GPU, at every resolution the schedule uses.

Replaces the per-iteration DataLoader (32 worker processes per loader, a JPEG decode + Lanczos resize per
iteration, the image pickled through shared memory and copied to the GPU from pageable memory, then
downsampled again on the GPU) with one parallel load at the start of the clip:
  * all views are decoded once by a thread pool (Pillow releases the GIL while decoding/resizing);
  * for each scale s of the resolution schedule the ground truth is downsampled ONCE (exactly the
    utils.res_schedule.downscaled_view computation) and kept on the GPU; the full-resolution image is kept on
    the GPU only if the schedule trains at full resolution;
  * camera matrices are moved to the GPU once, so the renderer's .cuda() calls are no-ops (no copies/syncs).
Views are drawn like the DataLoader did: shuffled epochs without replacement (per-clip seeded generator, view_order).
"""
import copy, os, threading, time
from concurrent.futures import ThreadPoolExecutor

import torch

from utils.res_schedule import downscaled_view


def _to_gpu_matrices(cam):
    for name in ('world_view_transform', 'full_proj_transform', 'projection_matrix', 'camera_center'):
        t = getattr(cam, name, None)
        if torch.is_tensor(t):
            setattr(cam, name, t.cuda())


def view_order(n, iterations, clip):
    """The views a clip's training draws, in order: shuffled epochs without replacement, from a generator seeded by
    the clip index (independent of the global torch RNG, so it can be drawn before the clip starts, see prefetch)."""
    g = torch.Generator().manual_seed(1000003 + int(clip))
    out = []
    while len(out) < iterations:
        out += torch.randperm(n, generator=g).tolist()
    return out[:iterations]


def _decode(dataset, idxs, workers, pin):
    """{index: (camera without image, full-resolution uint8 image on the CPU)}. The uint8 values are exactly the
    dataset's 8-bit pixels (ToTensor of the decoded, possibly Lanczos-resized, PIL image)."""
    def one(i):
        cam = dataset[i]
        u8 = cam.original_image.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)
        cam.original_image = None
        return i, cam, (u8.pin_memory() if pin else u8)
    with ThreadPoolExecutor(workers) as ex:
        return {i: (c, u) for i, c, u in ex.map(one, idxs)}


# CLIPGS_PREFETCH=1: clip k+1's training images are decoded on the CPU in a background thread while clip k trains
# (one process for all clips, lossspawn/stream_loop.py); GPUViews of clip k+1 then only uploads them.
_PREFETCH = {}


def start_prefetch(clip, make_dataset, iterations, workers=None):
    workers = workers or int(os.environ.get('CLIPGS_PREFETCH_WORKERS', '8'))
    rec = dict(data=None, error=None, seconds=None)

    def job():
        t0 = time.perf_counter()
        try:
            ds = make_dataset()
            rec['n'] = len(ds)
            need = sorted(set(view_order(len(ds), iterations, clip)))
            rec['data'] = _decode(ds, need, workers, pin=True)
        except Exception as e:      # the clip then decodes its own images
            rec['error'] = repr(e)
        rec['seconds'] = time.perf_counter() - t0
    th = threading.Thread(target=job, daemon=True, name=f'prefetch-clip{clip}')
    rec['thread'] = th
    _PREFETCH[int(clip)] = rec
    th.start()


class GPUViews:
    """The training views of one clip on the GPU, at every resolution the schedule uses. Only the views the clip's
    training will draw are loaded (view_order: with 300 iterations, 300 of the 425 / 750 views). Images are kept as
    uint8 (exactly the 8-bit pixels at full resolution; the downsampled ground truth is rounded to 8 bit, an error of
    at most 0.5/255) and converted to float when a view is drawn."""
    def __init__(self, dataset, scales, clip, iterations, workers=None):
        t0 = time.perf_counter()
        n = len(dataset)
        workers = workers or min(32, os.cpu_count() or 8)
        self.scales = sorted(set(int(s) for s in scales))
        self.order = view_order(n, iterations, clip)
        need = sorted(set(self.order))
        pf = _PREFETCH.pop(int(clip), None)
        src = 'decoded now'
        if pf is not None:
            pf['thread'].join()
            if pf['data'] is not None and pf.get('n') == n and set(pf['data']) == set(need):
                data, src = pf['data'], f"prefetched during the previous clip ({pf['seconds']:.2f} s in the background)"
            else:
                src = f"decoded now (prefetch unusable: {pf.get('error') or 'different views'})"
                data = None
        else:
            data = None
        t_wait = time.perf_counter()
        if data is None:
            data = _decode(dataset, need, workers, pin=False)
        t1 = time.perf_counter()
        self.full, self.views, self.u8 = {}, {s: {} for s in self.scales}, {s: {} for s in self.scales}
        for i in need:
            cam, u8 = data.pop(i)
            _to_gpu_matrices(cam)
            img = u8.cuda(non_blocking=True).float().div_(255)
            for s in self.scales:
                cam.original_image = img
                v = copy.copy(cam if s <= 1 else downscaled_view(cam, s))
                self.u8[s][i] = _quantize(v.original_image)
                v.original_image = None
                self.views[s][i] = v
            meta = copy.copy(cam)          # full-resolution camera: sizes and matrices (prune weights read its size)
            meta.original_image = None
            self.full[i] = meta
            del img
        cam.original_image = None
        t2 = time.perf_counter()
        self.alpha = float(os.environ.get('CLIPGS_MOTION_ALPHA', '0'))
        self.fast_motion = FAST_MOTION
        self.median = None
        if self.alpha > 0:
            self._motion_medians()
        torch.cuda.synchronize()
        self.n, self.pos = n, 0
        mb = sum(t.numel() for s in self.scales for t in self.u8[s].values()) / 2**20
        self.desc = (f'{len(need)} of {n} views (the ones {iterations} iterations draw) on the GPU (uint8) at 1/' +
                     ', 1/'.join(str(s) for s in self.scales) + f' ({mb:.0f} MiB), {src}: wait {t_wait - t0:.2f} s, '
                     f'decode {t1 - t_wait:.2f} s, upload + downsample {t2 - t1:.2f} s, total {time.perf_counter() - t0:.2f} s')
        if self.median is not None:
            self.desc += f'; motion-weighted L1, alpha {self.alpha:g} ({self.motion_desc})'

    def _motion_medians(self):
        """utils/motion_map.py: the per-pixel median of every camera's loaded frames of this clip, at every scale
        (uint8, exact). The weight of a view is computed when it is drawn (weight()), so no weight maps are stored."""
        from utils.motion_map import camera_key
        groups = {}
        for i, cam in self.full.items():
            groups.setdefault(camera_key(cam), []).append(i)
        self.group = {}
        self.median = {s: [] for s in self.scales}
        for g, idx in enumerate(groups.values()):
            for i in idx:
                self.group[i] = g
            for s in self.scales:
                self.median[s].append(torch.stack([self.u8[s][i] for i in idx]).median(dim=0).values)
        s = max(self.scales)
        if FAST_MOTION:   # the same log statistic from the fused difference and the separable blur
            from fused_ngs import _C
            from utils.motion_map import box_blur_separable, blur_radius
            r = blur_radius(self.u8[s][next(iter(self.full))].shape[-1])
            dm = torch.stack([box_blur_separable(_C.view_motion(self.u8[s][i], self.median[s][self.group[i]])[1][None], r).mean()
                              for i in self.full]).mean().item()
        else:
            dm = torch.stack([self._d(i, s).mean() for i in self.full]).mean().item()
        fpc = [len(v) for v in groups.values()]
        self.motion_desc = f'{len(groups)} cameras, {min(fpc)}-{max(fpc)} frames each for the median, mean d {dm:.4f}'

    def _d(self, i, s):
        from utils.motion_map import motion_d
        return motion_d(self.u8[s][i].float() / 255, self.median[s][self.group[i]].float() / 255)

    def next_index(self):
        i = self.order[self.pos % len(self.order)]
        self.pos += 1
        return i

    def view(self, i, s):
        v = self.views[s][i]
        if FAST_MOTION:
            # fused_ngs view_motion: the float image (bit-identical to the line below) and the unblurred motion
            # difference in one pass over the uint8 data; weight(i, s) blurs the difference if asked
            from fused_ngs import _C
            med = self.median[s][self.group[i]] if self.median is not None else _EMPTY_U8()
            v.original_image, d = _C.view_motion(self.u8[s][i], med)
            self._d_last = (i, s, d if d.numel() else None)
        else:
            v.original_image = self.u8[s][i].float().div_(255)
        return v

    def weight(self, i, s):
        """The motion weight map of view i at scale s. CLIPGS_FAST_MOTION: the raw 1 + a d (the loss normalises it,
        weighted_l1(..., normalise=True)), from view()'s fused difference and a separable blur."""
        if self.median is None:
            return None
        from utils.motion_map import loss_weights
        if FAST_MOTION:
            from utils.motion_map import box_blur_separable, blur_radius
            last = getattr(self, '_d_last', None)
            if last is None or last[:2] != (i, s) or last[2] is None:
                self.view(i, s)
                last = self._d_last
            d = last[2]
            return box_blur_separable(d[None], blur_radius(d.shape[-1]))[0].mul_(self.alpha).add_(1)
        return loss_weights(self._d(i, s)[None], self.alpha)[0]


FAST_MOTION = os.environ.get('CLIPGS_FAST_MOTION', '0') == '1'
_EMPTY = {}


def _EMPTY_U8():
    if 'u8' not in _EMPTY:
        _EMPTY['u8'] = torch.empty(0, dtype=torch.uint8, device='cuda')
    return _EMPTY['u8']


def _quantize(img):
    return img.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)


def schedule_scales(res_sched, iterations):
    """Every scale the schedule uses in iterations [0, iterations)."""
    if res_sched is None:
        return [1]
    return sorted({int(res_sched.scale(it)) for it in range(iterations)})
