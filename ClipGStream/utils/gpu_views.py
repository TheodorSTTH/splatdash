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


def _shallow_copy(obj):
    """copy.copy for the camera objects (nn.Modules: copy.copy goes through __reduce_ex__, ~0.1 ms each): the same
    shallow copy (a new instance sharing every attribute value) via the instance dict."""
    new = object.__new__(type(obj))
    new.__dict__.update(obj.__dict__)
    return new


def _to_gpu_matrices_batched(cams):
    """_to_gpu_matrices for many cameras: per matrix name, ONE stacked host->GPU copy (rows are contiguous views)."""
    for name in ('world_view_transform', 'full_proj_transform', 'projection_matrix', 'camera_center'):
        ts = [getattr(c, name, None) for c in cams]
        if not ts or not all(torch.is_tensor(t) and t.device.type == 'cpu' for t in ts) or \
                any(t.shape != ts[0].shape or t.dtype != ts[0].dtype for t in ts):
            for c in cams:
                t = getattr(c, name, None)
                if torch.is_tensor(t):
                    setattr(c, name, t.cuda())
            continue
        g = torch.stack(ts).cuda()
        for j, c in enumerate(cams):
            setattr(c, name, g[j])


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


# CLIPGS_LOAD_SCALE=B > 1 (utils/jpeg_pool.py): images are decoded straight to 1/B of the dataset resolution in
# worker processes; the schedule must then never go below scale B (e.g. CLIPGS_RES=fixed:4@0,2@100 with B=2).
LOAD_SCALE = int(os.environ.get('CLIPGS_LOAD_SCALE', '1'))


def _camera_only(ds, i):
    """FourDGSdataset[i] (colmap) without decoding the image: the same Camera, original_image None, full size."""
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov
    inner = ds.dataset
    W, H = inner.img_whs_cps[i]
    R, T = inner.image_poses[i]
    try:
        FovX, FovY = focal2fov(inner.focal[0], W), focal2fov(inner.focal[0], H)
    except Exception:
        FovX, FovY = focal2fov(inner.focal_cps[i][0], W), focal2fov(inner.focal_cps[i][1], H)
    cam = Camera(colmap_id=i, R=R, T=T, FoVx=FovX, FoVy=FovY, image=torch.zeros(3, 1, 1), gt_alpha_mask=None,
                 image_name=f"{i}", uid=i, data_device=torch.device("cuda"), time=inner.image_times[i], mask=None)
    cam.original_image, cam.image_width, cam.image_height = None, W, H
    return cam


def _decode_scaled(ds, idxs, B):
    """{index: (camera, uint8 [H//B, W//B, 3] CPU image)} + the shared-memory block holding the images."""
    from utils.jpeg_pool import load_scaled
    cams = {i: _camera_only(ds, i) for i in idxs}
    jobs = [(i, ds.dataset.image_paths[i], (c.image_width, c.image_height), (c.image_width // B, c.image_height // B))
            for i, c in cams.items()]
    imgs, shm = load_scaled(jobs)
    return {i: (cams[i], imgs[i]) for i in idxs}, shm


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
            if LOAD_SCALE > 1:
                rec['data'], rec['shm'] = _decode_scaled(ds, need, LOAD_SCALE)
                if BATCH_UPLOAD:    # and the host->GPU copy too, on a side stream (GPUViews only downsamples)
                    flat = _flat_block(rec['data'], need, rec['shm'])
                    if flat is not None:
                        side = torch.cuda.Stream()
                        with torch.cuda.stream(side):
                            rec['gpu_flat'] = flat.cuda()
                            ev = torch.cuda.Event(); ev.record(side)
                        rec['gpu_event'] = ev
            else:
                rec['data'] = _decode(ds, need, workers, pin=os.environ.get('CLIPGS_PREFETCH_PIN', '1') == '1')
        except Exception as e:      # the clip then decodes its own images
            rec['error'] = repr(e)
        rec['seconds'] = time.perf_counter() - t0
    th = threading.Thread(target=job, daemon=True, name=f'prefetch-clip{clip}')
    rec['thread'] = th
    _PREFETCH[int(clip)] = rec
    th.start()


BATCH_UPLOAD = os.environ.get('CLIPGS_BATCH_UPLOAD', '0') == '1'


def _flat_block(data, need, shm):
    """The decoded images of `need` as ONE uint8 CPU tensor over the shared-memory block, if they lie back to back
    there in that order with one size (load_scaled's layout); else None."""
    if shm is None or not need:
        return None
    imgs = [data[i][1] for i in need]
    size = imgs[0].numel()
    base = torch.frombuffer(shm.buf, dtype=torch.uint8)
    if any(t.shape != imgs[0].shape for t in imgs) or any(t.data_ptr() != base.data_ptr() + j * size
                                                            for j, t in enumerate(imgs)):
        return None
    return base[:len(need) * size]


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
        shm = None
        B = LOAD_SCALE
        assert B == 1 or min(self.scales) >= B, f'CLIPGS_LOAD_SCALE={B} but the schedule uses scale {min(self.scales)}'
        if pf is not None:
            pf['thread'].join()
            if pf['data'] is not None and pf.get('n') == n and set(pf['data']) == set(need):
                data, shm, src = pf['data'], pf.get('shm'), f"prefetched during the previous clip ({pf['seconds']:.2f} s in the background)"
            else:
                src = f"decoded now (prefetch unusable: {pf.get('error') or 'different views'})"
                data = None
        else:
            data = None
        t_wait = time.perf_counter()
        if data is None:
            if B > 1:
                data, shm = _decode_scaled(dataset, need, B)
            else:
                data = _decode(dataset, need, workers, pin=False)
        t1 = time.perf_counter()
        self.full, self.views, self.u8 = {}, {s: {} for s in self.scales}, {s: {} for s in self.scales}
        if BATCH_UPLOAD:
            _to_gpu_matrices_batched([data[i][0] for i in need])
        batch = self._batched_upload(data, need, shm, (pf or {}).get('gpu_flat') if src.startswith('prefetched') else None,
                                     (pf or {}).get('gpu_event')) if B > 1 else None
        for i in need:
            cam, u8 = data.pop(i)
            if not BATCH_UPLOAD:
                _to_gpu_matrices(cam)
            if batch is not None:          # BATCH_UPLOAD: one copy + batched downsampling, done above
                for s in self.scales:
                    v = _shallow_copy(cam)
                    self.u8[s][i] = batch[s][i]
                    v.image_height, v.image_width = self.u8[s][i].shape[1:]
                    v.res_scale = s
                    v.original_image = None
                    self.views[s][i] = v
            elif B > 1:                    # decoded at 1/B: the 1/B view keeps the decoded pixels exactly
                u8g = u8.cuda().permute(2, 0, 1).contiguous()   # decoded HWC
                img = u8g.float().div_(255)
                W, H = cam.image_width, cam.image_height
                for s in self.scales:
                    v = copy.copy(cam)
                    if s == B:
                        self.u8[s][i] = u8g
                    else:
                        small = torch.nn.functional.interpolate(img[None], size=(H // s, W // s), mode='bilinear',
                                                                antialias=True)[0]
                        self.u8[s][i] = _quantize(small)
                    v.image_height, v.image_width = self.u8[s][i].shape[1:]
                    v.res_scale = s
                    v.original_image = None
                    self.views[s][i] = v
            else:
              img = u8.cuda(non_blocking=True).float().div_(255)
              for s in self.scales:
                cam.original_image = img
                v = copy.copy(cam if s <= 1 else downscaled_view(cam, s))
                self.u8[s][i] = _quantize(v.original_image)
                v.original_image = None
                self.views[s][i] = v
            meta = _shallow_copy(cam) if BATCH_UPLOAD else copy.copy(cam)   # full-resolution camera: sizes and matrices
            meta.original_image = None
            self.full[i] = meta
            img = None
        cam.original_image = None
        if shm is not None:
            torch.cuda.synchronize()
            del data, u8
            try:
                shm.close()
            except BufferError:            # a tensor view still alive: the mapping goes when it is collected
                pass
            shm.unlink()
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

    def _batched_upload(self, data, need, shm, gpu_flat=None, gpu_event=None):
        """CLIPGS_BATCH_UPLOAD=1: the decoded 1/B images lie back to back in one shared-memory block (job order =
        `need`): upload it with ONE copy and downsample the other scales in batches of 64 (the same per-image
        bilinear antialiased interpolation and quantisation as the per-view path, so identical pixels).
        -> {scale: {index: uint8 [3, h, w] CUDA tensor}}, or None when the layout does not allow it."""
        if not BATCH_UPLOAD or shm is None or not need:
            return None
        flat = _flat_block(data, need, shm)
        if flat is None:
            return None
        if gpu_flat is not None:           # uploaded by the prefetch thread on a side stream
            torch.cuda.current_stream().wait_event(gpu_event)
            gpu_flat.record_stream(torch.cuda.current_stream())
            flat = gpu_flat
        h, w, _ = data[need[0]][1].shape
        big = flat.cuda().view(len(need), h, w, 3).permute(0, 3, 1, 2).contiguous()
        cam0 = data[need[0]][0]
        W, H = cam0.image_width, cam0.image_height
        if any((data[i][0].image_width, data[i][0].image_height) != (W, H) for i in need):
            return None
        out = {}
        for s in self.scales:
            if s == LOAD_SCALE:
                out[s] = {i: big[j] for j, i in enumerate(need)}
                continue
            out[s] = {}
            for c in range(0, len(need), 64):
                small = torch.nn.functional.interpolate(big[c:c + 64].float().div_(255), size=(H // s, W // s),
                                                        mode='bilinear', antialias=True)
                q = _quantize(small)
                for j in range(q.shape[0]):
                    out[s][need[c + j]] = q[j]
        return out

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
            self._blur_last = (i, s, box_blur_separable(d[None], blur_radius(d.shape[-1]))[0])
            return self._blur_last[2] * self.alpha + 1
        return loss_weights(self._d(i, s)[None], self.alpha)[0]


FAST_MOTION = os.environ.get('CLIPGS_FAST_MOTION', '0') == '1'
# CLIPGS_TILE_MASK=1 (needs CLIPGS_FAST_MOTION, CLIPGS_MOTION_ALPHA > 0, CLIPGS_RASTERIZER=accel): from iteration
# CLIPGS_TILE_FROM on, a training render covers only the 16x16 tiles with motion (blurred motion difference above
# CLIPGS_TILE_TAU somewhere in the tile, dilated by CLIPGS_TILE_DILATE tiles) plus a random CLIPGS_TILE_STATIC share
# of the other tiles; the sampled static tiles weigh 1/share in the loss, so every pixel's expected weight is 1.
TILE_MASK = os.environ.get('CLIPGS_TILE_MASK', '0') == '1'
TILE_FROM = int(os.environ.get('CLIPGS_TILE_FROM', '100'))
TILE_TAU = float(os.environ.get('CLIPGS_TILE_TAU', '0.03'))
TILE_STATIC = float(os.environ.get('CLIPGS_TILE_STATIC', '0.25'))
TILE_DILATE = int(os.environ.get('CLIPGS_TILE_DILATE', '1'))
_EMPTY = {}


def _EMPTY_U8():
    if 'u8' not in _EMPTY:
        _EMPTY['u8'] = torch.empty(0, dtype=torch.uint8, device='cuda')
    return _EMPTY['u8']


def _tile_mask(self, i, s, iteration):
    """-> (uint8 [tiles_y, tiles_x] tile mask for the rasteriser, float [1,H,W] pixel loss weights) or None."""
    if not TILE_MASK or iteration < TILE_FROM or self.median is None:
        return None
    import torch.nn.functional as F
    last = getattr(self, '_blur_last', None)
    if last is None or last[:2] != (i, s):
        self.weight(i, s)
        last = self._blur_last
    db = last[2]                                                       # [1,H,W] blurred motion difference
    H, W = db.shape[-2:]
    mv = F.max_pool2d(db[None], 16, 16, ceil_mode=True)[0, 0] > TILE_TAU
    if TILE_DILATE > 0:
        k = 2 * TILE_DILATE + 1
        mv = F.max_pool2d(mv[None, None].float(), k, 1, TILE_DILATE)[0, 0] > 0
    st = (~mv) & (torch.rand(mv.shape, device=mv.device) < TILE_STATIC)
    w_t = mv.float() + st.float() * (1.0 / TILE_STATIC)
    omega = w_t.repeat_interleave(16, 0).repeat_interleave(16, 1)[:H, :W][None].contiguous()
    stats = getattr(self, 'tile_stats', None)
    if stats is None:
        stats = self.tile_stats = torch.zeros(3, device=mv.device)
    stats += torch.stack([mv.float().mean(), (mv | st).float().mean(), torch.ones((), device=mv.device)])
    return (mv | st).to(torch.uint8).contiguous(), omega


GPUViews.tile_mask = _tile_mask


def _quantize(img):
    return img.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)


def schedule_scales(res_sched, iterations):
    """Every scale the schedule uses in iterations [0, iterations)."""
    if res_sched is None:
        return [1]
    return sorted({int(res_sched.scale(it)) for it in range(iterations)})
