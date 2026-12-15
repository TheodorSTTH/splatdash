"""(copy of output/n3dv_sear_steak-10s-12clips/curves/train_curves.py, + CURVES_NOMEM)
Record training curves for ClipGStream's own training scripts without changing them.

Usage (from the ClipGStream repo root):
  python train_curves.py <curves_dir> trainReferenceClip.py|trainSourceClip.py <script args...>

The script runs unchanged via runpy. One wrapper on GaussianModel.update_learning_rate (called once at the
start of every iteration, i.e. after the previous optimizer step) reads the training loop's own locals:
  * every iteration: loss, L1, D-SSIM, PSNR of the training view, anchor count, iteration time, GPU memory
  * every EVAL_EVERY iterations (and once at the final save): renders N_EVAL held-out test views
    (no grad) and computes PSNR, D-SSIM, MS-DSSIM and LPIPS(VGG) exactly as metrics.py defines them
    (D-SSIM = (1-SSIM)/2, MS-DSSIM = (1-MS-SSIM)/2, 8-bit quantised render vs GT).
Evaluation time is excluded from the iteration time.
"""
import csv, os, runpy, sys, time

import torch

CURVES = sys.argv[1]
sys.argv = sys.argv[2:]
sys.path.insert(0, os.getcwd())
EVAL_EVERY = int(os.environ.get('EVAL_EVERY', 25))
N_EVAL = int(os.environ.get('N_EVAL', 12))
os.makedirs(CURVES, exist_ok=True)

from utils.loss_utils import ssim, msssim, l1_loss          # noqa: E402
from utils.image_utils import psnr                          # noqa: E402
import lpipsPyTorch as lp                                   # noqa: E402
from scene import ReferenceClipGaussianModel, SourceClipGaussianModel, ReferenceClipScene, SourceClipScene  # noqa: E402

TRAIN_COLS = ['iteration', 'loss', 'l1', 'dssim_loss_term', 'dssim', 'psnr', 'anchors', 'iter_ms',
              'mem_alloc_mb', 'mem_peak_mb', 'gaussians']
TEST_COLS = ['iteration', 'psnr', 'dssim', 'ms_dssim', 'lpips', 'l1', 'eval_s']

st = dict(clip=None, train_f=None, test_f=None, t_last=None, eval_s=0.0, frame=None, lpips=None,
          views=None, last_eval=None)


def f(x):
    return float(x.item() if torch.is_tensor(x) else x)


def open_logs(clip):
    st['clip'] = clip
    tr = open(os.path.join(CURVES, f'clip{clip:02d}_train.csv'), 'w', newline='')
    te = open(os.path.join(CURVES, f'clip{clip:02d}_test.csv'), 'w', newline='')
    st['train_f'], st['test_f'] = (tr, csv.writer(tr)), (te, csv.writer(te))
    st['train_f'][1].writerow(TRAIN_COLS); st['test_f'][1].writerow(TEST_COLS)


def eval_views(L, step):
    """Render the fixed held-out views with the loop's own render/prefilter functions."""
    t0 = time.perf_counter()
    g = L['gaussians']; scene = L['scene']; pipe = L['pipe']; bg = L['background']
    G = st['frame'].f_globals
    is_ref = type(g).__name__.startswith('Reference')   # ref loop: prefilter gets primitive_type, render clip_id=0
    clip = L['cur_clip']
    if st['views'] is None:
        # getTestCamerasByClipId is built with train_exr (training poses) + test images upstream: use getTestCameras,
        # which official training_report also uses and which covers exactly this clip's frames.
        cams = scene.getTestCameras()
        n = len(cams)
        idx = sorted({round(i * (n - 1) / max(N_EVAL - 1, 1)) for i in range(N_EVAL)})
        st['views'] = []
        for i in idx:
            v = cams[i]
            st['views'].append((v, torch.clamp(v.original_image.cuda(), 0, 1)[None]))
        with open(os.path.join(CURVES, f'clip{clip:02d}_eval_views.txt'), 'w') as fh:
            fh.writelines(f'{i}\t{v.image_name}\t{getattr(v, "time", "")}\n' for i, (v, _) in zip(idx, st['views']))
    if st['lpips'] is None:
        st['lpips'] = lp.LPIPS('vgg', '0.1').cuda().eval()
    vals = {k: [] for k in TEST_COLS[1:6]}
    with torch.no_grad():
        for v, gt in st['views']:
            if is_ref:
                mask = G['prefilter_voxel'](v, g, pipe, bg, clip_id=clip, primitive_type=L['opt'].primitive_type)
                img = G['render'](v, g, pipe, bg, iteration=step, stage='fine', visible_mask=mask,
                                  retain_grad=False, clip_id=0, primitive_type=L['opt'].primitive_type)['render']
            else:
                mask = G['prefilter_voxel'](v, g, pipe, bg, clip_id=clip)
                img = G['render'](v, g, pipe, bg, iteration=step, stage='fine', visible_mask=mask,
                                  retain_grad=False, clip_id=clip, primitive_type=L['opt'].primitive_type)['render']
            img = (torch.clamp(img, 0, 1) * 255).round()[None] / 255      # same 8-bit quantisation as saved PNGs
            vals['psnr'].append(f(psnr(img, gt).mean()))
            vals["dssim"].append(f((1 - ssim(img, gt)[0]) / 2))
            vals['ms_dssim'].append(f((1 - msssim(img, gt)) / 2))
            vals['lpips'].append(f(st['lpips'](img, gt)))
            vals['l1'].append(f(l1_loss(img, gt)))
    dt = time.perf_counter() - t0
    st['test_f'][1].writerow([step] + [sum(x) / len(x) for x in vals.values()] + [round(dt, 3)])
    st['test_f'][0].flush()
    st['last_eval'] = step
    return dt


# CURVES_NOMEM=1: no per-iteration GPU memory columns (torch.cuda.memory_allocated costs ~0.2 ms of CPU per call)
NOMEM = os.environ.get('CURVES_NOMEM', '0') == '1'
ASYNC = os.environ.get('CURVES_ASYNC', '0') == '1'   # no host sync per iteration: CUDA-event timing, deferred values
st['pending'] = []


def flush_pending():
    """CURVES_ASYNC: write the buffered rows (one sync for all of them)."""
    if not st['pending']:
        return
    torch.cuda.synchronize()
    vals = torch.stack([torch.stack(r[1]) for r in st['pending']]).double().cpu().tolist()
    for (it, _, ev0, ev1, rest), v in zip(st['pending'], vals):
        ms = round(ev0.elapsed_time(ev1), 2) if ev0 is not None else ''
        st['train_f'][1].writerow([it, v[0], v[1], v[2], v[2] / 2, v[3]] + [rest[0], ms] + rest[1:])
    st['train_f'][0].flush()
    st['pending'] = []


def record_previous(L, it):
    """Log the iteration that just finished (its locals are still in the loop frame)."""
    if 'loss' not in L or it is None:
        return
    if ASYNC:
        ev1 = torch.cuda.Event(enable_timing=True); ev1.record()
        t = lambda x: x.detach().float().reshape(()) if torch.is_tensor(x) else torch.tensor(float(x), device='cuda')
        st['pending'].append((it, [t(L['loss']), t(L['Ll1']), t(L['ssim_loss']), t(L['psnr_'])], st.get('ev_start'), ev1,
                              [int(L['gaussians'].get_anchor.shape[0]),
                               '' if NOMEM else round(torch.cuda.memory_allocated() / 2**20, 1),
                               '' if NOMEM else round(torch.cuda.max_memory_allocated() / 2**20, 1),
                               int(L['neural_points'].shape[0]) if 'neural_points' in L else '']))
        return
    now = time.perf_counter()
    ms = (now - st['t_last']) * 1000 if st['t_last'] else ''   # t_last is set after any eval
    st['train_f'][1].writerow([
        it, f(L['loss']), f(L['Ll1']), f(L['ssim_loss']), f(L['ssim_loss']) / 2, f(L['psnr_']),
        int(L['gaussians'].get_anchor.shape[0]), round(ms, 2) if ms != '' else '',
        round(torch.cuda.memory_allocated() / 2**20, 1), round(torch.cuda.max_memory_allocated() / 2**20, 1),
        int(L['neural_points'].shape[0]) if 'neural_points' in L else ''])   # Gaussians rasterised this iteration
    st['train_f'][0].flush()


def hook_lr(orig):
    def wrapper(self, iteration, *a, **k):
        fr = sys._getframe(1)
        if fr.f_code.co_name == 'scene_reconstruction':
            L = fr.f_locals
            st['frame'] = fr
            if st['clip'] != L['cur_clip']:
                open_logs(L['cur_clip']); st['views'] = None
            record_previous(L, iteration - 1 if iteration > 0 else None)
            st['eval_s'] = 0.0
            if EVAL_EVERY > 0 and iteration % EVAL_EVERY == 0:   # EVAL_EVERY=0: no evaluation at all (live mode)
                flush_pending()
                st['eval_s'] = eval_views(L, iteration)
            if ASYNC:
                st['ev_start'] = torch.cuda.Event(enable_timing=True); st['ev_start'].record()
            else:
                torch.cuda.synchronize()
            st['t_last'] = time.perf_counter()
        return orig(self, iteration, *a, **k)
    return wrapper


def hook_save(orig):
    def wrapper(self, *a, **k):
        fr = sys._getframe(1)
        if fr.f_code.co_name == 'scene_reconstruction' and st['train_f']:
            L = fr.f_locals
            last = L.get('iteration')
            record_previous(L, last)
            flush_pending()
            if EVAL_EVERY > 0 and last is not None and st['last_eval'] != last + 1:
                eval_views(L, last + 1)
            st['train_f'][0].flush(); st['test_f'][0].flush()
        return orig(self, *a, **k)
    return wrapper


for cls in (ReferenceClipGaussianModel, SourceClipGaussianModel):
    cls.update_learning_rate = hook_lr(cls.update_learning_rate)
for cls in (ReferenceClipScene, SourceClipScene):
    cls.save = hook_save(cls.save)

runpy.run_path(sys.argv[0], run_name='__main__')
