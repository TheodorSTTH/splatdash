"""Loss-guided residual anchors for a ClipGStream source clip (replaces per-clip COLMAP dense stereo).

For source clip k (k >= 1), given the trained model of clip k-1 in --model_path:
  1. Initial scene = reference anchors + (1-r)*N residual anchors carried over from clip k-1
     (for k = 1 there are no residuals to carry, so all N anchors are new).
     Carried anchors are the clip k-1 residuals with the highest accumulated neural opacity when the
     clip k-1 model is rendered from clip k's training cameras.
     The initial scene is rendered with clip k-1's trained features and motion field frozen at its last frame.
  2. Initial loss map per training camera = per-pixel training loss (1-l)*L1 + l*(1-SSIM)
     averaged over the clip's frames; also the rendered depth (median over frames).
  3. Voxel backprojection: every (downsampled) pixel casts a ray through a voxel grid over the motion
     field's region (bounding box of the reference anchors). Exact traversal: each voxel the ray crosses
     gets the pixel loss weighted by the ray's length inside the voxel. Per camera and voxel:
       s_c(v) = sum(loss*len)/sum(len)   (mean error this camera sees at v)
       W_c(v) = sum(w*len)/sum(len)      (depth weight: 1 in front of / around the rendered surface,
                                          --behind_w behind it, so newcomers are not suppressed)
  4. Agreement across cameras: score(v) = percentile_q over cameras that see v of s_c(v)*W_c(v),
     zero if fewer than --min_cams cameras see v. Times the edge prior (1 + alpha*closeness to the
     grid boundary). Normalised to a probability p(v).
  5. r*N voxels are drawn from p (with replacement), one anchor at a uniform random position in each.
--method random draws the r*N voxels uniformly from the voxels seen by >= min_cams cameras instead.
--method motion: as loss, but the per-camera map is the clip motion map of the ground truth (utils/motion_map.py:
  mean over the clip's frames of blur|I_t - clip median|, minus the camera's median motion level, clamped at 0), no
  initial-scene rendering (depth weights all 1, so pass 2 only decodes the clip's images), no edge prior, and the r*N
  new anchors are drawn from p(v) = floor * uniform over seen voxels + (1 - floor) * score(v) / sum(score)  (--floor).
--method track: no images, no rendering. The clip k-1 model is evaluated at --track_times times of its clip (its own
  hash grid and MLPs). Per anchor: how far its children move (opacity-weighted displacement from their mean position),
  plus how much their opacity and colour change (times the anchor's scale, so all terms are lengths). (1 - floor) of the
  r*N new anchors are drawn proportional to that score, each at the position of one of the anchor's children at a
  random sampled time (chosen by opacity) plus Gaussian noise of --track_sigma voxels; floor of them uniformly from the
  voxels inside >= min_cams training-camera frusta (voxel centres projected into the cameras; no ray tracing).
Carry-over (all methods): if training of clip k-1 saved history/point/{k-1}.carry_score.npy (CLIPGS_CARRY_SCORE=1:
  per residual anchor, the sum of its children's opacity over the training renders after the last pruning), the top
  (1-r)*N residuals by that score are carried and pass 1 (rendering every training view) is skipped.
--method none writes an empty residual set.
Writes the residual .ply that ClipGStream's trainSourceClip.py loads, plus a JSON log and diagnostics.
"""
import argparse, copy, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams  # noqa: E402
from scene import ReferenceClipScene, ReferenceClipGaussianModel, SourceClipScene, SourceClipGaussianModel  # noqa: E402
from scene.dataset_readers import sceneLoadTypeCallbacks  # noqa: E402
from scene.spacetime_dataset import FourDGSdataset  # noqa: E402
from utils import stream_cache  # noqa: E402
from gaussian_renderer import prefilter_voxel, generate_full_neural_gaussians  # noqa: E402
# Rasterizer: 'snug' (default) = SnugBox + AccuTile tile binning (submodules/diff-gaussian-rasterization-snug):
# identical images and gradients, fewer Gaussian-tile pairs. CLIPGS_RASTERIZER=orig selects the original.
import os as _os
from utils.rasterizer_select import GaussianRasterizationSettings, GaussianRasterizer  # noqa: E402  (CLIPGS_RASTERIZER)
from utils.loss_utils import ssim  # noqa: E402
from plyfile import PlyData, PlyElement  # noqa: E402

T0 = time.perf_counter()
timings = {}


def tick(name, t):
    torch.cuda.synchronize()
    timings[name] = round(time.perf_counter() - t, 3)
    return time.perf_counter()


# ----------------------------------------------------------------------------------------------- args
parser = argparse.ArgumentParser()
lp, op, pp, hp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser), ModelHiddenParams(parser)
parser.add_argument('--configs', type=str)
parser.add_argument('--clip', type=int, required=True, help='source clip to create residual anchors for')
parser.add_argument('--method', choices=['loss', 'random', 'motion', 'track', 'none'], default='loss')
parser.add_argument('--N', type=int, default=120000, help='residual anchors per source clip (excl. reference)')
parser.add_argument('--r', type=float, default=0.5, help='share of the N anchors that are new')
parser.add_argument('--grid', type=int, default=256, help='voxels along the longest axis of the grid')
parser.add_argument('--map_scale', type=int, default=4, help='loss map downsampling for ray casting')
parser.add_argument('--q', type=float, default=0.5, help='percentile over cameras (0.5 = median)')
parser.add_argument('--min_cams', type=int, default=3)
parser.add_argument('--behind_w', type=float, default=0.3, help='weight of votes behind the rendered surface')
parser.add_argument('--depth_tol', type=float, default=0.1, help='relative depth margin counted as "at the surface"')
parser.add_argument('--alpha_edge', type=float, default=0.5, help='edge prior strength (0 = off)')
parser.add_argument('--median_sub', action='store_true', help='subtract each camera\'s median loss')
parser.add_argument('--floor', type=float, default=0.1, help='--method motion: share of new anchors drawn uniformly from the seen voxels')
parser.add_argument('--track_times', type=int, default=5, help='--method track: time samples over clip k-1')
parser.add_argument('--track_sigma', type=float, default=2.0, help='--method track: position noise, in voxels of the grid')
parser.add_argument('--out_ply', required=True)
parser.add_argument('--log_dir', required=True)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--workers', type=int, default=16)
parser.add_argument('--slow', action='store_true', help='render every training view even when the result is not needed '
                    '(the default skips pass 1 when every previous residual is carried, and pass 2 for --method random)')
args = parser.parse_args()
if args.configs:
    import mmcv
    from utils.general_utils import merge_hparams
    args = merge_hparams(args, mmcv.Config.fromfile(args.configs))
dataset, opt, pipe, hyper = lp.extract(args), op.extract(args), pp.extract(args), hp.extract(args)
torch.manual_seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.log_dir, exist_ok=True)
CS = int(opt.clip_size)
k = args.clip
assert k >= 1
n_new_target = int(round(args.r * args.N)) if k > 1 else args.N
n_carry_target = args.N - n_new_target if k > 1 else 0
log = dict(clip=k, method=args.method, N=args.N, r=args.r, grid=args.grid, map_scale=args.map_scale, q=args.q,
           min_cams=args.min_cams, behind_w=args.behind_w, depth_tol=args.depth_tol, alpha_edge=args.alpha_edge,
           median_sub=args.median_sub)


def write_ply(path, xyz):
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    el = np.zeros(len(xyz), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    el['x'], el['y'], el['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    el['red'] = el['green'] = el['blue'] = 128
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PlyData([PlyElement.describe(el, 'vertex')]).write(path)


if args.method == 'none':
    # ClipGStream's ply loader cannot read an empty residual set (numpy reshape of 0 points fails),
    # so 'none' writes one placeholder anchor on top of an existing reference anchor.
    v = PlyData.read(os.path.join(args.model_path, 'history', 'point', '0.ply'))['vertex']
    write_ply(args.out_ply, np.array([[v['x'][0], v['y'][0], v['z'][0]]]))
    log.update(n_carried=0, n_new=0, n_written=1, timings=dict(total=round(time.perf_counter() - T0, 3)))
    json.dump(log, open(os.path.join(args.log_dir, f'spawn_clip{k:02d}.json'), 'w'), indent=1)
    sys.exit(0)

# ----------------------------------------------------------------------------------- load clip k-1 model
t = time.perf_counter()
torch.set_grad_enabled(False)
prev = k - 1
it = int(opt.iterations)
if prev == 0:
    pc = ReferenceClipGaussianModel(hyper, opt, dataset.feat_dim, 10, dataset.voxel_size, dataset.update_depth,
                                    dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank,
                                    dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist,
                                    dataset.add_color_dist, frames_start_end=[0, CS], iteration=it, model_path=dataset.model_path)
    ReferenceClipScene(dataset, pc, frames_start_end=[0, CS], load_iteration=it, shuffle=False)
    n_ref = pc.get_anchor.shape[0]
    ref_anchor = pc.get_anchor
elif stream_cache.get_model(prev, dataset.model_path) is not None:
    # CLIPGS_KEEP_MODEL (stream_loop): clip k-1 as trained, still in GPU memory; the same model the branch below
    # reads back from its saved files
    pc = stream_cache.get_model(prev, dataset.model_path)
    ref = pc.referenceClipGaussianModel
    n_ref = ref.get_anchor.shape[0]
    ref_anchor = ref.get_anchor
    log['model_source'] = 'kept in memory'
else:
    ref = ReferenceClipGaussianModel(hyper, opt, dataset.feat_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth,
                                     dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank,
                                     dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist,
                                     dataset.add_color_dist, loaded_for_source=True, model_path=dataset.model_path)
    pc = SourceClipGaussianModel(ref, hyper, opt, dataset.feat_dim, 10, dataset.voxel_size, dataset.update_depth,
                                 dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank,
                                 dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist,
                                 dataset.add_color_dist, frames_start_end=[prev * CS, k * CS], clip_id=prev,
                                 model_path=dataset.model_path)
    SourceClipScene(dataset, pc, [prev * CS, k * CS], load_iteration=it, clip_id=prev)
    n_ref = ref.get_anchor.shape[0]
    ref_anchor = ref.get_anchor
for m in (pc.get_opacity_mlp, pc.get_color_mlp, pc.get_cov_mlp, pc.get_offset_mlp):
    m.eval()
anchors_all = pc.get_anchor
n_prev_res = anchors_all.shape[0] - n_ref
log.update(n_ref=n_ref, n_prev_residual=n_prev_res)

# cameras of clip k: training cameras only (held-out test cameras are never used)
cam_dir = os.path.join(args.log_dir, '_camply')        # readColmapSceneInfo insists on reading a ply; give it the reference cloud
os.makedirs(cam_dir, exist_ok=True)
link = os.path.join(cam_dir, f'{(k * CS) // 10}.ply')
if not os.path.exists(link):
    os.symlink(os.path.join(dataset.model_path if os.path.isabs(dataset.model_path) else os.path.join(REPO, dataset.model_path),
                            'history', 'point', '0.ply'), link)
_read_cams = lambda: sceneLoadTypeCallbacks['Colmap'](dataset.source_path, dataset.images, dataset.eval, dataset.lod, [k * CS, (k + 1) * CS],
                                                    downsample=dataset.downsample, llffhold=dataset.llffhold, ply_path=os.path.abspath(cam_dir))
if args.method == 'track' and stream_cache.enabled():
    # track spawning uses only camera poses and intrinsics (static cameras: the same for every clip), read once
    info = stream_cache.cameras((os.path.abspath(dataset.source_path), dataset.downsample, dataset.llffhold, CS), _read_cams)
else:
    info = _read_cams()
cams = FourDGSdataset(info.train_cameras, dataset, 'colmap')
# reseed: the model above was built (random init, then loaded) or taken from memory; the draws below must not
# depend on which
torch.manual_seed(args.seed); np.random.seed(args.seed)
n_views = len(cams) // CS
t = tick('load_models_and_cameras', t)

bg = torch.zeros(3, device='cuda')
frozen_time = (CS - 1) / CS                             # last frame of clip k-1, in its clip-relative time


def rasterize(cam, xyz, colors, opacity, scaling, rot, bgc):
    rs = GaussianRasterizationSettings(image_height=int(cam.image_height), image_width=int(cam.image_width),
                                       tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5), bg=bgc,
                                       scale_modifier=1.0, viewmatrix=cam.world_view_transform.cuda(),
                                       projmatrix=cam.full_proj_transform.cuda(), sh_degree=1,
                                       campos=cam.camera_center.cuda(), prefiltered=False, debug=pipe.debug)
    img, _ = GaussianRasterizer(raster_settings=rs)(means3D=xyz, means2D=torch.zeros_like(xyz), shs=None,
                                                    colors_precomp=colors, opacities=opacity, scales=scaling,
                                                    rotations=rot, cov3D_precomp=None)
    return img


def render_rgbd(cam, keep=None, want_depth=True, importance=None):
    cam = copy.copy(cam); cam.time = frozen_time
    vis = prefilter_voxel(cam, pc, pipe, bg, clip_id=prev)
    if keep is not None:
        vis = vis & keep
    xyz, color, opacity, scaling, rot, nop, _ = generate_full_neural_gaussians(cam, pc, visible_mask=vis, is_training=True,
                                                                              clip_id=prev, render_mode=False)
    if importance is not None:
        importance[vis] += nop.view(-1, pc.n_offsets).clamp(min=0).sum(1)
    rgb = rasterize(cam, xyz, color, opacity, scaling, rot, bg)
    if not want_depth:
        return rgb, None
    wv = cam.world_view_transform.cuda()
    z = (xyz @ wv[:3, :3] + wv[3, :3])[:, 2:3]
    acc = rasterize(cam, xyz, torch.cat([z, torch.ones_like(z), torch.zeros_like(z)], 1), opacity, scaling, rot, bg)
    depth = torch.where(acc[1] > 0.5, acc[0] / acc[1].clamp(min=1e-6), torch.full_like(acc[0], 1e10))
    return rgb, depth


loader = lambda: torch.utils.data.DataLoader(cams, batch_size=None, shuffle=False, num_workers=args.workers)


def skip_loader():
    """Take the random number a loader() pass draws when its iterator is created (DataLoader seed), without loading
    anything, so the random stream continues as in a run that rendered the pass. (Spawn is not bit-reproducible
    anyway: float atomics in the back-projection vary run to run; the seen-voxel set, which random samples from,
    is identical with and without the rendering pass.)"""
    iter(torch.utils.data.DataLoader(cams, batch_size=None, shuffle=False, num_workers=0))

# ----------------------------------------------------------------- pass 1: which residuals to carry over
keep = None
_cs_file = os.path.join(args.model_path, 'history', 'point', f'{prev}.carry_score.npy')
_carry_score = None
if n_carry_target > 0 and n_prev_res > n_carry_target and os.path.exists(_cs_file) and not args.slow:
    _carry_score = torch.from_numpy(np.load(_cs_file)).cuda()
    if _carry_score.shape[0] != n_prev_res:
        log['carry_score_ignored'] = f'{_carry_score.shape[0]} scores for {n_prev_res} residuals'
        _carry_score = None
if _carry_score is not None:
    # training-time carry score: the top residuals by summed child opacity over clip k-1's training renders
    order = torch.argsort(_carry_score, descending=True, stable=True)
    carry_idx = order[:n_carry_target]
    carried = anchors_all[n_ref:][carry_idx]
    keep = torch.zeros(anchors_all.shape[0], dtype=torch.bool, device='cuda')
    keep[:n_ref] = True
    keep[n_ref + carry_idx] = True
    log['carry_importance_kept_share'] = float(_carry_score[carry_idx].sum() / _carry_score.sum().clamp(min=1e-9))
    log['pass1_skipped'] = 'training-time carry score'
    t = tick('pass1_carry_selection', t)
elif n_carry_target > 0 and n_prev_res > 0 and n_prev_res <= n_carry_target and not args.slow:
    # every previous residual is carried (e.g. after pruning): no ranking needed, keep them in file order
    skip_loader()
    carry_idx = torch.arange(n_prev_res, device='cuda')
    carried = anchors_all[n_ref:][carry_idx]
    keep = torch.zeros(anchors_all.shape[0], dtype=torch.bool, device='cuda')
    keep[:n_ref] = True
    keep[n_ref + carry_idx] = True
    log['carry_importance_kept_share'] = 1.0
    log['pass1_skipped'] = 'all previous residuals carried'
    t = tick('pass1_carry_selection', t)
elif n_carry_target > 0 and n_prev_res > 0:
    imp = torch.zeros(anchors_all.shape[0], device='cuda')
    for cam in loader():
        render_rgbd(cam, want_depth=False, importance=imp)
    order = torch.argsort(imp[n_ref:], descending=True)
    carry_idx = order[:min(n_carry_target, n_prev_res)]
    carried = anchors_all[n_ref:][carry_idx]
    keep = torch.zeros(anchors_all.shape[0], dtype=torch.bool, device='cuda')
    keep[:n_ref] = True
    keep[n_ref + carry_idx] = True
    log['carry_importance_kept_share'] = float(imp[n_ref:][carry_idx].sum() / imp[n_ref:].sum().clamp(min=1e-9))
    t = tick('pass1_carry_selection', t)
else:
    carried = anchors_all[:0]
    keep = torch.zeros(anchors_all.shape[0], dtype=torch.bool, device='cuda'); keep[:n_ref] = True
n_new = args.N - carried.shape[0]
log.update(n_carried=int(carried.shape[0]), n_new=int(n_new))

# ------------------------------------------------------------------- --method track (no images, no rendering)
if args.method == 'track':
    from utils.fast_ngs import hash_field_nosync
    from utils.graphics_utils import getWorld2View2
    A = anchors_all; K = pc.n_offsets
    sta = pc.get_anchor_feat; gscale = pc.get_scaling
    TT = args.track_times
    times = [i / (TT - 1) * (CS - 1) / CS for i in range(TT)]     # clip k-1's first .. last frame
    X, O, Cc = [], [], []
    for tt in times:
        dyn, _ = hash_field_nosync(pc.dynamic_module, A, tt)
        feat = torch.cat([sta, dyn], -1) if pc.opt.open_feat_cat else sta + dyn
        O.append(torch.relu(pc.get_opacity_mlp(feat).view(-1, K)))
        Cc.append(pc.get_color_mlp(feat).view(-1, K, 3))
        X.append(A[:, None, :] + pc.get_offset_mlp(feat).view(-1, K, 3) * gscale[:, None, :3])
    X, O, Cc = torch.stack(X), torch.stack(O), torch.stack(Cc)            # [T,N,K,3], [T,N,K], [T,N,K,3]
    size = gscale[:, 3:].norm(dim=1)                                      # anchor scale, a length
    disp = (O * (X - X.mean(0, keepdim=True)).norm(dim=-1)).mean(0).sum(1)
    dop = O.std(0).sum(1) * size
    dcol = (O * (Cc - Cc.mean(0, keepdim=True)).norm(dim=-1)).mean(0).sum(1) * size
    mscore = disp + dop + dcol
    log['track'] = dict(times=TT, score_disp=float(disp.sum()), score_opacity=float(dop.sum()), score_color=float(dcol.sum()))
    t = tick('track_scores', t)
    # sampling domain of the floor: voxels inside >= min_cams training-camera frusta (centres projected)
    bmin, bmax = ref_anchor.min(0).values, ref_anchor.max(0).values
    ext = bmax - bmin; vs = float(ext.max()) / args.grid
    dims = torch.clamp(torch.ceil(ext / vs).long(), min=1)
    V = int(dims.prod())
    iz = torch.arange(V, device='cuda')
    stride = torch.tensor([int(dims[1]) * int(dims[2]), int(dims[2]), 1], device='cuda')
    ijk = torch.stack([iz // stride[0], (iz // stride[1]) % dims[1], iz % dims[2]], 1)
    ctr = bmin + (ijk.float() + 0.5) * vs
    nseen = torch.zeros(V, device='cuda', dtype=torch.int32)
    ds = info.train_cameras                                                # poses / intrinsics only, no image decoding
    for i0 in range(0, len(ds), CS):                                       # one camera per view (static cameras)
        R, T = ds.image_poses[i0]
        (wpx, hpx), (fx, fy) = ds.img_whs_cps[i0], ds.focal_cps[i0]
        w2v = torch.tensor(getWorld2View2(R, T), device='cuda', dtype=torch.float32)
        pcam = ctr @ w2v[:3, :3].T + w2v[:3, 3]
        z = pcam[:, 2]
        nseen += ((z > 0.01) & ((pcam[:, 0] / z).abs() <= wpx / (2 * fx)) & ((pcam[:, 1] / z).abs() <= hpx / (2 * fy))).int()
    seen_region = nseen >= args.min_cams
    log.update(grid_min=bmin.tolist(), grid_dims=dims.tolist(), voxel_size=vs, voxels=V, voxels_seen=int(seen_region.sum()))
    n_floor = int(round(args.floor * n_new)); n_mot = n_new - n_floor
    pick = torch.multinomial(seen_region.float(), n_floor, replacement=True) if n_floor > 0 else iz[:0]
    pijk = torch.stack([pick // stride[0], (pick // stride[1]) % dims[1], pick % dims[2]], 1).float()
    floor_xyz = bmin + (pijk + torch.rand_like(pijk)) * vs
    if n_mot > 0 and mscore.sum() > 0:
        a = torch.multinomial(mscore / mscore.sum(), n_mot, replacement=True)
        ti = torch.randint(0, TT, (n_mot,), device='cuda')
        w = O[ti, a] + 1e-6                                                 # children of that anchor at that time
        kk = torch.multinomial(w, 1).squeeze(1)
        mot_xyz = X[ti, a, kk] + torch.randn(n_mot, 3, device='cuda') * (args.track_sigma * vs)
        mot_xyz = torch.maximum(torch.minimum(mot_xyz, bmax), bmin)
    else:
        mot_xyz = A[:0]
    _ms = mscore.sort(descending=True).values.cumsum(0) / mscore.sum().clamp(min=1e-12)
    log['track_half_of_score_in_top_pct_anchors'] = round(100 * (int((_ms < 0.5).sum()) + 1) / mscore.numel(), 3)
    log['track_score_ref_share'] = float(mscore[:n_ref].sum() / mscore.sum().clamp(min=1e-12))
    xyz = torch.cat([carried, mot_xyz, floor_xyz], 0)
    write_ply(args.out_ply, xyz.cpu().numpy())
    np.save(args.out_ply + '.carried_idx.npy', (carry_idx if carried.shape[0] else torch.zeros(0, dtype=torch.long)).cpu().numpy())
    log.update(n_written=int(xyz.shape[0]), n_new_motion=int(mot_xyz.shape[0]), n_new_floor=int(floor_xyz.shape[0]), floor=args.floor)
    t = tick('sampling_and_write', t)
    timings['total'] = round(time.perf_counter() - T0, 3)
    log['timings'] = timings
    json.dump(log, open(os.path.join(args.log_dir, f'spawn_clip{k:02d}.json'), 'w'), indent=1)
    print(json.dumps(log))
    sys.exit(0)

# ------------------------------------------------- pass 2: initial-loss-maps and depth of the initial scene
lam = opt.lambda_dssim
loss_maps, depth_maps, cam_list = [], [], []
cur, acc_l, acc_d = -1, None, []
if args.method == 'random' and not args.slow:
    # random draws from the voxels that >= min_cams cameras' rays traverse: that needs only each view's camera
    # (its first frame, as below), not the rendered loss and depth maps (they only weight the loss score)
    skip_loader()
    rng = torch.get_rng_state()             # loading a camera here must not touch the sampling RNG stream (the
    for v in range(n_views):                # rendering pass loads them in DataLoader worker processes)
        cam = cams[v * CS]
        cam_list.append(cam)
        loss_maps.append(torch.zeros(int(cam.image_height), int(cam.image_width), device='cuda'))
        depth_maps.append(torch.full((int(cam.image_height), int(cam.image_width)), 1e10, device='cuda'))
    torch.set_rng_state(rng)
    log['pass2_skipped'] = 'method random: seen voxels need camera rays only'
if args.method == 'motion':
    # clip motion maps from the ground truth only (utils/motion_map.py); no rendering, so no depth guide
    from utils.motion_map import motion_magnitude
    cur, frames = -1, []
    def _flush():
        m = motion_magnitude(torch.stack(frames).float().div_(255))[:, 0].mean(0)
        loss_maps.append((m - m.median()).clamp(min=0))
        depth_maps.append(torch.full_like(m, 1e10))
    for i, cam in enumerate(loader()):
        v = i // CS
        if v != cur:
            if frames:
                _flush()
            cur, frames = v, []
            cam_list.append(cam)
        frames.append(cam.original_image.cuda().mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8))
    _flush(); del frames
    log['pass2_skipped'] = 'method motion: GT motion maps, no rendering'
for i, cam in enumerate(loader() if not cam_list else []):
    v = i // CS
    rgb, depth = render_rgbd(cam, keep=keep)
    gt = cam.original_image.cuda()
    rgb = rgb.clamp(0, 1)
    pix = (1 - lam) * (rgb - gt).abs().mean(0) + lam * (1 - ssim(rgb, gt)[1].mean(0))
    if v != cur:
        if cur >= 0:
            loss_maps.append(acc_l / CS); depth_maps.append(torch.stack(acc_d).median(0).values)
        cur, acc_l, acc_d = v, torch.zeros_like(pix), []
        cam_list.append(cam)
    acc_l += pix; acc_d.append(depth)
if acc_l is not None:
    loss_maps.append(acc_l / CS); depth_maps.append(torch.stack(acc_d).median(0).values)
if args.median_sub:
    loss_maps = [(m - m.median()).clamp(min=0) for m in loss_maps]
log['mean_loss_per_camera'] = [round(float(m.mean()), 5) for m in loss_maps]
t = tick('pass2_loss_maps', t)

# ------------------------------------------------------------------------------- voxel backprojection
bmin, bmax = ref_anchor.min(0).values, ref_anchor.max(0).values     # same region as the motion field's bound
ext = bmax - bmin
vs = float(ext.max()) / args.grid
dims = torch.clamp(torch.ceil(ext / vs).long(), min=1)
bmax = bmin + dims.float() * vs
V = int(dims.prod())
log.update(grid_min=bmin.tolist(), grid_dims=dims.tolist(), voxel_size=vs)
C = len(cam_list)
score_c = torch.full((C, V), float('nan'), device='cuda')            # s_c(v) * W_c(v); NaN = not seen
planes = [bmin[a] + torch.arange(int(dims[a]) + 1, device='cuda').float() * vs for a in range(3)]
stride = torch.tensor([int(dims[1]) * int(dims[2]), int(dims[2]), 1], device='cuda')

for c, (cam, lmap, dmap) in enumerate(zip(cam_list, loss_maps, depth_maps)):
    H, W = lmap.shape
    s = args.map_scale
    lsm = F.avg_pool2d(lmap[None, None], s, ceil_mode=True)[0, 0]
    h, w = lsm.shape
    ys, xs = torch.meshgrid(torch.arange(h, device='cuda'), torch.arange(w, device='cuda'), indexing='ij')
    u = ((xs.float() + 0.5) * s).clamp(max=W - 1); vv = ((ys.float() + 0.5) * s).clamp(max=H - 1)
    dpix = dmap[vv.long(), u.long()].reshape(-1)
    fx = W / (2 * math.tan(cam.FoVx / 2)); fy = H / (2 * math.tan(cam.FoVy / 2))
    dcam = torch.stack([(u - W / 2) / fx, (vv - H / 2) / fy, torch.ones_like(u)], -1).reshape(-1, 3)
    wv = cam.world_view_transform.cuda()
    d = dcam @ wv[:3, :3].T                                          # world direction; ray param t == camera z
    o = cam.camera_center.cuda().float()
    lvals = lsm.reshape(-1)
    dn = d.norm(dim=1)
    num = torch.zeros(V, device='cuda'); den = torch.zeros(V, device='cuda'); wden = torch.zeros(V, device='cuda')
    for r0 in range(0, d.shape[0], 8192):
        dd = d[r0:r0 + 8192]
        inv = 1.0 / torch.where(dd.abs() < 1e-12, torch.full_like(dd, 1e-12), dd)
        t1 = (bmin - o) * inv; t2 = (bmax - o) * inv
        tn = torch.minimum(t1, t2).amax(1).clamp(min=1e-6); tf = torch.maximum(t1, t2).amin(1)
        hit = tf > tn
        if not hit.any():
            continue
        dd, inv, tn, tf = dd[hit], inv[hit], tn[hit], tf[hit]
        ridx = torch.nonzero(hit).squeeze(1) + r0
        ts = [((planes[a][None, :] - o[a]) * inv[:, a:a + 1]) for a in range(3)]
        T = torch.cat(ts + [tn[:, None], tf[:, None]], 1)
        T = torch.minimum(torch.maximum(T, tn[:, None]), tf[:, None]).sort(1).values
        dt = T[:, 1:] - T[:, :-1]
        tm = 0.5 * (T[:, 1:] + T[:, :-1])
        valid = dt > 1e-9
        p = o + tm[..., None] * dd[:, None, :]
        vox = ((p - bmin) / vs).floor().long()
        vox = torch.minimum(torch.maximum(vox, torch.zeros_like(vox)), (dims - 1)[None, None, :])
        lin = (vox * stride).sum(-1)
        seg = dt * dn[ridx][:, None]
        surf = dpix[ridx][:, None]
        wgt = torch.where(tm <= surf * (1 + args.depth_tol), torch.ones_like(tm), torch.full_like(tm, args.behind_w))
        lin, seg, wgt = lin[valid], seg[valid], wgt[valid]
        lv = lvals[ridx][:, None].expand_as(dt)[valid]
        num.index_add_(0, lin, lv * seg); den.index_add_(0, lin, seg); wden.index_add_(0, lin, wgt * seg)
    seen = den > 1e-9
    score_c[c, seen] = (num[seen] / den[seen]) * (wden[seen] / den[seen])
t = tick('backprojection', t)

# --------------------------------------------------------------------- agreement across cameras
n_seen = (~torch.isnan(score_c)).sum(0)
score = torch.zeros(V, device='cuda')
for v0 in range(0, V, 1 << 20):
    sc = score_c[:, v0:v0 + (1 << 20)]
    srt = torch.where(torch.isnan(sc), torch.full_like(sc, float('inf')), sc).sort(0).values
    n = n_seen[v0:v0 + (1 << 20)]
    idx = (args.q * (n - 1).clamp(min=0).float()).floor().long()
    val = srt.gather(0, idx[None]).squeeze(0)
    score[v0:v0 + (1 << 20)] = torch.where(n >= args.min_cams, val, torch.zeros_like(val))
del score_c
seen_region = n_seen >= args.min_cams
# edge prior: closeness to the grid boundary, 0 at the centre, 1 on a face
iz = torch.arange(V, device='cuda')
ijk = torch.stack([iz // stride[0], (iz // stride[1]) % dims[1], iz % dims[2]], 1).float() + 0.5
rel = (ijk / dims[None].float())                                   # 0..1 per axis
closeness = 1 - (torch.minimum(rel, 1 - rel) * 2).amin(1)
prob = score * (1 + args.alpha_edge * closeness) if args.method != 'motion' else score
log.update(voxels=V, voxels_seen=int(seen_region.sum()), voxels_scored=int((score > 0).sum()))
_ps = (prob / prob.sum()).sort(descending=True).values
log['prob_mass_top_1pct_seen'] = float(_ps[:max(1, int(0.01 * int(seen_region.sum())))].sum())
log['prob_mass_top_10pct_seen'] = float(_ps[:max(1, int(0.10 * int(seen_region.sum())))].sum())
del _ps

# ------------------------------------------------------------------------------------ sample anchors
if args.method == 'loss':
    pv = prob / prob.sum()
elif args.method == 'motion':
    uni = seen_region.float() / seen_region.sum()
    pv = args.floor * uni + (1 - args.floor) * (prob / prob.sum().clamp(min=1e-12) if prob.sum() > 0 else uni)
    _pm = pv.sort(descending=True).values.cumsum(0)
    log['motion_half_of_new_in_top_pct_seen'] = round(100 * (int((_pm < 0.5).sum()) + 1) / int(seen_region.sum()), 3)
    log['floor'] = args.floor
else:
    pv = seen_region.float() / seen_region.sum()
pick = torch.multinomial(pv, n_new, replacement=True) if n_new > 0 else torch.zeros(0, dtype=torch.long, device='cuda')
pijk = torch.stack([pick // stride[0], (pick // stride[1]) % dims[1], pick % dims[2]], 1).float()
new_xyz = bmin + (pijk + torch.rand_like(pijk)) * vs
log['distinct_voxels_picked'] = int(torch.unique(pick).numel())
xyz = torch.cat([carried, new_xyz], 0)
write_ply(args.out_ply, xyz.cpu().numpy())
# which rows of clip k-1's residual file (history/point/{k-1}.ply) the carried anchors are; they are the
# first n_carried rows of out_ply. Used by train_carry.py to carry their trained parameters.
np.save(args.out_ply + '.carried_idx.npy', (carry_idx if carried.shape[0] else torch.zeros(0, dtype=torch.long)).cpu().numpy())
log['n_written'] = int(xyz.shape[0])
t = tick('sampling_and_write', t)
timings['total'] = round(time.perf_counter() - T0, 3)
log['timings'] = timings

# ------------------------------------------------------------------------------------- diagnostics
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True)
    for j, c in enumerate([0, C // 2, C - 1]):
        im = ax[0, j].imshow(loss_maps[c].cpu().numpy(), cmap='magma', vmin=0, vmax=float(torch.quantile(loss_maps[c].flatten()[::17], 0.995)))
        ax[0, j].set_title(f'initial-loss-map, training view {c}', loc='left'); ax[0, j].axis('off'); fig.colorbar(im, ax=ax[0, j], shrink=0.7)
    vol = prob.view(*dims.tolist())
    for j, (a, nm) in enumerate([(1, 'x-z (max over y)'), (2, 'x-y (max over z)'), (0, 'y-z (max over x)')]):
        im = ax[1, j].imshow(vol.amax(a).cpu().numpy().T, origin='lower', cmap='viridis')
        ax[1, j].set_title(f'voxel score, {nm}', loc='left'); fig.colorbar(im, ax=ax[1, j], shrink=0.7)
    fig.suptitle(f'clip {k}: {args.method}, N={args.N}, r={args.r}, carried {carried.shape[0]}, new {n_new}', x=0.01, ha='left')
    fig.savefig(os.path.join(args.log_dir, f'spawn_clip{k:02d}.png'), dpi=90)
except Exception as e:                                             # diagnostics must never break a run
    log['diagnostics_error'] = repr(e)
json.dump(log, open(os.path.join(args.log_dir, f'spawn_clip{k:02d}.json'), 'w'), indent=1)
print(json.dumps(log))
