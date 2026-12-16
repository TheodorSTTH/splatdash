#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '7'
import imageio
import numpy as np
import torch

import cv2
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args,OptimizationParams ,ModelHiddenParams
from scene import ReferenceClipScene, ReferenceClipGaussianModel, SourceClipScene, SourceClipGaussianModel
from gaussian_renderer import prefilter_voxel, render
from time import time
# import torch.multiprocessing as mp
import threading
import concurrent.futures
import csv
import queue
from torch.utils.data import DataLoader
from utils.image_utils import psnr
from utils.loss_utils import ssim, msssim
import lpipsPyTorch as lp
from PIL import Image

import sys

def multithread_write(image_list, path, render_view_id, global_start_frames):
    os.makedirs(os.path.join(path, str(render_view_id)), exist_ok=True)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=None)
    def write_image(image, count, path):
        try:
            torchvision.utils.save_image(image, os.path.join(path, str(render_view_id), '{0:05d}'.format(count) + ".png"))
            return count, True
        except:
            return count, False
        
    tasks = []
    
    for index, image in enumerate(image_list):
        tasks.append(executor.submit(write_image, image, global_start_frames + index, path))
    executor.shutdown()
    for index, status in enumerate(tasks):
        if status == False:
            write_image(image_list[index], index, path)
    
to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)
import matplotlib.pyplot as plt
import numpy as np

def draw_img(img, idx, title=""):
    # Flatten and convert tensor to numpy array
    ldr = img.detach().cpu().numpy().flatten()
    ldr = ldr[ldr>0.02]
    zero_array = np.zeros(140000)  # 创建一个包含 58000 个 0 的数组
    ldr = np.concatenate((ldr, zero_array))  # 连接原始数组和 0 值数组
    # Define bins for smaller and larger values
    bins = np.concatenate(([0, 1], np.linspace(1, ldr.max(), 49)))

    plt.figure(figsize=(10, 4))  # 保持宽度为 10，减小高度为 3

    # Plot the histogram for the entire range
    counts, bins, patches = plt.hist(ldr, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)

    # If the maximum count is very large, plot separately for small and large values
    if counts.max() > 1000:
        plt.figure(figsize=(10, 4))
        counts, bins, patches = plt.hist(ldr[ldr < 100], bins=50, color='skyblue', edgecolor='black', alpha=0.7)

    # Annotate counts
    i = 0
    for count, bin_edge in zip(counts, bins[:-1]):
        if i == 1 or i ==21 or i == 31:
            if count > 0:
                plt.text(bin_edge + (bins[1] - bins[0]) / 2, count, f'{int(count)}', 
                            ha='center', va='bottom', fontsize=10, color='black')
        i+=1

    # Set labels and title
    plt.title(title, fontsize=20)
    plt.xlabel('Dynamic Residual Feature Value', fontsize=16)
    plt.ylabel('Frequency', fontsize=16)
    
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Set custom y-axis ticks
    plt.yticks(range(0, 150001, 30000))

    # Use scientific notation for y-axis
    ax = plt.gca()
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax.yaxis.set_tick_params(pad=15)
    # Adjust layout and save figure
    plt.tight_layout()
    plt.savefig(f"distribution_{idx}.png", format='png')
    plt.savefig(f"distribution_{idx}.pdf", format='pdf')
    plt.close()

def show_image(image,name):
    show_image = Image.fromarray(np.transpose(np.array(image.detach().clamp(0,1).cpu() * 255 ).astype(np.uint8), (1, 2, 0)))
    show_image.save(f'test_images/rgb_{name}.jpg')

def render_set_virtual(opt,model_path, name, iteration, views, gaussians, pipeline, background, cam_type, frames_start_end):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    
    render_view_ids = [0]

    global_start_frames = frames_start_end[0]
    global_end_frames = frames_start_end[1]
    for render_view_id in render_view_ids:
        render_images = []
        gt_list = []
        render_list = []
        # breakpoint()
        print("point nums:",gaussians._anchor.shape[0])
        all_time = 0
        per_view_frames = len(views)
        
        start_frame = render_view_id * per_view_frames

        # end_frame = start_frame + min(per_view_frames, clip_size * (iteration // per_clip_iter))
        end_frame = (render_view_id + 1) * per_view_frames

        # 这里的start_frame end_frame是在当前加载好数据里的索引 也就是一个局部相对索引
        for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
            # TODO：这里的clip_id就是根据idx做的 那就是不支持不从0开始渲染的
            clip_id = idx // clip_size

            print('clip_id', clip_id)

            time1 = time()

            voxel_visible_mask = prefilter_voxel(view, gaussians, pipeline, background, clip_id=0)  # 判断是否可见 
            retain_grad = (iteration < opt.update_until and iteration >= 0)
            # rendering = render(view, gaussians, pipeline, background, stage="fine", render_anchor="all", visible_mask=voxel_visible_mask, retain_grad=retain_grad)["render"]
            rendering = render(view, gaussians, pipeline, background, stage="fine", visible_mask = voxel_visible_mask, retain_grad=retain_grad, clip_id=0)["render"]

           
            time2 = time()
            
            all_time += (time2-time1)

            render_images.append(to8b(rendering).transpose(1,2,0))

            render_list.append(rendering)
            if name in ["train", "test"]:
                if cam_type != "PanopticSports":
                    gt = view.original_image[0:3, :, :]
                else:
                    gt  = view['image'].cuda()
                gt_list.append(gt)

        # TODO：这里的输出路径也需要根据视点的不同去保存一下吧
        time2=time()
        print("FPS:",(end_frame - start_frame)/all_time)

        print("writing training images.") 
        multithread_write(gt_list, gts_path, render_view_id, global_start_frames) 
        print("writing rendering images.") 
        multithread_write(render_list, render_path, render_view_id, global_start_frames)   # TODO： 这里保存图片的时候也要注意图片名称的问题，（视角/时间）
                                                      # 这里的start_frame end_frame 不要这么写 因为这不是时序上的名称 正确的是 视角号 + start_frame

        os.makedirs(os.path.join(model_path, name, "ours_{}".format(iteration), 'videos', os.environ.get('virtual_frame_interval', '10'), os.environ.get('render_kind', '3d'), str(render_view_id)), exist_ok=True) 
        imageio.mimwrite(os.path.join(model_path, name, "ours_{}".format(iteration), 'videos', os.environ.get('virtual_frame_interval', '10'), os.environ.get('render_kind', '3d'), str(render_view_id), f'{global_start_frames}_{global_end_frames}.mp4'), render_images,fps=25)


class AsyncVideoWriter:
    """Feeds uint8 HxWx3 frames to an imageio/ffmpeg writer from a background thread, so x264 encoding
    overlaps with rendering. Same writer settings as images2video.py (imageio.mimwrite(path, frames, fps=25):
    libx264, quality 5, frames scaled up to a multiple of 16), so the MP4 matches the old PNG -> video path."""
    def __init__(self, path, fps=25):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.error = path, None
        self.writer = imageio.get_writer(path, fps=fps)
        self.q = queue.Queue(maxsize=16)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            frame = self.q.get()
            if frame is None:
                break
            if self.error is None:
                try:
                    self.writer.append_data(frame)
                except Exception as e:  # keep draining the queue; re-raised in close()
                    self.error = e
        self.writer.close()

    def append(self, frame):
        if self.error is not None:
            raise self.error
        self.q.put(frame)

    def close(self):
        self.q.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error


# State shared by all clips of one render.py run (render_sets is called once per clip):
#   VIDEO_RANGE   (start, end) frame range of the whole run; names the MP4s {start}_{end}.mp4
#   VIDEO_WRITERS {(name, iteration, view): AsyncVideoWriter}, one MP4 per view spanning all clips
#   METRIC_ROWS   {(name, iteration, view): [[psnr, dssim1, dssim2, lpips], ...]} when --metrics
RUN = dict(save_png=False, metrics=False, lpips=None)
RENDER_WORKERS = int(os.environ.get('RENDER_WORKERS', 8))


def _first(batch):
    return batch[0]

VIDEO_RANGE = None
VIDEO_WRITERS = {}
METRIC_ROWS = {}
MOTION_ROWS = {}   # {(name, iteration, view): [[frame, motion_frac, psnr_motion, psnr_static], ...]} with --metrics


def motion_rows(r8s, g8s, first_frame):
    """utils/motion_map.py: PSNR inside / outside the GT motion mask (d > MOTION_TAU) of one camera's clip."""
    from utils.motion_map import motion_magnitude, MOTION_TAU
    g = torch.stack(g8s).float().div_(255)
    r = torch.stack(r8s).float().div_(255)
    m = (motion_magnitude(g) > MOTION_TAU).float()                     # [T,1,H,W]
    se = (r - g).pow(2).mean(dim=1, keepdim=True)
    n_m = m.sum(dim=(1, 2, 3)); n_s = (1 - m).sum(dim=(1, 2, 3))
    mse_m = (se * m).sum(dim=(1, 2, 3)) / n_m.clamp(min=1)
    mse_s = (se * (1 - m)).sum(dim=(1, 2, 3)) / n_s.clamp(min=1)
    frac = n_m / m[0].numel()
    p_m = torch.where(n_m > 0, 10 * torch.log10(1 / mse_m.clamp(min=1e-10)), torch.full_like(mse_m, float('nan')))
    p_s = 10 * torch.log10(1 / mse_s.clamp(min=1e-10))
    return [[first_frame + t, frac[t].item(), p_m[t].item(), p_s[t].item()] for t in range(len(g8s))]


def quantize8(img):
    """[3,H,W] float image -> uint8 exactly as torchvision.utils.save_image does (x*255 + 0.5, clamp, floor),
    i.e. the values the old PNGs held."""
    return img[0:3].mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)


def frame_metrics(render_u8, gt_u8):
    """metrics.py on GPU: render and GT as the 8-bit images it read back from PNG."""
    r = render_u8.float().div_(255).unsqueeze(0)
    g = gt_u8.float().div_(255).unsqueeze(0)
    if RUN['lpips'] is None:
        RUN['lpips'] = lp.LPIPS('vgg', '0.1').cuda()
    return [psnr(r, g).item(), ((1 - ssim(r, g)[0]) / 2).item(), ((1 - msssim(r, g)) / 2).item(), RUN['lpips'](r, g).item()]


def write_metric_csvs():
    """Writes {view}.csv in the format of metrics.py (evaluate_memory_efficient_static): one row per frame
    [index, PSNR, D-SSIM, MS-DSSIM, LPIPS] and a final 'avg' row."""
    for (name, iteration, view), rows in sorted(METRIC_ROWS.items()):
        rows = rows[:330] + rows[360:]   # metrics.py skips files 330-359 of each view; kept for identical numbers
        out = os.path.join(args_model_path, name, f"ours_{iteration}", f"{view}.csv")
        with open(out, "w", newline='') as f:
            w = csv.writer(f)
            for i, r in enumerate(rows):
                w.writerow([i] + r)
            avg = np.mean(np.array(rows), axis=0).tolist() if rows else [0, 0, 0, 0]
            w.writerow(["avg"] + avg)
        print(f"[metrics] {name} view {view}: {len(rows)} frames  PSNR {avg[0]:.4f}  D-SSIM {avg[1]:.5f}  "
              f"MS-DSSIM {avg[2]:.5f}  LPIPS {avg[3]:.5f}  -> {out}")
    for (name, iteration, view), rows in sorted(MOTION_ROWS.items()):
        out = os.path.join(args_model_path, name, f"ours_{iteration}", f"{view}_motion.csv")
        a = np.array(rows, dtype=float)
        with open(out, "w", newline='') as f:
            w = csv.writer(f)
            w.writerow(["frame", "motion_frac", "psnr_motion", "psnr_static"])
            for r in rows:
                w.writerow(r)
            w.writerow(["avg", np.nanmean(a[:, 1]), np.nanmean(a[:, 2]), np.nanmean(a[:, 3])])
        print(f"[motion] {name} view {view}: moving {np.nanmean(a[:, 1]) * 100:.1f}% of pixels  "
              f"PSNR moving {np.nanmean(a[:, 2]):.3f}  static {np.nanmean(a[:, 3]):.3f}  -> {out}")


def render_set(opt,model_path, name, iteration, views, gaussians, pipeline, background, cam_type, frames_start_end):
    """Renders the 4 test views of one clip and streams them straight into one MP4 per view (no PNGs unless
    --save_png). With --metrics, PSNR / D-SSIM / MS-DSSIM / LPIPS are computed on the GPU per frame against
    the 8-bit GT, matching metrics.py."""
    base = os.path.join(model_path, name, "ours_{}".format(iteration))
    render_path = os.path.join(base, "renders")
    gts_path = os.path.join(base, "gt")
    if RUN['save_png']:
        makedirs(render_path, exist_ok=True)
        makedirs(gts_path, exist_ok=True)

    render_view_ids = [0, 1, 2, 3]
    global_start_frames = frames_start_end[0]
    vstart, vend = VIDEO_RANGE
    print("point nums:", gaussians._anchor.shape[0])
    for render_view_id in render_view_ids:
        key = (name, iteration, render_view_id)
        if key not in VIDEO_WRITERS:
            VIDEO_WRITERS[key] = AsyncVideoWriter(os.path.join(base, 'videos', str(render_view_id), f'{vstart}_{vend}.mp4'))
        video = VIDEO_WRITERS[key]
        gt_video = None   # with --metrics the GT is at hand: also stream it to videos/<view>/gt_<start>_<end>.mp4
        if RUN['metrics'] and os.environ.get('RENDER_GT_VIDEO', '1') == '1':
            gkey = key + ('gt',)
            if gkey not in VIDEO_WRITERS:
                VIDEO_WRITERS[gkey] = AsyncVideoWriter(os.path.join(base, 'videos', str(render_view_id), f'gt_{vstart}_{vend}.mp4'))
            gt_video = VIDEO_WRITERS[gkey]
        gt_list, render_list = [], []
        per_view_frames = frames_start_end[1] - frames_start_end[0]
        start_frame = render_view_id * per_view_frames
        end_frame = start_frame + min(per_view_frames, opt.project_total_frames)

        t0 = time()
        # Cameras decode + resize their image in __getitem__ (CPU, ~70 ms/frame at N3DV size). Load them in worker
        # processes, as training does, so that overlaps with rendering instead of serialising with it.
        loader = DataLoader(views[start_frame:end_frame], batch_size=1, shuffle=False, num_workers=RENDER_WORKERS,
                            collate_fn=_first, prefetch_factor=4 if RENDER_WORKERS else None)
        motion_buf = None
        for idx, view in enumerate(tqdm(loader, desc=f"Rendering view {render_view_id}")):
            clip_id = idx // clip_size
            voxel_visible_mask = prefilter_voxel(view, gaussians, pipeline, background, clip_id=clip_id)
            retain_grad = (iteration < opt.update_until and iteration >= 0)
            rendering = render(view, gaussians, pipeline, background, stage="fine", visible_mask = voxel_visible_mask, retain_grad=retain_grad, clip_id=clip_id, render_mode=True)["render"]
            r8 = quantize8(rendering)
            video.append(r8.permute(1, 2, 0).contiguous().cpu().numpy())
            if name in ["train", "test"] and (RUN['metrics'] or RUN['save_png']):
                if cam_type != "PanopticSports":
                    gt = view.original_image[0:3, :, :]
                else:
                    gt  = view['image']
                gt = gt.cuda()
                if RUN['metrics']:
                    g8 = quantize8(gt)
                    if gt_video is not None:
                        gt_video.append(g8.permute(1, 2, 0).contiguous().cpu().numpy())
                    METRIC_ROWS.setdefault(key, []).append(frame_metrics(r8, g8))
                    if motion_buf and motion_buf[0] != clip_id:
                        MOTION_ROWS.setdefault(key, []).extend(motion_rows(motion_buf[1], motion_buf[2], motion_buf[3]))
                        motion_buf = None
                    if not motion_buf:
                        motion_buf = (clip_id, [], [], global_start_frames + idx)
                    motion_buf[1].append(r8); motion_buf[2].append(g8)
                if RUN['save_png']:
                    gt_list.append(gt)
            if RUN['save_png']:
                render_list.append(rendering)
        if motion_buf:
            MOTION_ROWS.setdefault(key, []).extend(motion_rows(motion_buf[1], motion_buf[2], motion_buf[3]))
        print(f"view {render_view_id}: {end_frame - start_frame} frames in {time() - t0:.2f} s")

        if RUN['save_png']:
            multithread_write(gt_list, gts_path, render_view_id, global_start_frames)
            multithread_write(render_list, render_path, render_view_id, global_start_frames)


def render_sets( opt , hyper, dataset : ModelParams, frames_start_end, iteration : int, pipeline : PipelineParams,  skip_train : bool, skip_test : bool, skip_video: bool):
    with torch.no_grad():
        if frames_start_end[0] == 0:
            # reference clip
        
            gaussians = ReferenceClipGaussianModel(hyper, opt,dataset.feat_dim, 10, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                                dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist, frames_start_end=frames_start_end, iteration=iteration, model_path=dataset.model_path)
            # iteration = 7000
            scene = ReferenceClipScene(dataset, gaussians, frames_start_end = frames_start_end, load_iteration=iteration, shuffle=False)
        else:
            ref_gaussians = ReferenceClipGaussianModel(hyper, opt, dataset.feat_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                                    dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist, loaded_for_source=True, model_path=dataset.model_path)

            clip_id = frames_start_end[0] // opt.clip_size

            gaussians = SourceClipGaussianModel(ref_gaussians, hyper, opt, dataset.feat_dim, 10, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                                    dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist, frames_start_end=frames_start_end, clip_id=clip_id, model_path=dataset.model_path)
                        
            scene = SourceClipScene(dataset, gaussians, frames_start_end, load_iteration=iteration, clip_id=clip_id)

        cam_type=scene.dataset_type
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]

        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(opt,dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background,cam_type, frames_start_end=frames_start_end)
        if not skip_test:
            render_set(opt,dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background,cam_type, frames_start_end=frames_start_end)
        if not skip_video:
            render_set_virtual(opt,dataset.model_path,"video2",scene.loaded_iter,scene.getVideoCameras(),gaussians,pipeline,background,cam_type, frames_start_end=frames_start_end)
        
        if not os.environ.get('skip_blender', True):
            output_name = os.environ.get('blender_name', 'main')
            output_name = f'video_blender/{output_name}'

            render_set_virtual(opt,dataset.model_path,output_name,scene.loaded_iter,scene.getBlenderCameras(), gaussians,pipeline,background,cam_type, frames_start_end=frames_start_end)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    op = OptimizationParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int, nargs='+')
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--configs", type=str)
    parser.add_argument("--frames_start_end", type=int, nargs=2, default=[0, 300], help="Start and end frames")
    parser.add_argument("--save_png", action="store_true", help="also write renders/ and gt/ PNGs (old behaviour; slow)")
    parser.add_argument("--metrics", action="store_true", help="compute PSNR/D-SSIM/MS-DSSIM/LPIPS per frame on the GPU and write {view}.csv like metrics.py")

    args = get_combined_args(parser)
    print("Rendering " , args.model_path)
    if args.configs:
        import mmcv
        from utils.general_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    # enable logging
    # Initialize system state (RNG)
    safe_state(args.quiet)

    # total_frames = args.frames_start_end[1] - args.frames_start_end[0]

    start = args.frames_start_end[0]
    end = args.frames_start_end[1]
    clip_size = args.clip_size

    import math
    clip_nums = math.ceil((end - start) / clip_size)

    start_clip_id = start // clip_size
    RUN.update(save_png=args.save_png, metrics=args.metrics)
    VIDEO_RANGE = (start, end)
    args_model_path = args.model_path

    for clip_id in range(start_clip_id, start_clip_id + clip_nums):
        start_end = (clip_id * clip_size, (clip_id + 1) * clip_size)
        args.frames_start_end = start_end

        for i_iteration in args.iteration:
            render_sets(op.extract(args), hp.extract(args),   model.extract(args), start_end, i_iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.skip_video)

    for w in VIDEO_WRITERS.values():   # flush the encoders (one MP4 per view)
        w.close()
        print('wrote', w.path)
    if args.metrics:
        write_metric_csvs()
        