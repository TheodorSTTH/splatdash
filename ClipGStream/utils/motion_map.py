"""Motion maps from the ground truth of one static camera over one clip.

d_t = blur( mean_rgb | I_t - median_{t'} I_t' | )

The per-pixel temporal median of the clip's frames is the static background, so d lights up the whole moving
object at its current position (not only its edges, and no ghost where it was in the previous frame), also for
the clip's first frame. The box blur (radius ~ width/150) suppresses sensor noise and JPEG artefacts.

Training (CLIPGS_MOTION_ALPHA=a, needs CLIPGS_GPU_IMAGES=1): the L1 term is weighted per pixel by
w = (1 + a d) / mean(1 + a d), i.e. normalised to mean 1 per image, so moving regions gain weight at the static
regions' expense and the loss keeps its scale (the tuned learning rates stay valid). a = 0 is the plain L1.

Evaluation (render.py --metrics): mask = d > MOTION_TAU gives PSNR inside / outside the moving region.
"""
import torch
import torch.nn.functional as F

MOTION_TAU = 0.05


def blur_radius(width):
    return max(1, round(width / 150))


def motion_d(img, med):
    """img, med [...,3,H,W] in [0,1] -> d [...,1,H,W] (blurred mean-RGB distance to the clip median)."""
    d = (img - med).abs().mean(dim=-3, keepdim=True)
    r = blur_radius(img.shape[-1])
    return F.avg_pool2d(d, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def box_blur_separable(d, r):
    """The same box average as motion_d's avg_pool2d (count_include_pad=False: the window is a rectangle clipped to
    the image, so its mean factorises into a row mean of column means), as two 1-D passes: 2(2r+1) reads per pixel
    instead of (2r+1)^2. Equal up to float rounding."""
    d = F.avg_pool2d(d, (1, 2 * r + 1), stride=1, padding=(0, r), count_include_pad=False)
    return F.avg_pool2d(d, (2 * r + 1, 1), stride=1, padding=(r, 0), count_include_pad=False)


def motion_magnitude(imgs):
    """imgs [T,3,H,W] in [0,1], one camera, one clip -> d [T,1,H,W]."""
    return motion_d(imgs, imgs.median(dim=0, keepdim=True).values)


def loss_weights(d, alpha):
    """d [T,1,H,W] -> per-image weights with mean 1."""
    w = 1 + alpha * d
    return w / w.mean(dim=(1, 2, 3), keepdim=True)


def camera_key(cam):
    """Training views of the same (static) camera share their camera centre."""
    c = cam.camera_center
    return tuple(round(float(x), 4) for x in c)


def weighted_l1(image, gt, w, normalise=False):
    """mean(|image - gt| * w); normalise=True divides by mean(w) (CLIPGS_FAST_MOTION passes the raw 1 + a d)."""
    l = ((image - gt).abs() * w).mean()
    return l / w.mean() if normalise else l
