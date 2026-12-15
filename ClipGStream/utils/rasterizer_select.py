"""Which 3DGS rasterizer renders (env CLIPGS_RASTERIZER), behind the original diff_gaussian_rasterization interface.

  snug  (default) submodules/diff-gaussian-rasterization-snug: ClipGStream's rasterizer + SnugBox/AccuTile binning
        (fewer Gaussian-tile pairs, identical images and gradients) + count_hits.
  orig  submodules/diff-gaussian-rasterization: ClipGStream's rasterizer as shipped.
  accel submodules/diff-gaussian-rasterization-accel: graphdeco's 3dgs_accel branch (Taming 3DGS: per-Gaussian
        "bucket" backward instead of per-pixel, faster sort) + the same SnugBox/AccuTile binning + count_hits +
        adam_update_masked. Forward images equal snug's (same blend; antialiasing off); its gradients are summed in a
        different order. Its extra outputs (inverse depth) are dropped here.

GaussianRasterizationSettings / GaussianRasterizer: render (takes the original keyword arguments, returns
(image, radii)). FilterSettings / FilterRasterizer: the anchor frustum prefilter, which needs ClipGStream's
visible_filter (Scaffold-GS), so it uses the orig or snug package. PKG: the rendering package (its _C is what
lossspawn.prune.HitRecorder wraps); RETURNS_BUCKETS: its rasterize_gaussians returns the accel tuple layout.
"""
import os

MODE = os.environ.get('CLIPGS_RASTERIZER', 'snug')

if MODE == 'orig':
    import diff_gaussian_rasterization as PKG
    FilterSettings, FilterRasterizer = PKG.GaussianRasterizationSettings, PKG.GaussianRasterizer
else:
    import diff_gaussian_rasterization_snug as _snug
    FilterSettings, FilterRasterizer = _snug.GaussianRasterizationSettings, _snug.GaussianRasterizer
    PKG = _snug

RETURNS_BUCKETS = False
GaussianRasterizationSettings, GaussianRasterizer = PKG.GaussianRasterizationSettings, PKG.GaussianRasterizer

if MODE == 'accel':
    import diff_gaussian_rasterization_accel as PKG
    RETURNS_BUCKETS = True

    def GaussianRasterizationSettings(**kw):
        return PKG.GaussianRasterizationSettings(antialiasing=False, **kw)

    class GaussianRasterizer(PKG.GaussianRasterizer):
        def forward(self, means3D, means2D, opacities, shs=None, colors_precomp=None, scales=None, rotations=None,
                    cov3D_precomp=None):
            color, radii, _invdepth = super().forward(means3D, means2D, opacities, shs=shs, colors_precomp=colors_precomp,
                                                      scales=scales, rotations=rotations, cov3D_precomp=cov3D_precomp)
            return color, radii
elif MODE not in ('snug', 'orig'):
    raise ValueError(f'CLIPGS_RASTERIZER={MODE!r}: expected snug, orig or accel')


def split_forward_outputs(out):
    """(num_rendered, geomBuffer, binningBuffer, imgBuffer) of a PKG._C.rasterize_gaussians result."""
    if RETURNS_BUCKETS:     # num_rendered, num_buckets, color, invdepths, radii, geom, binning, img, sample
        return out[0], out[5], out[6], out[7]
    return out[0], out[3], out[4], out[5]   # num_rendered, color, radii, geom, binning, img
