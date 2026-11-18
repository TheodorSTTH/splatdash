"""splatdash: 3D Gaussian splatting from posed photos.

Modules:
    data     load scenes (nerfstudio format, downloaded from Hugging Face)
    model    GaussianModel, the trainable parameters
    sh       spherical harmonics colours
    render   rasterize Gaussians on CUDA (gsplat) or CPU (pure PyTorch)
    losses   L1 + SSIM training loss, PSNR
    train    Trainer and `run`, the full train -> evaluate -> export pipeline
    io       .ply export / import and checkpoints
    cli      the `splatdash` command
"""
