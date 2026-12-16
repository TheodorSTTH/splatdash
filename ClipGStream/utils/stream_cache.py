"""CLIPGS_KEEP_MODEL=1 (lossspawn/stream_loop.py, all clips in one process): keep the trained model of clip k in GPU
memory for what clip k+1 would otherwise read back from disk: track spawning (lossspawn/spawn.py loads the clip-k
model from history/) and the warm motion grid (lossspawn/train_carry.py loads history/FDHash_k.pth). This module is
imported normally, so its state survives the per-clip runpy runs of the scripts.
"""
import os

_MODEL = {}
_CAMS = {}


def enabled():
    return os.environ.get('CLIPGS_KEEP_MODEL', '0') == '1'


def put_model(clip, model_path, gaussians):
    """After clip `clip` is trained and saved. Its optimizers are dropped (their state is not needed any more)."""
    gaussians.optimizer = None
    gaussians.dy_optimizer = None
    _MODEL.clear()
    _MODEL.update(clip=int(clip), path=os.path.abspath(model_path), model=gaussians)


def get_model(clip, model_path):
    """The kept model of clip `clip` for this model directory, or None."""
    if _MODEL.get('clip') == int(clip) and _MODEL.get('path') == os.path.abspath(model_path):
        return _MODEL['model']
    return None


def cameras(key, load):
    """Camera poses / intrinsics (static rigs: the same for every clip), read once per process."""
    if key not in _CAMS:
        _CAMS[key] = load()
    return _CAMS[key]
