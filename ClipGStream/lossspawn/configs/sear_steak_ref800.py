_base_ = '/data/gs/splatdash/ClipGStream/arguments/dynerf/sear_steak.py'
# clip 0 (reference) in 800 iterations with the live pipeline (trainReferenceClip.py CLIPGS_REF_FAST=1, logs/ref300.sh);
# otherwise the reference hyperparameters of output/n3dv_sear_steak-10s-12clips/sear_steak_1000it.py
OptimizationParams = dict(iterations=800)
ModelParams = dict(feat_dim=128)   # SpaceTimeHashingField needs feat_dim=128
