_base_ = '/data/gs/splatdash/ClipGStream/arguments/dynerf/sear_steak.py'
# tuned defaults (hyperparameter search 3 rounds, best = lossspawn/configs/tune/h12_d4_f3.py):
# hash grid lr x12.5 (0.0002 -> 0.0025), lambda_dssim 0.2 -> 0.4, residual anchor feature lr x3 (0.0075 -> 0.0225)
OptimizationParams = dict(iterations=300, hash_init_lr=0.0025, hash_final_lr=0.000025, lambda_dssim=0.4, feature_lr=0.0225)
# as output/n3dv_sear_steak-10s-12clips/sear_steak_1000it.py: SpaceTimeHashingField needs feat_dim=128
ModelParams = dict(feat_dim=128)
