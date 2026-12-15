_base_ = '/data/gs/splatdash/ClipGStream/arguments/long360/basketball.py'
# VRU Basketball GZ source clips: our pipeline's 300 iterations with the tuned values of lossspawn/configs/sear_steak_300it.py
OptimizationParams = dict(iterations=300, hash_init_lr=0.0025, hash_final_lr=0.000025, lambda_dssim=0.4, feature_lr=0.0225)
