_base_ = '/data/gs/splatdash/ClipGStream/lossspawn/configs/sear_steak_300it.py'
# 100 iterations with the hash-grid and anchor-feature learning rates doubled (the schedules are flat within a clip)
OptimizationParams = dict(iterations=100, hash_init_lr=0.005, hash_final_lr=0.00005, feature_lr=0.045)
