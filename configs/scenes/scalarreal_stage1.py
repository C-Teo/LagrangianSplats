# Stage 1 on ScalarReal (real capture, no GT volumes). Same Stage 1 settings as
# scalarsyn_stage1.py; sweep runs override momentum_mode, lambda_nse and fix_seed with --set
# (CONFIG=configs/scenes/scalarreal_stage1.py bash scripts/run_stage1_sweep.sh).
from configs.scenes.scalarreal import *

expname = "stage1/scalarreal"

momentum_mode = "orig"
beta_init = 0.009        # only used by the Boussinesq prior; units calibrated on ScalarSyn
fit_beta = True
nu_init = 0.0
fit_nu = False
momentum_lr = 1e-2
density_blur = 3.0
rho_scale = 1.3e7

# 120 frames are available; train the first 30 windows (frames 0-29 saved, as ScalarSyn's
# 30 frames) and evaluate those frames. No GT, so the velocity visualisation is skipped.
max_windows = 30
eval_frame_limit = 29
skip_visualize = True
