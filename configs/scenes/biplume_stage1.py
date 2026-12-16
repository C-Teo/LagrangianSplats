# Stage 1 on Biplume (synthetic, GT density and velocity). Same Stage 1 settings as
# scalarsyn_stage1.py; sweep runs override momentum_mode, lambda_nse and fix_seed with --set
# (CONFIG=configs/scenes/biplume_stage1.py bash scripts/run_stage1_sweep.sh).
# The scene's own settings (160x320x160 grid, one solver step per frame, 5-frame windows with
# 600 / 200 epochs, half-resolution images, grey background, no inflow) come from biplume.py.
from configs.scenes.biplume import *

expname = "stage1/biplume"

momentum_mode = "orig"
beta_init = 0.009        # only used by the Boussinesq prior; ScalarSyn's value, not yet fitted here
fit_beta = True
nu_init = 0.0
fit_nu = False
momentum_lr = 1e-2
density_blur = 3.0
rho_scale = 1.3e7        # ScalarSyn's; calibrate on a Biplume baseline (calibrate_rho_scale.py)
