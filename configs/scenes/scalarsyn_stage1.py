# Plan 1 Stage 1: ScalarSyn with the corrected (Boussinesq) momentum prior.
# Only the Stage 1 settings differ from scalarsyn.py. Sweep runs override
# momentum_mode, lambda_nse and fix_seed with --set (see scripts/run_stage1_sweep.sh).
from configs.scenes.scalarsyn import *

expname = "stage1/scalarsyn"

momentum_mode = "boussinesq"

# beta in GT density units. GT fit (analysis/stage1_gt_fit.py) at the same smoothing
# (sigma = 3 training cells) gives 0.0089. Splatted density correlates 0.82 with GT
# (gradients 0.66), so the learned beta is expected near 0.67 x this value
# (analysis/calibrate_rho_scale.py, ref/results/rho_scale_calibration.json).
beta_init = 0.009
fit_beta = True
nu_init = 0.0            # GT could not pin nu down; off by default
fit_nu = False
momentum_lr = 1e-2

density_blur = 3.0
rho_scale = 1.3e7        # splatted density -> GT units (calibrated on frame 0)
