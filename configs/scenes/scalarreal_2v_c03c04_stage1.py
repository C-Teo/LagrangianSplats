# Stage 1 on ScalarReal with two training views, cam_04 (21 deg) and cam_03 (43 deg): both on one
# side, so the held-out test camera cam_01 (116 deg, never trained on) is 73 deg past the nearer one.
# Build the data folder first (links to the existing images, no copies):
#   uv run --no-sync python -m analysis.sparse_views data/smoke/scalarreal data/smoke/scalarreal_2v_c03c04 --cameras cam_03 cam_04
# The camera extent is pinned to the 4-view value so Stage 1's position learning rate and
# densify/prune thresholds match the 4-view baselines (analysis/sparse_views.py).
from configs.scenes.scalarreal_stage1 import *

expname = "stage1/scalarreal_2v_c03c04"
datadir = "data/smoke/scalarreal_2v_c03c04"
FULL_CAMERAS_EXTENT = 1.366970709032617    # cam_00, cam_02, cam_03, cam_04 (tests/test_sparse_views.py)

# New dicts rather than .update(): the imported ones are shared with every other config.
ModelParams = {**ModelParams, 'source_path': datadir, 'cameras_extent': FULL_CAMERAS_EXTENT}
OptimizationParams = {**OptimizationParams, 'use_test_in_training': False}
