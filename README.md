# VortexSplat: Enforcing Buoyancy-Driven Momentum in Lagrangian Gaussian Smoke Reconstruction

CSC2539 course project (University of Toronto), built on
[LagrangianSplats](https://arxiv.org/abs/2605.09299) (Tao, Chen and Chu, SIGGRAPH 2026)
([project page](https://taoningxiao.github.io/lagrangiansplats/),
[dataset](https://huggingface.co/datasets/tnx123/LagrangianSplats-Dataset)).

Report: [`CSC2539_Final_Report.pdf`](CSC2539_Final_Report.pdf) (proposal:
[`Project_Proposal.pdf`](Project_Proposal.pdf)).

![](imgs/vortex_gaussians_overview.png)

## Overview

LagrangianSplats reconstructs 3D smoke from multi-view video: the density is a set of Gaussians
moved by a divergence-free velocity, fitted in sliding windows. Its momentum equation is only a
soft, force-free penalty, so the velocity is free to be wrong wherever the images do not constrain
it. This project works in two stages.

**Stage 1: a corrected soft prior (negative result).** We fixed the stretching term of the original
vorticity residual and added Boussinesq buoyancy and viscosity with learned coefficients β and ν.
On the 3D ground truth these terms explain only about 13% of the force-free residual, and in a
12-run sweep the corrected soft prior did not improve the reconstructed velocity consistently,
while any prior strength cost image quality. `configs/base.py:momentum_mode` selects the
prior: `orig` (paper), `orig_fixed` or `boussinesq`.

**Stage 2: Vortex Gaussians (`vortex_gaussians/`).** The rendered Gaussians become vortex elements.
Each carries a circulation that is splatted to a vorticity grid; the velocity comes from a spectral
Poisson solve, and the Gaussians are advected with vortex stretching and a Boussinesq buoyancy
torque. Momentum is therefore built into the representation rather than penalised. A learned
initial flow, per-window corrections in chained 10-frame windows, and a small per-Gaussian
appearance drift complete the model. β is learned inside a physical range estimated from the
plume's observed rise speed, without ground truth.

## Results (ScalarSyn, test camera held out)

Mean of three held-out Stage 1 baselines; velocity is compared with ground truth inside the smoke.

| | Stage 1 (LagrangianSplats) | Stage 2 (ours) |
|---|---|---|
| Test PSNR / SSIM | 27.44 / 0.918 | 27.41 / 0.918 |
| Velocity MSE | 0.0863 | **0.0498** (42% lower) |
| Velocity cosine | 0.499 | **0.575** |
| Forecast frames 11–28 (fit on 0–10): velocity MSE | 0.1209 | **0.0712** |
| Forecast frames 11–28: test PSNR | 20.88 | **24.01** |

- Buoyancy does not change the fitted images (test PSNR 27.0 dB for every β) but the forecast needs
  it: with β = 0 the visible-smoke velocity error is 20% higher than with the true β, and the
  forecast renders 1.3 dB worse. The learned β lands within 15% of ground truth.
- Limitations: the plume core is about half as fast as ground truth, because vortex elements exist
  only where smoke is visible; Stage 2 fits its training views 9.5 dB worse than Stage 1's per-frame
  fit; the velocity results are on one scene. Biplume, the other GT scene without obstacles, is driven by
  two opposing jets rather than buoyancy (its GT buoyancy fit explains 0%), so it is out of scope.

### Real capture (ScalarReal, no ground-truth velocity)

Same protocol and settings; only images and β can be scored. Mean of three held-out baselines:

| | Stage 1 (LagrangianSplats) | Stage 2 (ours) |
|---|---|---|
| Test PSNR / SSIM, frames 1–28 | 27.81 / 0.968 | **28.78 / 0.971** |
| Forecast frames 11–28: test PSNR | 25.05 (smoke frozen at frame 10) | **27.45** (β = 0: 26.43) |

- Stage 2 renders the held-out camera better than Stage 1 on every baseline (+0.7 to +1.1 dB).
- The GT-free β range from the rise speed is 0.006–0.07. β settles on its floor, and buoyancy
  improves the forecast on two of three baselines only.
- Two training cameras instead of four (both stages retrained, Stage 1's camera extent kept at its
  four-view value): Stage 2 still leads, but by less. Test PSNR, Stage 1 → Stage 2: 27.63 → 28.13 dB
  with the cameras either side of the test camera, 24.88 → 25.10 dB with both on one side (four
  views: +0.97 dB). The physics does not make up for missing views.

## Installation

The original LagrangianSplats results were produced with Python 3.7, PyTorch 1.13.1, and CUDA 11.7 on NVIDIA RTX 4090. This fork manages dependencies with [uv](https://docs.astral.sh/uv/) on Python 3.13, with current library versions pinned and hashed in `uv.lock` (PyTorch 2.15, CUDA 13).

```bash
uv sync
bash scripts/install.sh
uv run --no-sync python main.py --configs configs/scenes/scalarsyn.py
```

`uv sync` installs the locked Python dependencies. Dependency policy lives in `pyproject.toml` under `[tool.uv]`: wheels only (no sdist builds) and a 7-day cooldown on new releases.

`scripts/install.sh` then does the rest, in this order:

1. Downloads the dataset, verifies it and scans it (see [Dataset](#dataset)).
2. Downloads the pretrained weights for the LPIPS metric (see [Pretrained weights](#pretrained-weights)).
3. Clones the two CUDA extensions at pinned commits (see [CUDA extensions](#cuda-extensions)).
4. Compiles them into `.venv` and checks that they import.

It is safe to re-run; finished scenes, verified weights and existing clones are skipped.

Always run the code with `uv run --no-sync`. The compiled extensions are not part of `uv.lock`, so a plain `uv run` or `uv sync` removes them; re-run `scripts/install.sh` if that happens.

Make sure the CUDA toolkit visible through `nvcc` matches the CUDA version used by PyTorch. For example, CUDA extensions can fail to build if PyTorch is compiled with CUDA 13.x but `nvcc` is CUDA 12.x.

Check versions before building:

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvcc --version
```

### Pretrained weights

The LPIPS evaluation metric uses ImageNet-pretrained VGG16, AlexNet and SqueezeNet 1.1 backbones from `download.pytorch.org`, plus small LPIPS linear layers shipped inside the hash-locked `lpips` wheel. Every one of these files is pinned by full SHA-256 in `lpipsPyTorch/weights.sha256`:

- `scripts/install.sh` downloads the backbones into `weights/` (gitignored, files made read-only) and rejects any file whose hash does not match.
- The code checks the hash again every time it loads a file, then loads it with PyTorch's safe weights-only loader. A missing or altered file is an error; nothing is downloaded at runtime.

torchvision's built-in `weights=` downloader is not used, because it neither checks hashes nor uses the safe loader.

### Runtime safeguards

`main.py` calls `utils/security.py:harden_runtime()` before anything else. It:

- forces every `torch.load` to the safe weights-only loader, even one that asks for `weights_only=False`, so a checkpoint cannot run code while being loaded;
- blocks all `torch.hub` downloads, so no library can silently fetch and unpickle files at runtime.

Any new entrypoint script should call `harden_runtime()` first as well. For extra isolation the code needs no network at runtime, so it can be run with networking disabled, for example `unshare -rn uv run --no-sync python main.py ...` on Linux.

### CUDA extensions

The renderer relies on two CUDA extensions from the official implementation of the 3D Gaussian Splatting paper, [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl, Kopanas, Leimkühler and Drettakis, SIGGRAPH 2023), by the GRAPHDECO group at Inria. They are not on PyPI, so `scripts/install.sh` clones them and pins each one by full commit hash:

| Folder | Source | Pinned commit |
|---|---|---|
| `submodules/depth-diff-gaussian-rasterization` | [graphdeco-inria/diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization) (differentiable Gaussian rasterizer) | `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d` |
| `submodules/depth-diff-gaussian-rasterization/third_party/glm` | [g-truc/glm](https://github.com/g-truc/glm) (header-only maths library used by the rasterizer) | `5c46b9c07008ae65cb81ab79cd677ecc1934b903` |
| `submodules/simple-knn` | [bkerbl/simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) on Inria GitLab (nearest-neighbour distances) | `86710c2d4b46680c02301765dd79e465819c8f19` |

The script refuses to build if a clone is not at its pinned commit or has modified tracked files. The one change it makes itself is adding `#include <cstdint>` to `cuda_rasterizer/rasterizer_impl.h`, which the pinned rasterizer commit needs in order to compile with recent GCC.

Both extensions are licensed by Inria for non-commercial research and evaluation use only; see the `LICENSE.md` in each folder.

## Dataset

Scene data and ground-truth volumes are hosted on [Hugging Face](https://huggingface.co/datasets/tnx123/LagrangianSplats-Dataset). `scripts/install.sh` downloads them:

```bash
bash scripts/install.sh                 # scalarsyn only (default, about 0.7 GB)
bash scripts/install.sh sphere suzanne  # specific scenes
bash scripts/install.sh all             # every scene (about 12.8 GB)
bash scripts/install.sh none            # no dataset, only build the extensions
```

Before a scene reaches `data/smoke/` or `gt/`, each archive goes through:

1. **Checksum.** Its SHA-256 must match the value pinned in `scripts/install.sh` (copied from the dataset's `SHA256SUMS`).
2. **Archive scan.** It is unpacked into `data/.staging/` one entry at a time. Paths that escape the directory, symlinks, hard links, device files and any file type outside a short allow-list (`.png`, `.jpg`, `.ppm`, `.pgm`, `.json`, `.npy`, `.npz`, `.ply`, `.txt`, `.md`) are rejected, and total size is capped (`LS_MAX_UNPACKED_GB`, default 100).
3. **File scan.** Every unpacked file is checked structurally: PNG chunk checksums and no data appended after the image, JPEG segment structure, PPM/PGM size against its header, image dimensions, and numpy headers that must describe a plain numeric array whose size matches the file exactly. Pickled (object) numpy arrays are rejected. Executable bits are removed.

If any check fails, nothing is installed. The scan is structural: it catches disguised or malformed files, not a flaw in an image decoder triggered by a well-formed file.

Downloaded archives are kept in `data/.downloads/` so re-runs do not fetch them again. `data/` and `gt/` are gitignored.

Local structure after installation:

```text
data/smoke/scalarsyn
data/smoke/scalarreal
data/smoke/suzanne
data/smoke/sphere
data/smoke/biplume

gt/scalarsyn
gt/suzanne
gt/sphere
gt/biplume
```

`scalarreal` is real-captured and does not include default GT volumes. GT files are only required for evaluation against reference density/velocity fields.

## Usage

Always run with `uv run --no-sync` (see Installation).

### Stage 1 (LagrangianSplats baselines)

```bash
uv run --no-sync python main.py --configs configs/scenes/<scene>.py   # original pipeline, one scene
# Held-out baselines used by Stage 2 (test camera excluded from training), ~37 min each on an RTX 4070 Laptop:
MODES=orig LAMBDAS=0.1 SEEDS="0 1" SUFFIX=_heldout EXTRA_SET="use_test_in_training=False" \
  bash scripts/run_stage1_sweep.sh
# Momentum-prior sweep (orig / orig_fixed / boussinesq x lambda); CONFIG=configs/scenes/<scene>_stage1.py for other scenes
bash scripts/run_stage1_sweep.sh
```

Scenes: `scalarsyn`, `scalarreal`, `suzanne`, `sphere`, `biplume`. Stage 1 runs write
`log/stage1/<mode>_lam<lambda><suffix>/seed<k>_<timestamp>/` (checkpoints, per-frame Gaussians and
velocities, `metrics.txt`, image evaluation).

### Stage 2 (Vortex Gaussians)

Whole-sequence fit on a Stage 1 baseline, about 25 min on an RTX 4070 Laptop:

```bash
uv run --no-sync python -m vortex_gaussians.train_vortex --baseline log/stage1/orig_lam0.1_heldout/seed0_<timestamp> \
  --start 0 --frames 28 --chain 10 --epochs 120 --substeps 6 --max-cfl 0.5 --lr 0.2 \
  --torque-inside-only --stretch-rate-max 1.0 --gamma-clip 85 \
  --init-circulation zero --learn-initial --initial-lr 0.01 --beta 0.009 --beta-range 0.005 0.045 \
  --initial-decay 3.0 --fill-missing-inflow --appearance-drift 100 \
  --out results/stage2_chain_drift100_heldout_s0
uv run --no-sync python -m analysis.plan3_velocity_eval results/stage2_chain_drift100_heldout_s0 \
  --out results/plan3_velocity_eval.json
uv run --no-sync python -m analysis.plan3_image_eval results/stage2_chain_drift100_heldout_s0 \
  --tolerance 0.1 --out results/plan3_image_eval.json
```

Forecast instead: replace `--frames 28 --chain 10` with `--frames 10 --predict 18` (fit frames 0–10,
roll out 11–28 without their images). Other options: `--beta 0 --fix-beta` or
`--beta 0.008 --fix-beta` in place of `--beta 0.009 --beta-range ...` (buoyancy ablation), `--nu` / `--fit-nu` (viscosity, single window only).
`results/*.sh` hold the exact commands behind each result.

ScalarReal: train the baselines with `CONFIG=configs/scenes/scalarreal_stage1.py` (as above, suffix
`_heldout_sreal`), then `bash scripts/run_scalarreal_stage2.sh <baseline> <tag> 0.006 0.07` runs the
whole-sequence, forecast and β = 0 fits; score them with `analysis.plan3_image_eval` and
`analysis.forecast_image_summary` (velocity evaluation exits, as there is no GT).

Two-view ScalarReal: build a data folder with two training cameras (links, no copies), then run both
stages on it as above. For the cameras on one side, use `scalarreal_2v_c03c04` and `cam_03 cam_04`:

```bash
uv run --no-sync python -m analysis.sparse_views data/smoke/scalarreal data/smoke/scalarreal_2v_c00c02 \
  --cameras cam_00 cam_02
# Stage 1: CONFIG=configs/scenes/scalarreal_2v_c00c02_stage1.py (camera extent pinned to the 4-view value)
bash scripts/run_scalarreal_stage2.sh <2-view baseline> <tag> 0.006 0.07
```

### Layout

```text
vortex_gaussians/   Stage 2 model: splatting, Poisson solve, dynamics, chaining, initial flow, drift
analysis/           evaluation (plan3_*, stage2_velocity_eval), figures, diagnostics
velocity_training/  Stage 1 training, including the momentum priors
configs/            base settings and per-scene configs (*_stage1.py for the Stage 1 sweep)
scripts/            install, Stage 1 sweep, run pruning
tests/              unit tests (uv run --no-sync python -m pytest tests)
results/, log/      outputs (gitignored)
```

## Citation

This project builds on LagrangianSplats; please cite the original paper:

```bibtex
@article{tao2026lagrangiansplats,
  title={LagrangianSplats: Divergence-Free Transport of Gaussian Primitives for Fluid Reconstruction},
  author={Tao, Ningxiao and Chen, Baoquan and Chu, Mengyu},
  journal={arXiv preprint arXiv:2605.09299},
  year={2026}
}
```

## License

This project is released under the MIT License, as is LagrangianSplats. See `LICENSE` for details.
The CUDA extensions have their own non-commercial licence (see [CUDA extensions](#cuda-extensions)).
