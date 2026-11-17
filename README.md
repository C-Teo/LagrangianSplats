# LagrangianSplats: Divergence-Free Transport of Gaussian Primitives for Fluid Reconstruction

Official implementation of the SIGGRAPH 2026 paper:
**LagrangianSplats: Divergence-Free Transport of Gaussian Primitives for Fluid Reconstruction**.

[Project Page](https://taoningxiao.github.io/lagrangiansplats/) | [Paper (arXiv)](https://arxiv.org/abs/2605.09299) | [Dataset (Hugging Face)](https://huggingface.co/datasets/tnx123/LagrangianSplats-Dataset)

![](imgs/representative.jpg)

## Overview

LagrangianSplats reconstructs physically valid 3D fluid motion from sparse 2D observations by transporting Gaussian primitives with a divergence-free velocity representation.

Our framework couples:

- A Lagrangian 3D Gaussian Splatting representation for transport-consistent motion modeling.
- A continuous divergence-free kernel velocity field that enforces incompressibility by construction.
- A sliding-window optimization scheme that enables tractable long-horizon gradient propagation.

## Abstract

Reconstructing 3D fluid velocity fields from sparse 2D video observations is a highly ill-posed inverse problem, demanding both transport consistency with observed motion and physical validity under fluid laws. Existing methods typically impose these constraints through soft penalties, often leading to compromised accuracy and convergence issues. We introduce a reconstruction framework that structurally enforces both constraints.

Specifically, we parameterize the reconstructed velocity using a continuous divergence-free kernel representation, driving the advection of a Lagrangian 3D Gaussian Splatting representation. This formulation intrinsically guarantees both flow incompressibility and long-range transport coherence by construction. To enable efficient optimization of such a constrained system, we introduce a sliding-window scheme that propagates gradients over meaningful temporal horizons while maintaining tractable training costs.

## Installation

The paper results were produced with Python 3.7, PyTorch 1.13.1, and CUDA 11.7 on NVIDIA RTX 4090. This fork manages dependencies with [uv](https://docs.astral.sh/uv/) on Python 3.13, with current library versions pinned and hashed in `uv.lock` (PyTorch 2.15, CUDA 13).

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

## Quick Start

Run reconstruction and evaluation for one scene:

```bash
uv run --no-sync python main.py --configs configs/scenes/<scene>.py
```

Available scenes:

```text
scalarsyn
scalarreal
suzanne
sphere
biplume
```

Outputs are saved under `log/<expname>_<timestamp>/` (including checkpoints, visualizations, and videos).

## Citation

If you find this project useful, please cite:

```bibtex
@article{tao2026lagrangiansplats,
  title={LagrangianSplats: Divergence-Free Transport of Gaussian Primitives for Fluid Reconstruction},
  author={Tao, Ningxiao and Chen, Baoquan and Chu, Mengyu},
  journal={arXiv preprint arXiv:2605.09299},
  year={2026}
}
```

## License

This project is released under the MIT License. See `LICENSE` for details.
