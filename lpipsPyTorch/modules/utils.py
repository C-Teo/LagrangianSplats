import hashlib
import importlib.util
from collections import OrderedDict
from pathlib import Path

import torch

# Every pretrained file this package loads is pinned by full SHA-256 in
# lpipsPyTorch/weights.sha256 (also read by scripts/install.sh). Nothing here
# downloads anything: a missing or altered file is an error.
#   torchvision/<file>  ImageNet backbones, downloaded by scripts/install.sh into weights/
#   lpips/<path>        LPIPS linear layers, shipped inside the hash-locked lpips wheel
MANIFEST = Path(__file__).resolve().parents[1] / 'weights.sha256'
WEIGHTS_DIR = Path(__file__).resolve().parents[2] / 'weights'


def _pinned_hashes() -> dict:
    hashes = {}
    for line in MANIFEST.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            hashes[name] = digest
    return hashes


def _resolve(name: str) -> Path:
    root, _, rest = name.partition('/')
    if root == 'torchvision':
        return WEIGHTS_DIR / name
    if root == 'lpips':
        return Path(importlib.util.find_spec('lpips').origin).parent / 'weights' / rest
    raise ValueError(f'unknown weights location: {name}')


def load_verified(name: str, map_location=None):
    """Load a pinned weights file after checking its SHA-256, with the safe loader."""
    expected = _pinned_hashes().get(name)
    if expected is None:
        raise ValueError(f'{name} is not pinned in {MANIFEST}')
    path = _resolve(name)
    if not path.is_file():
        raise FileNotFoundError(
            f'{path} is missing. Run `bash scripts/install.sh` to download and verify it.')
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise RuntimeError(
            f'SHA-256 mismatch for {path}; refusing to load it. '
            'Delete it and re-run `bash scripts/install.sh`.')
    return torch.load(path, map_location=map_location, weights_only=True)


def normalize_activation(x, eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True))
    return x / (norm_factor + eps)


def get_state_dict(net_type: str = 'alex', version: str = '0.1'):
    old_state_dict = load_verified(
        f'lpips/v{version}/{net_type}.pth',
        map_location=None if torch.cuda.is_available() else torch.device('cpu'),
    )

    # rename keys
    new_state_dict = OrderedDict()
    for key, val in old_state_dict.items():
        new_key = key
        new_key = new_key.replace('lin', '')
        new_key = new_key.replace('model.', '')
        new_state_dict[new_key] = val

    return new_state_dict
