import importlib.util
import os
from collections import OrderedDict

import torch


def normalize_activation(x, eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True))
    return x / (norm_factor + eps)


def get_state_dict(net_type: str = 'alex', version: str = '0.1'):
    # The same weight files ship inside the `lpips` wheel, whose hash is pinned in
    # uv.lock, so read them from there instead of downloading from a mutable branch.
    package_dir = os.path.dirname(importlib.util.find_spec('lpips').origin)
    path = os.path.join(package_dir, 'weights', f'v{version}', f'{net_type}.pth')

    old_state_dict = torch.load(
        path,
        map_location=None if torch.cuda.is_available() else torch.device('cpu'),
        weights_only=True,
    )

    # rename keys
    new_state_dict = OrderedDict()
    for key, val in old_state_dict.items():
        new_key = key
        new_key = new_key.replace('lin', '')
        new_key = new_key.replace('model.', '')
        new_state_dict[new_key] = val

    return new_state_dict
