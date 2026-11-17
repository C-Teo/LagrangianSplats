"""Process-wide safety settings. Call harden_runtime() first thing in every entrypoint."""

import os


def _blocked_download(url, *args, **kwargs):
    raise RuntimeError(
        f'Blocked runtime download of {url}. This project never downloads at runtime: '
        'pretrained weights are fetched and SHA-256 checked by `bash scripts/install.sh` '
        'and loaded through lpipsPyTorch.modules.utils.load_verified.')


def harden_runtime():
    # Every torch.load becomes weights-only, even a call that passes weights_only=False,
    # so no checkpoint or weights file can run code while being unpickled.
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    os.environ.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)

    # torch.hub (used by torchvision's `weights=` and by `lpips`) downloads without a hash
    # check and unpickles with weights_only=False. Make any such download fail instead.
    import torch.hub
    torch.hub.download_url_to_file = _blocked_download
