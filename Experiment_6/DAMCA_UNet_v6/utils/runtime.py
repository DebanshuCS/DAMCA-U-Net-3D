"""Checkpoint loading across the Python 3.6/Torch 1.10 and modern runtimes."""
import inspect
from pathlib import Path
import torch


def load_checkpoint(path, required_version=None):
    # Training checkpoints contain optimizer and RNG objects as well as tensors.
    options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = False
    value = torch.load(str(Path(path)), **options)
    if not isinstance(value, dict) or 'model' not in value:
        raise ValueError('Expected a DAMCA training checkpoint with a model state')
    if required_version is not None and value.get('format_version') != required_version:
        raise ValueError('Checkpoint predates the server pipeline. Start a fresh run; '
                         'do not silently resume with changed inference/loss semantics.')
    return value
