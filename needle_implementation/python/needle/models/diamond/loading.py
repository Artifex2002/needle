"""Strict plain-array loading and host input validation; no ML framework I/O."""
import hashlib
import json
from pathlib import Path

import numpy as np

import needle as ndl
from needle import nn


class WeightError(ValueError):
    pass


def named_modules(module, prefix=''):
    yield prefix, module
    if isinstance(module, nn.Sequential):
        children = [(str(index), child) for index, child in enumerate(module.modules)]
    else:
        children = [(name, value) for name, value in vars(module).items() if not name.startswith('_')]
    for name, value in children:
        child_prefix = f'{prefix}.{name}' if prefix else name
        if isinstance(value, nn.Module):
            yield from named_modules(value, child_prefix)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                if isinstance(child, nn.Module):
                    yield from named_modules(child, f'{child_prefix}.{index}')


def named_tensors(module):
    result = {}
    for prefix, child in named_modules(module):
        for name, value in vars(child).items():
            if not name.startswith('_') and isinstance(value, ndl.Tensor):
                key = f'{prefix}.{name}' if prefix else name
                result[key] = value
    return result


def load_weights(model, path, manifest=None):
    """Load preconverted weights. Validate all entries before mutating the model.

    Conv weights must already be HWIO, Linear weights (in,out). The exporter
    produces weights.needle.npz; .pt files and framework serializers are unsupported.
    Optional manifest checks the logical array SHA-256 records from the export.
    """
    expected = named_tensors(model)
    records = None
    if manifest is not None:
        metadata = json.loads(Path(manifest).read_text())
        records = metadata.get('archives', {}).get('weights.needle.npz')
        if records is None:
            records = metadata.get('external_archives', {}).get('weights.needle.npz')
        if records is None or set(records) != set(expected):
            raise WeightError('manifest does not describe all expected Needle-layout weights')
    prepared = {}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(expected):
            missing, extra = sorted(set(expected)-set(archive.files)), sorted(set(archive.files)-set(expected))
            raise WeightError(f'weight keys differ: missing={missing}, extra={extra}')
        for name, target in expected.items():
            value = archive[name]
            if value.shape != target.shape or str(value.dtype) != 'float32' or not np.isfinite(value).all():
                raise WeightError(f'invalid shape, float32 dtype or finite values: {name}')
            if records is not None:
                record = {'shape': list(value.shape), 'dtype': str(value.dtype),
                          'sha256': hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
                if record != records[name]:
                    raise WeightError(f'array hash/metadata mismatch: {name}')
            prepared[name] = ndl.Tensor(value, device=target.device, dtype='float32', requires_grad=False)
    for name, value in prepared.items():
        expected[name].data = value
    model._weights_loaded = True
    return model


def validate_actions(actions, num_actions=4, history=4):
    """Validate host actions once before converting them to a device tensor."""
    values = np.asarray(actions)
    if (values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != history or values.dtype.kind not in 'iuf'
            or not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all()
            or (values < 0).any() or (values >= num_actions).any()):
        raise ValueError('actions must be a finite (batch, history) array of valid integer action IDs')
    return values.astype('float32', copy=False)
