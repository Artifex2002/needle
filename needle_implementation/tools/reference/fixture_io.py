"""Framework-independent array manifests for reference export and Needle parity."""
import hashlib
import json
from pathlib import Path

import numpy as np


def array_record(value):
    value = np.asarray(value)
    if value.dtype.hasobject:
        raise ValueError('object arrays are not valid fixtures')
    if not np.isfinite(value).all():
        raise ValueError('non-finite fixture values')
    return {'shape': list(value.shape), 'dtype': str(value.dtype),
            'sha256': hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}


def write_arrays(path, arrays):
    """Hash logical array contents; ZIP metadata is not the numerical identity."""
    records = {key: array_record(value) for key, value in sorted(arrays.items())}
    np.savez_compressed(path, **arrays)
    return records


def verify_arrays(path, expected):
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(expected):
            raise ValueError(f'{path}: array names differ')
        for name in arrays.files:
            if array_record(arrays[name]) != expected[name]:
                raise ValueError(f'{path}: array mismatch: {name}')


def verify_directory(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name, expected in manifest.get('files_sha256', {}).items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'{directory}: file mismatch: {name}')
    for name, records in manifest['archives'].items():
        verify_arrays(directory / name, records)
    return manifest
