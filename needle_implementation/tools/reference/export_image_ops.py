"""CPU reference-only nearest-upsample, clamp, floor and DIAMOND quantization."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
import torch.nn.functional as functional

from export_diamond import checked_source
from fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / '.reference/diamond/a1-image')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned torch 2.4.1 / NumPy 1.26.0 reference environment')
    lock = json.loads((ROOT / 'docs/diamond/reference.lock.json').read_text())
    source = ROOT / '.reference/diamond/upstream'
    checked_source(source, lock['source']['commit'])
    sys.path.insert(0, str(source / 'src'))
    from models.diffusion.denoiser import Denoiser

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(20261201)
    arrays, cases = {}, []

    def random(shape):
        return rng.standard_normal(shape).astype(np.float32)

    def save(name, op, config, tensors):
        for key, tensor in tensors.items():
            arrays[f'{name}/{key}'] = tensor.detach().numpy().copy()
            if tensor.grad is not None:
                arrays[f'{name}/{key}_grad'] = tensor.grad.detach().numpy().copy()
        cases.append({'name': name, 'op': op, **config})

    upsampling = [('square_scale', (2, 3, 2, 5), (2, 2), False),
                  ('unequal_scales', (1, 2, 3, 2), (2, 3), False),
                  ('identity', (2, 1, 2, 3), (1, 1), False),
                  ('singleton', (1, 1, 1, 1), (3, 2), False),
                  ('transposed', (2, 3, 2, 5), (2, 2), True)]
    for name, shape, scales, transpose in upsampling:
        x = torch.tensor(random(shape), requires_grad=True)
        view = x.transpose(2, 3) if transpose else x
        y = functional.interpolate(view, scale_factor=scales, mode='nearest')
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        save(f'upsample_{name}', 'upsample', {'scales': list(scales), 'transpose_hw': transpose},
             {'x': x, 'y': y.detach(), 'upstream': upstream})

    values = np.asarray([-3, -1.5, -1, -0.1, 0, 0.2, 1, 1.5, 3], dtype=np.float32)
    for name, lower, upper in [('symmetric', -1, 1), ('asymmetric', -1.5, 0.2), ('equal', 0, 0)]:
        x = torch.tensor(values, requires_grad=True)
        y = torch.clamp(x, lower, upper)
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        save(f'clamp_{name}', 'clamp', {'lower': lower, 'upper': upper},
             {'x': x, 'y': y.detach(), 'upstream': upstream})

    x = torch.tensor(np.asarray([-2.9, -2, -1.1, -1, -0.1, 0, 0.1, 1, 1.9, 2], dtype=np.float32),
                     requires_grad=True)
    y = torch.floor(x)
    upstream = torch.tensor(random(tuple(y.shape)))
    y.backward(upstream)
    save('floor_signed', 'floor', {}, {'x': x, 'y': y.detach(), 'upstream': upstream})

    codes = np.arange(256, dtype=np.float32)
    thresholds = (codes / np.float32(255)) * np.float32(2) - np.float32(1)
    values = np.concatenate([thresholds, np.nextafter(thresholds, -np.inf),
                             np.nextafter(thresholds, np.inf),
                             ((codes[:-1] + np.float32(0.5)) / np.float32(255)) * 2 - 1,
                             np.asarray([-2, 2, -1, 1, -0.5, 0, 0.5], dtype=np.float32)])
    for name, values in [('boundaries', values), ('random', random((2, 3, 4, 5))*2)]:
        x = torch.tensor(values, requires_grad=True)
        # Use the unmodified reference method with zero raw model output and
        # c_skip=1: it executes exactly the quantization expression we need.
        from types import SimpleNamespace
        cs = SimpleNamespace(c_skip=torch.ones_like(x), c_out=torch.zeros_like(x))
        y = Denoiser.wrap_model_output(None, x, torch.zeros_like(x), cs)
        byte_codes = x.detach().clamp(-1, 1).add(1).div(2).mul(255).byte()
        save(f'quantize_{name}', 'quantize', {}, {'x': x, 'y': y, 'codes': byte_codes})

    args.out.mkdir(parents=True)
    records = write_arrays(args.out / 'arrays.npz', arrays)
    manifest = {'schema_version': 1, 'purpose': 'CPU image operator/reference quantization oracle',
                'source': lock['source'], 'torch': torch.__version__, 'numpy': np.__version__,
                'python': sys.version, 'platform': platform.platform(), 'device': 'cpu',
                'seed': 20261201, 'cases': cases,
                'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'archives': {'arrays.npz': records}, 'files_sha256': {}}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    verify_directory(args.out)
    print(f'Exported {len(cases)} cases / {len(arrays)} arrays to {args.out}')


if __name__ == '__main__':
    main()
