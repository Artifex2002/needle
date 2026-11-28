"""Export CPU normalization/SiLU output and gradient oracles; reference-only."""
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
from fixture_io import write_arrays, verify_directory

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / '.reference/diamond/a1-normalization')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned torch 2.4.1 / NumPy 1.26.0 reference environment')
    lock = json.loads((ROOT / 'docs/diamond/reference.lock.json').read_text())
    source = ROOT / '.reference/diamond/upstream'
    checked_source(source, lock['source']['commit'])
    sys.path.insert(0, str(source / 'src'))
    from models.blocks import AdaGroupNorm

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(20261129)
    arrays, cases = {}, []

    def random(shape):
        return rng.standard_normal(shape).astype(np.float32)

    def save(name, op, config, tensors):
        for key, tensor in tensors.items():
            arrays[f'{name}/{key}'] = tensor.detach().numpy().copy()
            if tensor.grad is not None:
                arrays[f'{name}/{key}_grad'] = tensor.grad.detach().numpy().copy()
        cases.append({'name': name, 'op': op, **config})

    group_cases = [
        ('rank2', (2, 8), 2, True, 'random'),
        ('rank3', (2, 8, 7), 4, True, 'random'),
        ('diamond64', (2, 64, 4, 5), 2, True, 'random'),
        ('diamond128', (1, 128, 3, 2), 4, True, 'random'),
        ('no_affine', (3, 8, 2, 2), 8, False, 'random'),
        ('constant', (2, 8, 3, 2), 2, True, 'constant'),
        ('near_constant', (2, 8, 3, 2), 2, True, 'near_constant'),
    ]
    for name, shape, groups, affine, kind in group_cases:
        data = random(shape)
        if kind == 'constant':
            data.fill(3.25)
        elif kind == 'near_constant':
            data = 1 + data * 1e-4
        x = torch.tensor(data, requires_grad=True)
        grad = torch.tensor(random(shape))
        params = {'x': x, 'upstream': grad}
        weight = torch.tensor(random((shape[1],)), requires_grad=True) if affine else None
        bias = torch.tensor(random((shape[1],)), requires_grad=True) if affine else None
        y = functional.group_norm(x, groups, weight, bias, eps=1e-5)
        y.backward(grad)
        if affine:
            params.update(weight=weight, bias=bias)
        if kind in ('constant', 'near_constant'):
            # A float64 oracle from the exact same float32 inputs distinguishes
            # low-variance mathematical accuracy from float32 kernel roundoff.
            x64 = torch.tensor(data.astype(np.float64), requires_grad=True)
            w64 = torch.tensor(weight.detach().numpy().astype(np.float64), requires_grad=True)
            b64 = torch.tensor(bias.detach().numpy().astype(np.float64), requires_grad=True)
            y64 = functional.group_norm(x64, groups, w64, b64, eps=1e-5)
            y64.backward(grad.double())
            params.update(x64=x64, weight64=w64, bias64=b64, y64=y64.detach())
        save(name, 'group_norm', {'groups': groups, 'channels': shape[1], 'affine': affine,
                                  'eps': 1e-5}, {**params, 'y': y.detach()})

    for channels in (16, 64, 128):
        name = f'adaptive{channels}'
        shape, cond_channels = (2, channels, 3, 2), 11
        model = AdaGroupNorm(channels, cond_channels).cpu().float().eval()
        with torch.no_grad():
            model.linear.weight.copy_(torch.from_numpy(random((2 * channels, cond_channels)) * 0.1))
            model.linear.bias.copy_(torch.from_numpy(random((2 * channels,)) * 0.1))
        x = torch.tensor(random(shape), requires_grad=True)
        cond = torch.tensor(random((shape[0], cond_channels)), requires_grad=True)
        grad = torch.tensor(random(shape))
        y = model(x, cond)
        y.backward(grad)
        save(name, 'ada_group_norm', {'channels': channels, 'cond_channels': cond_channels},
             {'x': x, 'cond': cond, 'weight': model.linear.weight, 'bias': model.linear.bias,
              'upstream': grad, 'y': y.detach()})

    for name, values in [
        ('silu_extreme', np.asarray([-100, -30, -10, -2, -1, -0.1, 0, 0.1, 1, 2, 10, 30, 100],
                                   dtype=np.float32)),
        ('silu_random', random((2, 3, 4, 5))),
    ]:
        x = torch.tensor(values, requires_grad=True)
        grad = torch.tensor(random(values.shape))
        y = functional.silu(x)
        y.backward(grad)
        save(name, 'silu', {}, {'x': x, 'upstream': grad, 'y': y.detach()})
    args.out.mkdir(parents=True)
    records = write_arrays(args.out / 'arrays.npz', arrays)
    manifest = {'schema_version': 1, 'purpose': 'CPU primitive forward/backward reference',
                'source': lock['source'], 'torch': torch.__version__, 'numpy': np.__version__,
                'python': sys.version, 'platform': platform.platform(), 'device': 'cpu',
                'seed': 20261129, 'cases': cases,
                'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'archives': {'arrays.npz': records}, 'files_sha256': {}}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    verify_directory(args.out)
    print(f'Exported {len(cases)} cases / {len(arrays)} arrays to {args.out}')


if __name__ == '__main__':
    main()
