"""CPU reference-only sin/cos, concatenation, and DIAMOND Fourier fixtures."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from export_diamond import checked_source
from fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / '.reference/diamond/a1-trig-concat')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned torch 2.4.1 / NumPy 1.26.0 reference environment')
    lock = json.loads((ROOT / 'docs/diamond/reference.lock.json').read_text())
    source = ROOT / '.reference/diamond/upstream'
    checked_source(source, lock['source']['commit'])
    sys.path.insert(0, str(source / 'src'))
    sys.path.insert(0, str(ROOT / 'needle_implementation/tools'))
    from models.blocks import FourierFeatures
    from diamond_reference import verify

    checkpoint_item = next(a for a in lock['artifacts'] if a['cache_path'].endswith('Breakout.pt'))
    checkpoint = ROOT / '.reference/diamond' / checkpoint_item['cache_path']
    verify(checkpoint, checkpoint_item)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(20261130)
    arrays, cases = {}, []

    def random(shape):
        return rng.standard_normal(shape).astype(np.float32)

    def save(name, op, config, tensors):
        for key, tensor in tensors.items():
            arrays[f'{name}/{key}'] = tensor.detach().numpy().copy()
            if tensor.grad is not None:
                arrays[f'{name}/{key}_grad'] = tensor.grad.detach().numpy().copy()
        cases.append({'name': name, 'op': op, **config})

    angles = np.asarray([0, math.pi/2, -math.pi/2, math.pi, -math.pi, 1e-6, -1e-6,
                         15.25, -30, 1e4, -1e4], dtype=np.float32)
    for op in ('sin', 'cos'):
        for label, values, transpose in [('angles', angles, False),
                                         ('transposed', random((3, 5)), True)]:
            x = torch.tensor(values, requires_grad=True)
            view = x.transpose(0, 1) if transpose else x
            y = getattr(torch, op)(view)
            upstream = torch.tensor(random(tuple(y.shape)))
            y.backward(upstream)
            save(f'{op}_{label}', op, {'transpose': transpose},
                 {'x': x, 'y': y.detach(), 'upstream': upstream})

    specs = [('batch', [(1, 4), (3, 4), (2, 4)], 0),
             ('channels', [(2, 1, 3), (2, 4, 3), (2, 2, 3)], 1),
             ('last_axis', [(2, 3, 1), (2, 3, 4)], -1),
             ('vectors', [(3,), (1,), (5,)], -1),
             ('single_input', [(2, 3)], 1)]
    for name, shapes, axis in specs:
        tensors = [torch.tensor(random(shape), requires_grad=True) for shape in shapes]
        y = torch.cat(tensors, dim=axis)
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        save(f'concat_{name}', 'concat', {'axis': axis, 'inputs': len(tensors)},
             {**{f'x{i}': x for i, x in enumerate(tensors)}, 'y': y.detach(), 'upstream': upstream})

    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    weight = state['denoiser.inner_model.noise_emb.weight']
    fourier = FourierFeatures(256).cpu().float().eval()
    fourier.load_state_dict({'weight': weight}, strict=True)
    x = torch.tensor(np.asarray([-0.3, 0, 0.4], dtype=np.float32), requires_grad=True)
    y = fourier(x)
    upstream = torch.tensor(random(tuple(y.shape)))
    y.backward(upstream)
    save('diamond_fourier', 'fourier', {},
         {'x': x, 'weight': fourier.weight, 'y': y.detach(), 'upstream': upstream})

    args.out.mkdir(parents=True)
    records = write_arrays(args.out / 'arrays.npz', arrays)
    manifest = {'schema_version': 1, 'purpose': 'CPU trig/concat/Fourier forward/backward reference',
                'source': lock['source'], 'checkpoint_sha256': checkpoint_item['sha256'],
                'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version,
                'platform': platform.platform(), 'device': 'cpu', 'seed': 20261130,
                'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'cases': cases, 'archives': {'arrays.npz': records}, 'files_sha256': {}}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    verify_directory(args.out)
    print(f'Exported {len(cases)} cases / {len(arrays)} arrays to {args.out}')


if __name__ == '__main__':
    main()
