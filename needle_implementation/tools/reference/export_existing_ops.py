"""CPU-only oracles for DIAMOND's existing conv, conditioning, attention and EDM math."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as functional

from export_diamond import checked_source
from fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / '.reference/diamond/a1-existing')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned torch 2.4.1 / NumPy 1.26.0 reference environment')
    lock = json.loads((ROOT/'docs/diamond/reference.lock.json').read_text())
    source = ROOT/'.reference/diamond/upstream'
    checked_source(source, lock['source']['commit'])
    sys.path.insert(0, str(source/'src'))
    sys.path.insert(0, str(ROOT/'needle_implementation/tools'))
    from models.blocks import SelfAttention2d
    from models.diffusion.denoiser import Denoiser
    from diamond_reference import verify
    item = next(a for a in lock['artifacts'] if a['cache_path'].endswith('Breakout.pt'))
    checkpoint = ROOT/'.reference/diamond'/item['cache_path']
    verify(checkpoint, item)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(20261202)
    arrays, cases = {}, []

    def random(shape):
        return rng.standard_normal(shape).astype(np.float32)

    def save(name, op, config, tensors):
        for key, value in tensors.items():
            arrays[f'{name}/{key}'] = value.detach().numpy().copy()
            if value.is_leaf and value.grad is not None:
                arrays[f'{name}/{key}_grad'] = value.grad.detach().numpy().copy()
        cases.append({'name': name, 'op': op, **config})

    conv_specs = [
        ('input64', 'denoiser.inner_model.conv_in', (1, 15, 64, 64), 1),
        ('input_batch2', 'denoiser.inner_model.conv_in', (2, 15, 8, 8), 1),
        ('output', 'denoiser.inner_model.conv_out', (2, 64, 8, 8), 1),
        ('downsample', 'denoiser.inner_model.unet.downsamples.1.conv', (2, 64, 16, 16), 2),
        ('qkv1x1', 'denoiser.inner_model.unet.mid_blocks.resblocks.0.attn.qkv_proj', (2, 64, 8, 8), 1),
        ('odd_stride2', 'denoiser.inner_model.unet.downsamples.1.conv', (1, 64, 7, 7), 2),
    ]
    for name, prefix, shape, stride in conv_specs:
        x = torch.tensor(random(shape), requires_grad=True)
        weight = state[prefix+'.weight'].clone().requires_grad_(True)
        bias = state[prefix+'.bias'].clone().requires_grad_(True)
        padding = weight.shape[-1]//2
        y = functional.conv2d(x, weight, bias, stride=stride, padding=padding)
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        extra = {}
        if name == 'input64':
            # The weight gradient sums 4096 spatial positions. Compare its
            # float32 implementations to a float64 oracle from identical inputs.
            weight64 = weight.detach().double().requires_grad_(True)
            y64 = functional.conv2d(x.detach().double(), weight64, bias.detach().double(),
                                   stride=stride, padding=padding)
            y64.backward(upstream.double())
            extra['weight_grad64'] = weight64.grad.detach()
        save(f'conv_{name}', 'conv', {'stride': stride, 'padding': padding, 'checkpoint_prefix': prefix},
             {'x': x, 'weight': weight, 'bias': bias, 'y': y.detach(), 'upstream': upstream, **extra})

    for batch in (1, 2):
        acts = np.asarray([[0, 1, 2, 3], [3, 3, 1, 0]], dtype=np.int64)[:batch]
        weight = state['denoiser.inner_model.act_emb.0.weight'].clone().requires_grad_(True)
        indices = torch.tensor(acts)
        y = functional.embedding(indices, weight).flatten(1)
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        save(f'embedding_b{batch}', 'embedding', {},
             {'indices': indices, 'weight': weight, 'y': y.detach(), 'upstream': upstream})

    for batch in (1, 2):
        name = f'conditioning_b{batch}'
        x = torch.tensor(random((batch, 256)), requires_grad=True)
        model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256))
        sd = {k.removeprefix('denoiser.inner_model.cond_proj.'): v for k, v in state.items()
              if k.startswith('denoiser.inner_model.cond_proj.')}
        model.load_state_dict(sd, strict=True)
        y = model(x)
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        save(name, 'conditioning', {}, {'x': x, 'y': y.detach(), 'upstream': upstream,
                                       **dict(model.named_parameters())})

    for batch in (1, 2):
        prefix = 'denoiser.inner_model.unet.mid_blocks.resblocks.0.attn.'
        model = SelfAttention2d(64).cpu().float().eval()
        model.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}, strict=True)
        x = torch.tensor(random((batch, 64, 8, 8)), requires_grad=True)
        y = model(x)
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        with torch.no_grad():
            normalized = model.norm(x)
            packed = model.qkv_proj(normalized)
            qkv = packed.reshape(batch, 24, 8, 64).transpose(2, 3).contiguous()
            q, k, v = qkv.chunk(3, dim=1)
            logits = (q @ k.transpose(-2, -1))/(8**0.5)
            probabilities = functional.softmax(logits, dim=-1)
        save(f'attention_b{batch}', 'attention', {},
             {'x': x, 'y': y.detach(), 'upstream': upstream, 'normalized': normalized,
              'packed': packed, 'q': q, 'k': k, 'v': v, 'logits': logits,
              'probabilities': probabilities, **dict(model.named_parameters())})

    # Exercise the actual reference method without constructing/training the U-Net.
    holder = SimpleNamespace(cfg=SimpleNamespace(sigma_data=0.5, sigma_offset_noise=0.3))
    for name, values in [('scalar', np.asarray(5, dtype=np.float32)),
                         ('per_row', np.asarray([0, 0.002, 0.15, 5], dtype=np.float32))]:
        sigma = torch.tensor(values, requires_grad=True)
        cs = Denoiser.compute_conditioners(holder, sigma)
        y = torch.cat([value.reshape(-1) for value in vars(cs).values()])
        upstream = torch.tensor(random(tuple(y.shape)))
        y.backward(upstream)
        save(f'edm_{name}', 'edm', {'sigma_data': 0.5, 'sigma_offset_noise': 0.3,
                                   'shapes': {k: list(v.shape) for k, v in vars(cs).items()}},
             {'sigma': sigma, 'y': y.detach(), 'upstream': upstream,
              **{key: value.detach() for key, value in vars(cs).items()}})

    args.out.mkdir(parents=True)
    records = write_arrays(args.out/'arrays.npz', arrays)
    manifest = {'schema_version': 1, 'purpose': 'CPU DIAMOND existing-operator audit',
                'source': lock['source'], 'checkpoint_sha256': item['sha256'],
                'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version,
                'platform': platform.platform(), 'device': 'cpu', 'seed': 20261202,
                'cases': cases, 'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'archives': {'arrays.npz': records}, 'files_sha256': {}}
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    verify_directory(args.out)
    print(f'Exported {len(cases)} cases / {len(arrays)} arrays to {args.out}')


if __name__ == '__main__':
    main()
