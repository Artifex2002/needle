"""CPU-only DIAMOND block precision oracles and actual high-resolution norm probe."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from export_diamond import checked_source
from fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[3]


def tensor_leaves(value, prefix='output'):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensor_leaves(item, f'{prefix}/{index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'.reference/diamond/a2-reference')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned reference environment')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    source = ROOT/'.reference/diamond/upstream'
    checked_source(source, baseline['source']['commit'])
    sys.path.insert(0, str(source/'src'))
    sys.path.insert(0, str(ROOT/'needle_implementation/tools'))
    from models.diffusion import Denoiser, DenoiserConfig, InnerModelConfig
    from diamond_reference import verify
    lock = json.loads((ROOT/'docs/diamond/reference.lock.json').read_text())
    item = next(a for a in lock['artifacts'] if a['cache_path'].endswith('Breakout.pt'))
    checkpoint = ROOT/'.reference/diamond'/item['cache_path']
    verify(checkpoint, item)
    cfg = baseline['denoiser_config']
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'],
                                    cfg['sigma_offset_noise'])).cpu().float().eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('denoiser.'): v for k, v in state.items()
                           if k.startswith('denoiser.')}, strict=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(ROOT/'.reference/diamond/fixtures/blocks.b1.npz', allow_pickle=False) as archive:
        original_blocks = {name: archive[name].copy() for name in archive.files}
    names = {name.split('/output', 1)[0] for name in original_blocks if name != 'denoised'}
    with np.load(ROOT/'docs/diamond/fixtures/inputs.npz', allow_pickle=False) as archive:
        noisy = torch.tensor(archive['direct_noisy_frame'][:1])
        sigma = torch.tensor(archive['direct_sigma'][:1])
        obs = torch.tensor(archive['history_uint8'][:1]).float().div(255).mul(2).sub(1).reshape(1, 12, 64, 64)
        acts = torch.tensor(archive['actions'][:1])
    probe, outputs = {}, {}
    for phase in ('float32', 'float64'):
        if phase == 'float64':
            model.double()
        dtype = torch.float64 if phase == 'float64' else torch.float32
        trace, hooks = {}, []
        for name, module in model.named_modules():
            if name in names:
                def capture(mod, inputs, output, name=name):
                    for key, tensor in tensor_leaves(output):
                        trace[f'{name}/{key}'] = tensor.numpy().copy()
                    if phase == 'float32' and name == 'inner_model.unet.d_blocks.0.resblocks.0.norm1':
                        x, cond = inputs
                        probe.update(x=x.numpy().copy(), cond=cond.numpy().copy(),
                                     output=output.numpy().copy(),
                                     normalized=torch.nn.functional.group_norm(x, 2, eps=1e-5).numpy().copy())
                        grouped = x.double().reshape(1, 2, -1)
                        probe['mean64'] = grouped.mean(-1).numpy()
                        probe['variance64'] = grouped.var(-1, unbiased=False).numpy()
                        for key, tensor in mod.state_dict().items():
                            probe[key] = tensor.numpy().copy()
                hooks.append(module.register_forward_hook(capture))
        print(f'Running original DIAMOND {phase} CPU block oracle...', flush=True)
        with torch.inference_mode():
            trace['denoised'] = model.denoise(noisy.to(dtype), sigma.to(dtype), obs.to(dtype), acts).numpy().copy()
        for hook in hooks:
            hook.remove()
        outputs[phase] = trace
    for name in original_blocks:
        np.testing.assert_array_equal(outputs['float32'][name], original_blocks[name], err_msg=name)
    comparisons = {}
    for name, a in outputs['float32'].items():
        if name == 'denoised':
            continue
        b = outputs['float64'][name]
        diff = np.abs(a.astype('float64')-b)
        comparisons[name] = {'max_abs': float(diff.max()),
                             'outside_initial_tolerance': int((diff > 1e-5+1e-4*np.abs(b)).sum()),
                             'required_atol_at_rtol_1e4': float(np.maximum(diff-1e-4*np.abs(b), 0).max())}
    args.out.mkdir(parents=True)
    archives = {'blocks.float32.b1.npz': write_arrays(args.out/'blocks.float32.b1.npz', outputs['float32']),
                'blocks.float64.b1.npz': write_arrays(args.out/'blocks.float64.b1.npz', outputs['float64']),
                'normalization.npz': write_arrays(args.out/'normalization.npz', probe)}
    report = {'schema_version': 1, 'source': baseline['source'], 'checkpoint_sha256': item['sha256'],
              'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version, 'device': 'cpu',
              'input_rule': 'identical float32-prepared inputs and saved float32 weights promoted to float64',
              'original_float32_fixture_reproduced_exactly': True,
              'float32_vs_float64': comparisons,
              'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'archives': archives, 'files_sha256': {}}
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    verify_directory(args.out)
    failures = {k: v for k, v in comparisons.items() if v['outside_initial_tolerance']}
    print(f'Reference float32 vs float64 exceeds initial per-block tolerance in {len(failures)} blocks.', flush=True)
    print(f'Saved precision oracles and same-input normalization probe: {args.out}', flush=True)


if __name__ == '__main__':
    main()
