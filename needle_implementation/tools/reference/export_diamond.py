"""CPU-only upstream DIAMOND oracle. Never imported by the Needle implementation.

Requires the separate reference environment. Exports NumPy archives consumable
without PyTorch. Upstream numerical code is imported unmodified from its pinned
checkout; actual sampler execution is checked against replay with saved noise.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import yaml

from fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_source(path, commit):
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'],
                                    cwd=path, text=True).strip()
    if actual != commit or dirty:
        raise ValueError('reference source must be the clean, pinned upstream commit')


def tensor_leaves(value, prefix='output'):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, (tuple, list)):
        for index, part in enumerate(value):
            yield from tensor_leaves(part, f'{prefix}/{index}')
    elif isinstance(value, dict):
        for key, part in value.items():
            yield from tensor_leaves(part, f'{prefix}/{key}')


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def export_weights(model, output):
    modules = dict(model.named_modules())
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    raw, mapped, table = {}, {}, []
    for name, tensor in model.state_dict().items():
        owner, field = name.rsplit('.', 1)
        module = modules[owner]
        value = array(tensor)
        target = value
        conversion = 'identity'
        if field == 'weight' and isinstance(module, torch.nn.Conv2d):
            target = value.transpose(2, 3, 1, 0).copy()
            conversion = 'OIHW -> HWIO; transpose(2,3,1,0)'
            np.testing.assert_array_equal(target.transpose(3, 2, 0, 1), value)
        elif field == 'weight' and isinstance(module, torch.nn.Linear):
            target = value.T.copy()
            conversion = 'out,in -> in,out; transpose(1,0)'
            np.testing.assert_array_equal(target.T, value)
        raw[name], mapped[name] = value, target
        table.append({'name': name, 'kind': 'parameter' if name in parameters else 'buffer',
                      'owner_type': type(module).__name__, 'dtype': str(value.dtype),
                      'reference_shape': list(value.shape), 'needle_shape': list(target.shape),
                      'conversion': conversion})
    if set(raw) != set(parameters) | set(buffers):
        raise ValueError('state_dict does not cover all parameters and buffers')
    archives = {'weights.reference.npz': write_arrays(output / 'weights.reference.npz', raw),
                'weights.needle.npz': write_arrays(output / 'weights.needle.npz', mapped)}
    return archives, table


def inputs_for(seed, num_actions, frames):
    rng = np.random.default_rng(seed)
    return {'history_uint8': rng.integers(0, 256, (2, 4, 3, 64, 64), dtype=np.uint8),
            'actions': rng.integers(0, num_actions, (2, 4), dtype=np.int64),
            'direct_noisy_frame': rng.standard_normal((2, 3, 64, 64), dtype=np.float32),
            'direct_sigma': np.asarray([5.0, 0.15], dtype=np.float32),
            'frame_noise': rng.standard_normal((frames, 2, 3, 64, 64), dtype=np.float32),
            'next_actions': rng.integers(0, num_actions, (frames, 2), dtype=np.int64)}


def replay(model, sampler, inputs, batch):
    """Save intermediate values using upstream denoiser methods and Euler order."""
    history = torch.from_numpy(inputs['history_uint8'][:batch].copy()).float().div(255).mul(2).sub(1)
    actions = torch.from_numpy(inputs['actions'][:batch].copy())
    direct_x = torch.from_numpy(inputs['direct_noisy_frame'][:batch].copy())
    direct_sigma = torch.from_numpy(inputs['direct_sigma'][:batch].copy())
    outputs = {'history_normalized': array(history), 'sigmas': array(sampler.sigmas)}
    flat = history.reshape(batch, 12, 64, 64)
    cs = model.compute_conditioners(direct_sigma)
    raw = model.compute_model_output(direct_x, flat, actions, cs)
    outputs['direct/raw_model_output'] = array(raw)
    outputs['direct/denoised'] = array(model.wrap_model_output(direct_x, raw, cs))
    actual = model.denoise(direct_x, direct_sigma, flat, actions)
    np.testing.assert_array_equal(outputs['direct/denoised'], array(actual))
    for key, value in vars(cs).items():
        outputs[f'direct/{key}'] = array(value)

    for frame in range(len(inputs['frame_noise'])):
        # Mirror WorldModelEnv.step: overwrite the latest action before sampling;
        # roll both histories afterwards and insert the new observation only.
        actions[:, -1] = torch.from_numpy(inputs['next_actions'][frame, :batch].copy())
        noise = torch.from_numpy(inputs['frame_noise'][frame, :batch].copy())
        outputs[f'frame/{frame}/history'] = array(history)
        outputs[f'frame/{frame}/actions'] = array(actions)
        flat = history.reshape(batch, 12, 64, 64)
        x = noise.clone()
        states = [x.clone()]
        for step, (sigma, next_sigma) in enumerate(zip(sampler.sigmas[:-1], sampler.sigmas[1:])):
            cs = model.compute_conditioners(sigma)
            raw = model.compute_model_output(x, flat, actions, cs)
            denoised = model.wrap_model_output(x, raw, cs)
            for key, value in vars(cs).items():
                outputs[f'frame/{frame}/step/{step}/{key}'] = array(value)
            outputs[f'frame/{frame}/step/{step}/raw_model_output'] = array(raw)
            outputs[f'frame/{frame}/step/{step}/denoised'] = array(denoised)
            d = (x - denoised) / sigma
            x = x + d * (next_sigma - sigma)
            states.append(x.clone())
        # The actual upstream sampler must reproduce the saved-noise replay.
        def saved_noise(*shape, **kwargs):
            if shape != (batch, 3, 64, 64) or kwargs.get('device') != model.device:
                raise ValueError(f'unexpected random draw: {shape}, {kwargs}')
            return noise.clone()
        with patch.object(torch, 'randn', side_effect=saved_noise) as draw:
            native, native_states = sampler.sample(history, actions)
        if draw.call_count != 1:
            raise ValueError('expected exactly one initial-noise draw with zero churn')
        torch.testing.assert_close(native, x, rtol=0, atol=0)
        for a, b in zip(native_states, states):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        outputs[f'frame/{frame}/trajectory'] = array(torch.stack(native_states))
        outputs[f'frame/{frame}/output'] = array(native)
        history = history.roll(-1, dims=1)
        actions = actions.roll(-1, dims=1)
        history[:, -1] = native
    return outputs


def capture_inventory(model, sampler, inputs):
    """Observe module calls and ATen operations in one real denoiser call."""
    from torch.utils._python_dispatch import TorchDispatchMode

    counts, examples, modules, blocks = Counter(), {}, {}, {}
    hooks = []
    selected = {'FourierFeatures', 'AdaGroupNorm', 'GroupNorm', 'SelfAttention2d',
                'ResBlock', 'Downsample', 'Upsample', 'InnerModel'}
    for name, module in model.named_modules():
        if not name:
            continue
        def hook(mod, args, value, name=name):
            entry = modules.setdefault(name, {'type': type(mod).__name__, 'calls': 0,
                                              'outputs': []})
            entry['calls'] += 1
            leaves = list(tensor_leaves(value))
            if not entry['outputs']:
                entry['outputs'] = [{'name': key, 'shape': list(t.shape), 'dtype': str(t.dtype)}
                                    for key, t in leaves]
            if type(mod).__name__ in selected:
                for key, tensor in leaves:
                    blocks[f'{name}/{key}'] = tensor
        hooks.append(module.register_forward_hook(hook))

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            key = str(func)
            counts[key] += 1
            examples.setdefault(key, [list(t.shape) for _, t in tensor_leaves(args, 'args')])
            return func(*args, **(kwargs or {}))

    history = torch.from_numpy(inputs['history_uint8'][:1].copy()).float().div(255).mul(2).sub(1)
    try:
        with Observe():
            result = model.denoise(torch.from_numpy(inputs['direct_noisy_frame'][:1].copy()),
                                   torch.from_numpy(inputs['direct_sigma'][:1].copy()),
                                   history.reshape(1, 12, 64, 64),
                                   torch.from_numpy(inputs['actions'][:1].copy()))
    finally:
        for hook in hooks:
            hook.remove()
    # Convert only after leaving dispatch mode, keeping export operations out
    # of the observed model-operation inventory.
    blocks = {key: array(value) for key, value in blocks.items()}
    blocks['denoised'] = array(result)
    direct_operations = {key: {'calls': count, 'example_input_shapes': examples[key]}
                         for key, count in sorted(counts.items())}
    counts.clear()
    examples.clear()
    history_actions = torch.from_numpy(inputs['actions'][:1].copy())
    history_actions[:, -1] = torch.from_numpy(inputs['next_actions'][0, :1].copy())
    noise = torch.from_numpy(inputs['frame_noise'][0, :1].copy())
    # Replay saved noise in the unmodified sampler; only its RNG source is supplied.
    with patch.object(torch, 'randn', return_value=noise), Observe():
        sampler.sample(history, history_actions)
    frame_operations = {key: {'calls': count, 'example_input_shapes': examples[key]}
                        for key, count in sorted(counts.items())}
    return {'modules': modules, 'aten_operations': direct_operations,
            'frame_aten_operations': frame_operations}, blocks


def write_inventory(path, inventory, weights):
    lines = ['# DIAMOND executed-path inventory', '',
             'Generated from the pinned, unmodified upstream Breakout denoiser on CPU.',
             'Module hooks and ATen dispatch observe one batch-1 denoiser call.',
             'Training, preprocessing, reward/end, and policy paths are outside this trace.', '',
             '## Executed module types', '', '| Type | Instances called | Total calls |',
             '| --- | ---: | ---: |']
    counts = Counter(m['type'] for m in inventory['modules'].values())
    for kind, count in sorted(counts.items()):
        calls = sum(m['calls'] for m in inventory['modules'].values() if m['type'] == kind)
        lines.append(f'| {kind} | {count} | {calls} |')
    lines += ['', '## Executed tensor operations', '',
              'These include functional calls missed by module hooks. View/copy/allocation',
              'operations are included; not every ATen op requires a distinct Needle kernel.', '',
              '| ATen operation | Calls | Example input shapes |', '| --- | ---: | --- |']
    for op, details in inventory['aten_operations'].items():
        lines.append(f"| `{op}` | {details['calls']} | `{details['example_input_shapes']}` |")
    lines += ['', '## Full three-step sampler tensor operations', '',
              'Recorded separately with the first saved frame-noise array supplied.',
              'Module hooks have been removed. RNG generation is intentionally excluded.', '',
              '| ATen operation | Calls | Example input shapes |', '| --- | ---: | --- |']
    for op, details in inventory['frame_aten_operations'].items():
        lines.append(f"| `{op}` | {details['calls']} | `{details['example_input_shapes']}` |")
    lines += ['', '## Checkpoint parameter and buffer mapping', '',
              'Names are relative to `denoiser.`. The full agent checkpoint is filtered',
              'to that prefix and loaded with strict key/shape checking.', '',
              '| Name | Kind | Reference shape | Needle shape | Conversion |',
              '| --- | --- | --- | --- | --- |']
    for w in weights:
        lines.append(f"| `{w['name']}` | {w['kind']} | `{w['reference_shape']}` | "
                     f"`{w['needle_shape']}` | {w['conversion']} |")
    path.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / '.reference/diamond/upstream')
    parser.add_argument('--out', type=Path, default=ROOT / '.reference/diamond/fixtures')
    parser.add_argument('--inputs', type=Path, help='Replay existing inputs.npz instead of drawing inputs')
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--frames', type=int, default=3)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error('--frames must be positive')
    if args.out.exists():
        parser.error('--out must be a new directory (preserves existing fixture evidence)')
    source = args.source.resolve()
    lock_path = ROOT / 'docs/diamond/reference.lock.json'
    lock = json.loads(lock_path.read_text())
    checked_source(source, lock['source']['commit'])
    cache = ROOT / '.reference/diamond'
    # Reuse the standard-library artifact verifier before deserialization.
    sys.path.insert(0, str(ROOT / 'needle_implementation/tools'))
    from diamond_reference import verify
    for item in lock['artifacts']:
        verify(cache / item['cache_path'], item)
    sys.path.insert(0, str(source / 'src'))
    global torch
    import torch
    from models.diffusion import Denoiser, DenoiserConfig, InnerModelConfig
    from models.diffusion import DiffusionSampler, DiffusionSamplerConfig

    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.26.0':
        raise ValueError('use pinned reference environment: torch 2.4.1, numpy 1.26.0')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(cache / 'checkpoints/Breakout.pt', map_location='cpu', weights_only=True)
    weights = {key.removeprefix('denoiser.'): value for key, value in checkpoint.items()
               if key.startswith('denoiser.')}
    num_actions = weights['inner_model.act_emb.0.weight'].shape[0]
    if num_actions != lock['execution']['num_actions_expected']:
        raise ValueError('checkpoint action embedding does not match reference lock')
    cfg = yaml.safe_load((cache / 'config/agent.yaml').read_text())['denoiser']
    cfg.pop('_target_')
    inner = cfg.pop('inner_model')
    inner.pop('_target_')
    model = Denoiser(DenoiserConfig(inner_model=InnerModelConfig(num_actions=num_actions, **inner),
                                   **cfg)).cpu().float().eval()
    model.load_state_dict(weights, strict=True)
    scfg = yaml.safe_load((cache / 'config/trainer.yaml').read_text())['world_model_env']['diffusion_sampler']
    scfg.pop('_target_')
    scfg['s_tmax'] = float('inf')
    # PyYAML treats upstream's unadorned 2e-3 as a string; Hydra casts it.
    for key in ('sigma_min', 'sigma_max', 's_churn', 's_tmin', 's_noise'):
        scfg[key] = float(scfg[key])
    sampler = DiffusionSampler(model, DiffusionSamplerConfig(**scfg))
    if sampler.cfg.s_churn != 0 or sampler.cfg.order != 1:
        raise ValueError('fixture replay requires first-order, zero-churn sampler')
    if args.inputs:
        with np.load(args.inputs, allow_pickle=False) as saved:
            inputs = {key: saved[key].copy() for key in saved.files}
    else:
        inputs = inputs_for(args.seed, num_actions, args.frames)
    args.out.mkdir(parents=True)
    print('Exporting checkpoint arrays...', flush=True)
    archives, mapping = export_weights(model, args.out)
    archives['inputs.npz'] = write_arrays(args.out / 'inputs.npz', inputs)
    with torch.inference_mode():
        print('Capturing module/operation inventory...', flush=True)
        inventory, blocks = capture_inventory(model, sampler, inputs)
        archives['blocks.b1.npz'] = write_arrays(args.out / 'blocks.b1.npz', blocks)
        results = {}
        for batch in (1, 2):
            print(f'Running batch {batch}: direct call and {len(inputs["frame_noise"])} frames...', flush=True)
            results[batch] = replay(model, sampler, inputs, batch)
            archives[f'expected.b{batch}.npz'] = write_arrays(
                args.out / f'expected.b{batch}.npz', results[batch])
        # Exact repeatability on the same device, inputs, and thread settings.
        print('Replaying batch 2 to check exact reproducibility...', flush=True)
        repeated = replay(model, sampler, inputs, 2)
        for key, value in results[2].items():
            np.testing.assert_array_equal(value, repeated[key], err_msg=key)
    cross_batch = {}
    for name in ('direct/raw_model_output', 'direct/denoised',
                 *(f'frame/{i}/output' for i in range(len(inputs['frame_noise'])))):
        first, batched = results[1][name], results[2][name][:1]
        cross_batch[name] = {'max_abs_difference': float(np.max(np.abs(first - batched))),
                             'different_elements': int(np.count_nonzero(first != batched))}
    (args.out / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    (args.out / 'weight_mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')
    write_inventory(args.out / 'inventory.md', inventory, mapping)
    packages = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
    (args.out / 'requirements.resolved.txt').write_text('\n'.join(packages) + '\n')
    files = ['inventory.json', 'weight_mapping.json', 'inventory.md', 'requirements.resolved.txt']
    metadata = {
        'schema_version': 1, 'purpose': 'CPU numerical oracle, not a performance benchmark',
        'source': lock['source'], 'checkpoint': lock['checkpoint'],
        'reference_lock_sha256': sha256(lock_path),
        'checkpoint_sha256': sha256(cache / 'checkpoints/Breakout.pt'),
        'exporter_sha256': sha256(Path(__file__)),
        'fixture_io_sha256': sha256(Path(__file__).with_name('fixture_io.py')),
        'input_archive_replayed': str(args.inputs) if args.inputs else None,
        'command': sys.argv, 'python': sys.version, 'platform': platform.platform(),
        'machine': platform.machine(), 'device': 'cpu', 'torch': torch.__version__,
        'numpy': np.__version__, 'threads': 1, 'deterministic_algorithms': True,
        'autocast': False, 'dtype': 'float32', 'num_actions_verified': num_actions,
        'parameters': len(dict(model.named_parameters())), 'buffers': len(dict(model.named_buffers())),
        'denoiser_config': asdict(model.cfg), 'sampler_config': {
            **asdict(sampler.cfg), 's_tmax': 'inf'},
        'seed': args.seed, 'frames': len(inputs['frame_noise']), 'input_origin': 'synthetic',
        'history_update': 'WorldModelEnv.step action replacement, then post-frame roll and observation insertion',
        'checks': {'strict_checkpoint_load': True, 'weight_layout_roundtrip': True,
                   'native_sampler_equals_replay_exact': True, 'batch2_repeat_exact': True,
                   'needle_parity': False, 'cuda': False},
        'tolerances': {'same_environment_repeat': {'rtol': 0, 'atol': 0},
                       'initial_needle_float32_blocks': {'rtol': 0.0001, 'atol': 0.00001},
                       'note': 'Needle tolerances are initial targets, not verified results. Quantization can amplify boundary differences; inspect raw outputs first.'},
        'batch1_vs_batch2_first_row': cross_batch,
        'archives': archives, 'files_sha256': {name: sha256(args.out / name) for name in files}}
    (args.out / 'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    verify_directory(args.out)
    print(f'Export complete and verified: {args.out}', flush=True)


if __name__ == '__main__':
    main()
