"""CPU-only handwritten Needle frame/rollout correctness against pinned arrays."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle import nn
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights, validate_actions
from needle.models.diamond.sampling import EulerSampler, euler_step
from reference.fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[2]


def compare(actual, expected, *, atol=1e-5, rtol=1e-4):
    if actual.shape != expected.shape:
        return {'pass': False, 'shape': list(actual.shape), 'expected_shape': list(expected.shape)}
    delta = np.abs(actual.astype('float64')-expected.astype('float64'))
    bad = delta > atol+rtol*np.abs(expected)
    return {'pass': bool(np.isfinite(actual).all() and not bad.any()), 'max_abs': float(delta.max()),
            'outside_tolerance': int(bad.sum()), 'elements': int(delta.size), 'rtol': rtol, 'atol': atol}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, choices=[1, 2], default=1)
    parser.add_argument('--frames', type=int, choices=[1, 2, 3], default=3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    fixture_dir = ROOT/'docs/diamond/fixtures'
    manifest = verify_directory(fixture_dir)
    cfg = manifest['denoiser_config']
    device = ndl.cpu()
    if hasattr(device, 'enabled') and not device.enabled():
        parser.error('build the C++ CPU backend or use NEEDLE_BACKEND=np')
    print('Loading Needle DIAMOND checkpoint and preparing fixed CPU inputs...', flush=True)
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'], cfg['sigma_offset_noise']), device)
    cache = ROOT/'.reference/diamond/fixtures'
    load_weights(model, cache/'weights.needle.npz', cache/'manifest.json')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    sampler = EulerSampler(model)
    with np.load(fixture_dir/'inputs.npz', allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    with np.load(fixture_dir/f'expected.b{args.batch}.npz', allow_pickle=False) as archive:
        expected = {key: archive[key].copy() for key in archive.files}
    batch, frames = args.batch, args.frames
    history_np = values['history_uint8'][:batch].astype('float32')/255*2-1
    actions_np = validate_actions(values['actions'][:batch])
    next_np = validate_actions(values['next_actions'][:frames, :batch].T, history=frames).T.copy()
    tensors = {'history': ndl.Tensor(history_np, device=device, requires_grad=False),
               'actions': ndl.Tensor(actions_np, device=device, requires_grad=False),
               'next_actions': ndl.Tensor(next_np, device=device, requires_grad=False),
               'noises': ndl.Tensor(values['frame_noise'][:frames, :batch], device=device, requires_grad=False)}
    raw_outputs = []
    original = nn.Module.__call__
    def capture(module, *inputs, **kwargs):
        value = original(module, *inputs, **kwargs)
        if module is model.inner_model:
            raw_outputs.append(value)
        return value
    def forbidden(*unused):
        raise AssertionError('sampler/model attempted a device-to-host tensor read')
    print(f'Running {frames} frames x 3 Euler steps, batch={batch}, backend={BACKEND}...', flush=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(nn.Module, '__call__', capture))
        stack.enter_context(patch.object(ndl.Tensor, 'numpy', forbidden))
        if BACKEND == 'nd':
            stack.enter_context(patch.object(array_api.NDArray, 'numpy', forbidden))
        rollout = sampler.rollout(tensors['history'], tensors['actions'], tensors['next_actions'], tensors['noises'])
    arrays, checks = {}, {}
    arrays['sigmas'] = sampler.sigmas.numpy().copy()
    checks['sigma_schedule'] = {'pass': bool(np.array_equal(arrays['sigmas'], expected['sigmas']))}
    history_check = history_np.copy()
    action_check = actions_np.copy()
    structural_ok = True
    for frame_index, record in enumerate(rollout.frames):
        prefix = f'frame/{frame_index}'
        arrays[prefix+'/history'] = record.history.numpy().copy()
        arrays[prefix+'/actions'] = record.actions.numpy().copy()
        arrays[prefix+'/output'] = record.sample.frame.numpy().copy()
        arrays[prefix+'/trajectory'] = np.stack([x.numpy() for x in record.sample.trajectory])
        checks[prefix+'/output'] = compare(arrays[prefix+'/output'], expected[prefix+'/output'])
        checks[prefix+'/trajectory'] = compare(arrays[prefix+'/trajectory'], expected[prefix+'/trajectory'])
        action_check[:, -1] = next_np[frame_index]
        structural_ok &= np.array_equal(arrays[prefix+'/actions'], action_check)
        structural_ok &= np.array_equal(arrays[prefix+'/history'], history_check)
        structural_ok &= np.array_equal(arrays[prefix+'/trajectory'][0], values['frame_noise'][frame_index, :batch])
        for step, denoised in enumerate(record.sample.denoised):
            name = prefix+f'/step/{step}'
            arrays[name+'/denoised'] = denoised.numpy().copy()
            arrays[name+'/raw_model_output'] = raw_outputs[frame_index*3+step].numpy().copy()
            checks[name+'/denoised'] = compare(arrays[name+'/denoised'], expected[name+'/denoised'])
            checks[name+'/raw_model_output'] = compare(arrays[name+'/raw_model_output'], expected[name+'/raw_model_output'])
            # Isolate Euler arithmetic using identical reference state/prediction,
            # independently of any propagated quantization/history differences.
            state = ndl.Tensor(expected[prefix+'/trajectory'][step], device=device, requires_grad=False)
            prediction = ndl.Tensor(expected[name+'/denoised'], device=device, requires_grad=False)
            sigma, next_sigma = sampler._steps[step:step+2]
            isolated = euler_step(state, prediction, sigma, next_sigma).numpy()
            checks[name+'/isolated_euler'] = compare(isolated, expected[prefix+'/trajectory'][step+1])
        history_check = np.roll(history_check, -1, axis=1)
        history_check[:, -1] = arrays[prefix+'/output']
        action_check = np.roll(action_check, -1, axis=1)
    structural_ok &= np.array_equal(rollout.final_history.numpy(), history_check)
    structural_ok &= np.array_equal(rollout.final_actions.numpy(), action_check)
    structural_ok &= np.array_equal(tensors['history'].numpy(), history_np)
    structural_ok &= np.array_equal(tensors['actions'].numpy(), actions_np)
    arrays['final_history'] = rollout.final_history.numpy().copy()
    arrays['final_actions'] = rollout.final_actions.numpy().copy()
    retained = any(t.requires_grad or t.op is not None for record in rollout.frames
                   for t in (record.history, record.actions, *record.sample.trajectory, *record.sample.denoised))
    frame_errors = []
    for frame_index in range(frames):
        a = arrays[f'frame/{frame_index}/output']
        b = expected[f'frame/{frame_index}/output']
        ac = np.rint((a+1)/2*255).astype('int16')
        bc = np.rint((b+1)/2*255).astype('int16')
        frame_errors.append({'frame': frame_index, 'different_pixel_codes': int((ac != bc).sum()),
                             'max_bin_difference': int(np.abs(ac-bc).max()),
                             'float_exact': bool(np.array_equal(a, b))})
    report = {'purpose': 'CPU numerical frame/rollout validation, not a benchmark',
              'source': manifest['source'], 'checkpoint': manifest['checkpoint'],
              'backend': BACKEND, 'device': str(device), 'batch': batch, 'frames': frames,
              'steps_per_frame': 3, 'expected_denoiser_calls': frames*3,
              'actual_denoiser_calls': len(raw_outputs), 'host_readback_guard': 'passed',
              'history_action_noise_protocol_exact': bool(structural_ok), 'retained_autograd': retained,
              'frame_errors': frame_errors, 'checks': checks,
              'strict_reference_checks_pass': all(c['pass'] for c in checks.values()),
              'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((ROOT/'needle_implementation/python/needle/models/diamond').glob('*.py'))}}
    args.out.mkdir(parents=True)
    report['arrays'] = write_arrays(args.out/'arrays.npz', arrays)
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ['strict_reference_checks_pass', 'history_action_noise_protocol_exact',
                      'retained_autograd', 'frame_errors']}), flush=True)
    failed = {k:v for k,v in checks.items() if not v['pass']}
    print(f'Failed comparisons: {len(failed)}/{len(checks)}', flush=True)
    for key, value in list(failed.items())[:5]:
        print(key, json.dumps(value), flush=True)
    print(f'Full report: {args.out/"report.json"}',flush=True)
    if failed or not structural_ok or retained or len(raw_outputs) != frames*3:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
