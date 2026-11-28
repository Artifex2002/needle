"""Compare the Needle DIAMOND denoiser with pinned plain-array CPU fixtures.

No PyTorch is imported. Run from the repository root with NEEDLE_BACKEND=np/nd
and PYTHONPATH=needle_implementation/python. This is correctness instrumentation,
not a performance benchmark. CUDA execution is intentionally unavailable here.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle import nn
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import (Denoiser, DenoiserConfig, InnerModelConfig,
                                   load_weights, named_modules, named_tensors, validate_actions)
from needle.runtime.device import inference_mode
from reference.fixture_io import verify_arrays, verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[2]


def leaves(value, prefix='output'):
    if isinstance(value, ndl.Tensor):
        yield prefix, value
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from leaves(item, f'{prefix}/{index}')


def comparison(actual, expected, rtol, atol):
    if actual.shape != expected.shape:
        return {'pass': False, 'shape': list(actual.shape), 'expected_shape': list(expected.shape)}
    diff = np.abs(actual.astype('float64')-expected.astype('float64'))
    bad = diff > atol+rtol*np.abs(expected)
    return {'pass': bool(np.isfinite(actual).all() and not bad.any()),
            'max_abs': float(diff.max()), 'outside_tolerance': int(bad.sum()),
            'elements': int(diff.size), 'rtol': rtol, 'atol': atol}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cpu_numpy'], default='cpu')
    parser.add_argument('--batch', type=int, choices=[1, 2], default=1)
    parser.add_argument('--precision-manifest', type=Path, default=ROOT/'.reference/diamond/a2-reference/manifest.json')
    parser.add_argument('--blocks', action='store_true', help='Compare all saved batch-1 block outputs')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=ROOT/'.reference/diamond/fixtures/weights.needle.npz')
    parser.add_argument('--weight-manifest', type=Path, default=ROOT/'.reference/diamond/fixtures/manifest.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    if args.blocks and args.batch != 1:
        parser.error('saved per-block fixtures are batch 1 only')
    if BACKEND == 'np' and args.device != 'cpu':
        parser.error('NumPy backend uses its cpu device')
    device = ndl.cpu_numpy() if args.device == 'cpu_numpy' else ndl.cpu()
    if hasattr(device, 'enabled') and not device.enabled():
        parser.error('requested CPU backend is not built')
    fixture_dir = ROOT/'docs/diamond/fixtures'
    baseline = verify_directory(fixture_dir)
    cfg = baseline['denoiser_config']
    config = DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'], cfg['sigma_offset_noise'])
    print('Constructing Needle denoiser and loading all checkpoint arrays...', flush=True)
    model = Denoiser(config, device=device)
    load_weights(model, args.weights, args.weight_manifest)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    with np.load(fixture_dir/'inputs.npz', allow_pickle=False) as archive:
        values = {name: archive[name].copy() for name in archive.files}
    batch = args.batch
    history = values['history_uint8'][:batch].astype('float32')/255*2-1
    actions = validate_actions(values['actions'][:batch], config.inner_model.num_actions,
                               config.inner_model.num_steps_conditioning)
    history = ndl.Tensor(history.reshape(batch, 12, 64, 64), device=device, requires_grad=False)
    actions = ndl.Tensor(actions, device=device, requires_grad=False)
    noisy = ndl.Tensor(values['direct_noisy_frame'][:batch], device=device, requires_grad=False)
    sigma = ndl.Tensor(values['direct_sigma'][:batch], device=device, requires_grad=False)
    expected_blocks, precision_blocks, reference_errors = {}, {}, {}
    if args.blocks:
        full = json.loads(args.weight_manifest.read_text())
        path = args.weight_manifest.parent/'blocks.b1.npz'
        verify_arrays(path, full['archives']['blocks.b1.npz'])
        with np.load(path, allow_pickle=False) as archive:
            expected_blocks = {name: archive[name].copy() for name in archive.files}
        precision = verify_directory(args.precision_manifest.parent)
        if (precision['source'] != baseline['source']
                or precision['checkpoint_sha256'] != baseline['checkpoint_sha256']):
            raise ValueError('precision oracle source/checkpoint differs')
        with np.load(args.precision_manifest.parent/'blocks.float64.b1.npz', allow_pickle=False) as archive:
            precision_blocks = {name: archive[name].copy() for name in archive.files}
        with np.load(args.precision_manifest.parent/'blocks.float32.b1.npz', allow_pickle=False) as archive:
            for name, expected in expected_blocks.items():
                np.testing.assert_array_equal(archive[name], expected, err_msg=name)
        reference_errors = precision['float32_vs_float64']
    expected_names = {name.split('/output', 1)[0] for name in expected_blocks if name != 'denoised'}
    names = {id(module): name for name, module in named_modules(model)}
    captured = {}
    original = nn.Module.__call__

    def observed(module, *inputs, **kwargs):
        output = original(module, *inputs, **kwargs)
        name = names.get(id(module))
        if name in expected_names or name == 'inner_model':
            for key, tensor in leaves(output):
                captured[f'{name}/{key}'] = tensor
        return output

    def forbid_host_read(*unused):
        raise AssertionError('model forward attempted a tensor-to-host readback')

    print(f'Running full CPU denoiser, batch={batch}, block trace={args.blocks}...', flush=True)
    with ExitStack() as stack:
        stack.enter_context(inference_mode())
        stack.enter_context(patch.object(nn.Module, '__call__', observed))
        stack.enter_context(patch.object(ndl.Tensor, 'numpy', forbid_host_read))
        if BACKEND == 'nd':
            stack.enter_context(patch.object(array_api.NDArray, 'numpy', forbid_host_read))
        output = model.denoise(noisy, sigma, history, actions)
    captured['denoised'] = output
    arrays = {name: tensor.numpy().copy() for name, tensor in captured.items()}
    with np.load(fixture_dir/f'expected.b{batch}.npz', allow_pickle=False) as archive:
        raw_expected = archive['direct/raw_model_output'].copy()
        quantized_expected = archive['direct/denoised'].copy()
    checks = {'raw_model_output': comparison(arrays['inner_model/output'], raw_expected, 1e-4, 1e-5)}
    for name, expected in expected_blocks.items():
        if name == 'denoised':
            continue
        if name not in arrays:
            checks[name] = {'pass': False, 'missing': True}
        else:
            checks[name] = comparison(arrays[name], expected, 1e-4, 1e-5)
    precision_checks = {}
    for name, expected in precision_blocks.items():
        if name == 'denoised':
            continue
        # Independent reference self-error calibrates deep float32 block traces.
        # The final raw-output gate against the original FP32 fixture is unchanged.
        budget = 1e-5+reference_errors[name]['max_abs']
        precision_checks[name] = comparison(arrays[name], expected, 1e-4, budget)
        precision_checks[name]['reference_fp32_self_error'] = reference_errors[name]['max_abs']
    codes = np.rint((arrays['denoised']+1)/2*255).astype('int16')
    expected_codes = np.rint((quantized_expected+1)/2*255).astype('int16')
    code_delta = np.abs(codes-expected_codes)
    minimal_graph_match = None
    if batch == 1:
        from needle.models.diamond.adapter import DiamondDenoiserModel
        from needle.runtime import InputPart, Request, SerialExecutor

        adapter = DiamondDenoiserModel(model)
        request = Request(adapter.model_id, {
            'noisy': InputPart('array', values['direct_noisy_frame'][0]),
            'history': InputPart('array', values['history_uint8'][0].astype('float32')/255*2-1),
            'actions': InputPart('array', values['actions'][0]),
            'sigma': InputPart('scalar', values['direct_sigma'][0]),
        })
        executor = SerialExecutor(adapter)
        print('Checking the minimal one-node graph against standalone execution...', flush=True)
        graph_output = executor.run(request)
        minimal_graph_match = bool(np.array_equal(graph_output.numpy(), arrays['denoised']))
        if executor.store.build_counts['denoiser'] != 1:
            raise AssertionError('component weights were not shared')
    report = {'purpose': 'CPU numerical parity; no performance claim',
              'source': baseline['source'], 'checkpoint': baseline['checkpoint'],
              'backend': BACKEND, 'device': str(device), 'batch': batch,
              'weight_tensors': len(named_tensors(model)), 'parameters': len(model.parameters()),
              'forward_host_readback_guard': 'passed',
              'minimal_graph_matches_standalone': minimal_graph_match,
              'normalization_source_sha256': hashlib.sha256((ROOT/'needle_implementation/python/needle/nn/nn_normalization.py').read_bytes()).hexdigest(),
              'retained_autograd': any(t.op is not None or t.requires_grad for t in captured.values()),
              'checks': checks, 'initial_strict_trace_pass': all(c['pass'] for c in checks.values()),
              'block_precision_checks': precision_checks,
              'block_gate_method': 'FP64 oracle; atol=1e-5+reference FP32 max self-error per block; rtol=1e-4',
              'all_checks_pass': checks['raw_model_output']['pass'] and all(c['pass'] for c in precision_checks.values()),
              'quantized_exact': bool(np.array_equal(arrays['denoised'], quantized_expected)),
              'quantized_different_pixels': int((code_delta != 0).sum()),
              'max_quantized_bin_difference': int(code_delta.max()),
              'model_sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in sorted((ROOT/'needle_implementation/python/needle/models/diamond').glob('*.py'))}}
    args.out.mkdir(parents=True)
    records = write_arrays(args.out/'arrays.npz', arrays)
    report['arrays'] = records
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ['all_checks_pass', 'quantized_exact',
          'quantized_different_pixels', 'max_quantized_bin_difference', 'retained_autograd']}), flush=True)
    failed = {key: value for key, value in precision_checks.items() if not value['pass']}
    if not checks['raw_model_output']['pass']:
        failed['raw_model_output'] = checks['raw_model_output']
    print(f"Initial strict FP32 trace failures (diagnostic): {sum(not c['pass'] for c in checks.values())}", flush=True)
    print(f"Failed comparisons: {len(failed)} / {len(checks)}", flush=True)
    for name, value in list(failed.items())[:5]:
        print(name, json.dumps(value), flush=True)
    print(f'Full report: {args.out / "report.json"}', flush=True)
    if failed or report['retained_autograd'] or minimal_graph_match is False:
        sys.exit(1)


if __name__ == '__main__':
    main()
