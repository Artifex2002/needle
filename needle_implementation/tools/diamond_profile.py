"""CPU primitive/cProfile diagnostics on the pinned Needle DIAMOND denoiser.

Profiled timings are diagnostic, not throughput comparisons. Unprofiled passes
and output identity checks are recorded separately. No external ML framework.
"""
import argparse
from contextlib import ExitStack
import cProfile
import hashlib
import inspect
import json
from pathlib import Path
import platform
import pstats
import statistics
import time
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights
from needle.runtime.device import inference_mode
from reference.fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.out.exists() or args.repeats < 1:
        parser.error('use a new output directory and positive repeats')
    if BACKEND != 'nd' or not ndl.cpu().enabled():
        parser.error('this diagnostic requires the compiled own C++ CPU backend')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    cfg = baseline['denoiser_config']
    device = ndl.cpu()
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'],
                                    cfg['sigma_offset_noise']), device)
    cache = ROOT/'.reference/diamond/fixtures'
    weights = verify_directory(cache)
    load_weights(model, cache/'weights.needle.npz', cache/'manifest.json')
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    with np.load(ROOT/'docs/diamond/fixtures/inputs.npz') as archive:
        inputs = {key: archive[key].copy() for key in archive.files}
    def forbidden(*unused):
        raise AssertionError('host tensor read inside profiled forward')
    results, arrays = {}, {}
    for batch in (1, 2):
        def tensor(value):
            return ndl.Tensor(value, device=device, requires_grad=False)
        noisy = tensor(inputs['direct_noisy_frame'][:batch])
        history = tensor((inputs['history_uint8'][:batch].astype('float32')/255*2-1).reshape(batch, 12, 64, 64))
        actions = tensor(inputs['actions'][:batch].astype('float32'))
        sigma = tensor(inputs['direct_sigma'][:batch])
        def run():
            with inference_mode(), patch.object(ndl.Tensor, 'numpy', forbidden), patch.object(array_api.NDArray, 'numpy', forbidden):
                return model.denoise(noisy, sigma, history, actions)
        print(f'Profiling CPU batch {batch}: warmup, unprofiled repeats, primitive trace, cProfile', flush=True)
        expected = run().numpy().copy()
        durations = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            output = run()
            durations.append(time.perf_counter()-start)
            np.testing.assert_array_equal(output.numpy(), expected)
        primitives, layouts = {}, {}
        def wrapped(name, original):
            def call(*values, **kwargs):
                start = time.perf_counter()
                result = original(*values, **kwargs)
                elapsed = time.perf_counter()-start
                record = primitives.setdefault(name, dict(calls=0, seconds=0.0))
                record['calls'] += 1
                record['seconds'] += elapsed
                if name in ('matmul', 'matmul_tiled'):
                    key = json.dumps(dict(primitive=name, m=values[3], n=values[4], p=values[5]), sort_keys=True)
                elif name == 'compact':
                    key = json.dumps(dict(primitive=name, shape=list(values[2]), strides=list(values[3])), sort_keys=True)
                else:
                    key = None
                if key is not None:
                    group = layouts.setdefault(key, dict(calls=0, seconds=0.0))
                    group['calls'] += 1
                    group['seconds'] += elapsed
                return result
            return call
        with ExitStack() as stack:
            for name, fn in vars(device.mod).items():
                if inspect.isbuiltin(fn):
                    stack.enter_context(patch.object(device.mod, name, wrapped(name, fn)))
            start = time.perf_counter()
            output = run()
            profiled_wall = time.perf_counter()-start
        np.testing.assert_array_equal(output.numpy(), expected)
        profiler = cProfile.Profile()
        profiler.enable()
        output = run()
        profiler.disable()
        np.testing.assert_array_equal(output.numpy(), expected)
        stats = pstats.Stats(profiler)
        functions = [dict(file=file, line=line, function=name, primitive_calls=cc, calls=nc,
                          self_seconds=tt, cumulative_seconds=ct)
                     for (file, line, name), (cc, nc, tt, ct, callers) in stats.stats.items()]
        functions.sort(key=lambda value: value['self_seconds'], reverse=True)
        result = dict(unprofiled_seconds=durations, unprofiled_median=statistics.median(durations),
            primitive_profile_wall=profiled_wall, primitives=primitives,
            layouts=[dict(**json.loads(key), **value) for key, value in
                     sorted(layouts.items(), key=lambda item: item[1]['seconds'], reverse=True)],
            cprofile_top_self=functions[:30], cprofile_total_seconds=stats.total_tt,
            profiled_outputs_identical=True, host_readback_guard='passed')
        results[str(batch)] = result
        arrays[f'batch{batch}/output'] = expected
        print(json.dumps(dict(batch=batch, unprofiled_median=result['unprofiled_median'],
            top_primitives=sorted(primitives.items(), key=lambda pair: pair[1]['seconds'], reverse=True)[:6])), flush=True)
    paths = [Path(__file__)]+list((ROOT/'needle_implementation/python/needle').rglob('*.py'))
    paths += list((ROOT/'needle_implementation/src').glob('ndarray_backend_cpu.cc'))
    binaries = list((ROOT/'needle_implementation/python/needle/backend_ndarray').glob('ndarray_backend_cpu*.so'))
    args.out.mkdir(parents=True)
    report = dict(purpose='CPU diagnostic profile; not a throughput or speedup claim',
        source=baseline['source'], checkpoint_sha256=weights['checkpoint_sha256'], numpy=np.__version__,
        platform=platform.platform(), batches=results,
        sources_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
        binaries_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries},
        archives={'arrays.npz': write_arrays(args.out/'arrays.npz', arrays)})
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
