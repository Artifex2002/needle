"""Reproducible device-specific Stage 8 campaign on the pinned real DIAMOND checkpoint.

Correctness instrumentation only. Durations in the validation report are not
throughput/latency benchmark results. No reference framework is imported here.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle.backend_selection import BACKEND
from needle.harness.diamond import diamond_spec
from needle.harness.validation import CHECKS, ValidationConfig, validate
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights
from reference.fixture_io import array_record, verify_directory

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    cfg = baseline['denoiser_config']
    if args.device == 'cuda' and (BACKEND != 'nd' or not ndl.cuda().enabled()):
        raise RuntimeError('CUDA explicitly requested but compiled backend is unavailable')
    device = ndl.cuda() if args.device == 'cuda' else ndl.cpu()
    if hasattr(device, 'enabled') and not device.enabled():
        parser.error('build the native CPU backend or use NEEDLE_BACKEND=np')
    module = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'],
                                    cfg['sigma_offset_noise']), device)
    cache = ROOT/'.reference/diamond/fixtures'
    weights = verify_directory(cache)
    load_weights(module, cache/'weights.needle.npz', cache/'manifest.json')
    spec = diamond_spec(module, max_frames=3, max_denoise_steps=3, default_frames=2)
    config = ValidationConfig(n_requests=4, max_active=2, seed=args.seed, permutations=1,
        require_batching=True, loop_limit_choices={'rollout': [1, 2, 3], 'denoise': [1, 2, 3]},
        memory_waves=2, memory_wave_size=3)
    requests, calls = {}, {'forwards': 0, 'rows': 0, 'maximum_batch': 0}
    original_make = spec.make_request
    def recorded_request(index, limits):
        request = original_make(index, limits)
        record = dict(request_id=request.request_id, index=index, limits=dict(limits),
                      inputs={name: array_record(part.payload) for name, part in request.inputs.items()})
        key = json.dumps([index, sorted(limits.items())])
        if key in requests and requests[key] != record:
            raise AssertionError('same request index and limits produced different input arrays')
        requests[key] = record
        return request
    spec.make_request = recorded_request
    original_denoise = module.denoise
    def counted_denoise(noisy, *inputs):
        calls['forwards'] += 1
        calls['rows'] += noisy.shape[0]
        calls['maximum_batch'] = max(calls['maximum_batch'], noisy.shape[0])
        return original_denoise(noisy, *inputs)
    module.denoise = counted_denoise
    args.out.mkdir(parents=True)
    records = []
    def wrapped_check(name, fn):
        def run(context, mode):
            print(f'Running {name}[{mode}]...', flush=True)
            try:
                detail = fn(context, mode)
            except Exception as error:
                print(f'FAILED {name}[{mode}]: {error}', flush=True)
                records.append(dict(check=name, mode=mode, passed=False, detail=str(error)))
                raise
            print(f'Passed {name}[{mode}]: {detail}', flush=True)
            records.append(dict(check=name, mode=mode, passed=True, detail=detail))
            return detail
        return run
    traced_checks = {name: (wrapped_check(name, fn), modes) for name, (fn, modes) in CHECKS.items()}
    print(f'Starting pinned Breakout validation on {BACKEND}/{device}; comparisons remain exact.', flush=True)
    # Only this diagnostic process gets progress wrappers; production harness
    # functions, execution decisions and exception handling remain unchanged.
    with patch.dict(CHECKS, traced_checks):
        result = validate(spec, config)
    paths = [Path(__file__)]+list((ROOT/'needle_implementation/python/needle/models/diamond').glob('*.py'))
    paths += list((ROOT/'needle_implementation/python/needle/harness').glob('*.py'))
    paths += list((ROOT/'needle_implementation/python/needle/runtime').glob('*.py'))
    report = dict(purpose='device-specific real-checkpoint correctness campaign, not a performance benchmark',
        backend=BACKEND, device=str(device), source=baseline['source'], checkpoint_sha256=weights['checkpoint_sha256'],
        python=sys.version, numpy=np.__version__, platform=platform.platform(), config=asdict(config),
        comparison_tolerance={'rtol': spec.rtol, 'atol': spec.atol}, validation=result.to_dict(),
        denoiser_work_including_replays_retries_and_baselines=calls, request_records=list(requests.values()),
        progress_records=records,
        limitations=['synthetic normalized histories/actions/noise, not Atari gameplay quality',
                      'permanent forward failure may fail the whole batch; strict_failure_isolation is false',
                      'memory check counts live Tensor objects/state entries, not native/device bytes',
                      'independent original-DIAMOND quantization parity remains open'],
        sources_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(result.format(), flush=True)
    print(f'Saved {args.out/"report.json"}', flush=True)
    if not result.passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
