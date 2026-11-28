"""Small CPU DIAMOND benchmark pilot with explicit work and correctness gates."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import needle as ndl
from needle.harness.bench import BenchConfig, format_table, run_benchmark, save_report
from needle.harness.diamond import diamond_spec
from needle.harness.workloads import equal, mixed_horizons
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights
from reference.fixture_io import array_record, verify_directory

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=2)
    parser.add_argument('--frames', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-active', type=int, default=2)
    parser.add_argument('--batch-cap', type=int, default=2)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    if min(args.requests, args.repeats, args.max_active, args.batch_cap) < 1 or not 2 <= args.frames <= 16:
        parser.error('positive counts required; frames must be between 2 and 16')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    cfg = baseline['denoiser_config']
    device = ndl.cpu()
    if hasattr(device, 'enabled') and not device.enabled():
        parser.error('build the CPU backend or use NEEDLE_BACKEND=np')
    module = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'],
                                    cfg['sigma_offset_noise']), device)
    cache = ROOT/'.reference/diamond/fixtures'
    weights = verify_directory(cache)
    load_weights(module, cache/'weights.needle.npz', cache/'manifest.json')
    spec = diamond_spec(module, max_frames=max(3, args.frames), max_denoise_steps=3, default_frames=args.frames)
    workloads = [equal(spec, args.requests), mixed_horizons(spec, args.requests, [1, args.frames], seed=1)]
    inputs = {workload.name: [dict(request_id=a.request.request_id, time=a.time,
        limits=dict(a.loop_limits), inputs={name: array_record(part.payload)
        for name, part in a.request.inputs.items()}) for a in workload.arrivals] for workload in workloads}
    config = BenchConfig(max_active=args.max_active, max_batch_requests=args.batch_cap, warmup=2,
                         repeats=args.repeats, virtual_idle=False, memory=False, check_results=False)
    print('CPU pilot: warmed shapes, alternating executor order, exact result/work checks on every repeat.', flush=True)
    report = run_benchmark(spec, workloads, config, progress=lambda value: print(value, flush=True))
    paths = [Path(__file__)]+list((ROOT/'needle_implementation/python/needle').rglob('*.py'))
    paths += list((ROOT/'needle_implementation/src').glob('ndarray_backend_cpu.cc'))
    binaries = list((ROOT/'needle_implementation/python/needle/backend_ndarray').glob('ndarray_backend_cpu*.so'))
    report.meta.update(purpose='initial CPU pilot; not a general scheduler speedup or GPU claim',
        source=baseline['source'], checkpoint_sha256=weights['checkpoint_sha256'],
        input_records=inputs, comparison_tolerance=dict(rtol=spec.rtol, atol=spec.atol),
        sources_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
        cpu_binary_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries},
        limitations=['two synthetic workload types, low concurrency and small request samples',
            'no offered-load or batch-cap sweep; small-sample p95 is descriptive only',
            'no native/device memory counters; no original-framework speed comparison',
            'independent original-DIAMOND quantization parity remains open'])
    if platform.system() == 'Darwin':
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True, check=False)
        report.meta['cpu_model'] = cpu.stdout.strip() or None
    save_report(report, str(args.out))
    print(format_table(report), flush=True)
    print(f'Saved {args.out/"results.json"}', flush=True)
    if not all(run.agree and all(repeat['work_counts_match'] for repeat in run.repeats) for run in report.runs):
        print(json.dumps({run.workload['name']+'/'+run.executor: run.mismatch for run in report.runs if not run.agree}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
