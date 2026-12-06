"""Small CPU DIAMOND benchmark pilot with explicit work and correctness gates."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import math
import subprocess

import needle as ndl
from needle.harness.bench import EXECUTORS, ABLATIONS, BenchConfig, format_table, run_benchmark, save_report
from needle.harness.diamond import diamond_spec
from needle.harness.workloads import Arrival, Workload, equal, mixed_horizons, mixed_budgets, staggered
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights
from reference.fixture_io import array_record, verify_directory

ROOT = Path(__file__).resolve().parents[2]


def make_workloads(spec, names, requests, frames, gap):
    factories = dict(equal=lambda: equal(spec, requests),
        mixed_horizons=lambda: mixed_horizons(spec, requests, [1, frames], seed=1),
        mixed_budgets=lambda: mixed_budgets(spec, requests, [1, 3], seed=1),
        staggered=lambda: staggered(spec, requests, gap),
        bursts=lambda: Workload('bursts', [Arrival(i, (i//2)*gap*2, spec.request(i))
            for i in range(requests)], dict(n=requests, burst_size=2, gap_s=gap*2)))
    return [factories[name]() for name in names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=2)
    parser.add_argument('--frames', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-active', type=int, default=2)
    parser.add_argument('--batch-cap', type=int, default=2)
    parser.add_argument('--workloads', nargs='+', choices=['equal', 'mixed_horizons', 'mixed_budgets', 'staggered', 'bursts'],
                        default=['equal', 'mixed_horizons'])
    parser.add_argument('--executors', nargs='+', choices=list(EXECUTORS)+list(ABLATIONS), default=list(EXECUTORS))
    parser.add_argument('--gap', type=float, default=1.0, help='seconds between staggered arrivals; burst interval is twice this')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    if min(args.requests, args.repeats, args.max_active, args.batch_cap) < 1 or not 2 <= args.frames <= 16:
        parser.error('positive counts required; frames must be between 2 and 16')
    if not math.isfinite(args.gap) or args.gap < 0:
        parser.error('--gap must be finite and nonnegative')
    if len(set(args.workloads)) != len(args.workloads):
        parser.error('workload names must be unique')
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
    workloads = make_workloads(spec, args.workloads, args.requests, args.frames, args.gap)
    inputs = {workload.name: [dict(request_id=a.request.request_id, time=a.time,
        limits=dict(a.loop_limits), inputs={name: array_record(part.payload)
        for name, part in a.request.inputs.items()}) for a in workload.arrivals] for workload in workloads}
    config = BenchConfig(executors=args.executors, max_active=args.max_active, max_batch_requests=args.batch_cap, warmup=max(2, min(args.max_active, args.batch_cap, args.requests)),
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
        limitations=['synthetic observations; finite workload/sample sizes and caller-selected concurrency',
            'each run is one load/cap point; small-sample p95 is descriptive only',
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
