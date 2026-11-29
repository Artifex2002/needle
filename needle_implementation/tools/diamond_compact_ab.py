"""Serial CPU control/optimized compaction experiment with safe backend restore.

Builds both variants with identical flags; launches fresh Python processes in
alternating variant order. Never overlaps timed jobs. No CUDA/reference framework.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[2]
CPP = ROOT/'needle_implementation/src/ndarray_backend_cpu.cc'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_copy(source, target):
    temporary = target.with_name(target.name+'.experiment.tmp')
    temporary.write_bytes(source.read_bytes())
    os.replace(temporary, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control-ref', default='7d53506')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.out.exists() or args.repeats < 1:
        parser.error('use a new output directory and positive repeats')
    headers = ROOT/'.reference/needle-build-deps/pybind11/include'
    if not (headers/'pybind11/pybind11.h').exists():
        parser.error('prepare the existing isolated pybind11 CPU build headers first')
    binaries = list((ROOT/'needle_implementation/python/needle/backend_ndarray').glob('ndarray_backend_cpu*.so'))
    if len(binaries) != 1:
        parser.error('expected one compiled native CPU extension')
    active = binaries[0]
    args.out.mkdir(parents=True)
    control_source = args.out/'control.cc'
    optimized_source = args.out/'optimized.cc'
    control_source.write_bytes(subprocess.run(['git', 'show', args.control_ref+':needle_implementation/src/ndarray_backend_cpu.cc'],
        cwd=ROOT, check=True, capture_output=True).stdout)
    optimized_source.write_bytes(CPP.read_bytes())
    original_binary = args.out/'original.so'
    original_binary.write_bytes(active.read_bytes())
    compiler = subprocess.run(['clang++', '--version'], capture_output=True, text=True, check=True).stdout
    commands, variants = [], {}
    for variant, source in [('control', control_source), ('optimized', optimized_source)]:
        binary = args.out/(variant+'.so')
        command = ['clang++', '-O2', '-std=c++11', '-shared', '-undefined', 'dynamic_lookup', '-fPIC',
            '-I'+str(headers), '-I'+sysconfig.get_paths()['include'], str(source), '-o', str(binary)]
        subprocess.run(command, cwd=ROOT, check=True)
        commands.append(command)
        variants[variant] = dict(source=source, binary=binary)
    if digest(control_source) == digest(optimized_source):
        raise ValueError('control and optimized sources must differ')
    environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'NEEDLE_BACKEND': 'nd',
                   'PYTHONPATH': str(ROOT/'needle_implementation/python')}
    runs = []
    try:
        for repeat in range(args.repeats):
            order = ['control', 'optimized'] if repeat % 2 == 0 else ['optimized', 'control']
            for variant in order:
                paths = variants[variant]
                atomic_copy(paths['source'], CPP)
                atomic_copy(paths['binary'], active)
                directory = args.out/f'{repeat+1}-{variant}'
                print(f'Controlled CPU trial {repeat+1}/{args.repeats}: {variant}', flush=True)
                command = [sys.executable, str(ROOT/'needle_implementation/tools/diamond_benchmark.py'),
                    '--requests', '4', '--frames', '2', '--repeats', '1', '--max-active', '2', '--batch-cap', '2',
                    '--workloads', 'equal', '--executors', 'handwritten', 'continuous', '--out', str(directory)]
                subprocess.run(command, cwd=ROOT, env=environment, check=True)
                report = json.loads((directory/'results.json').read_text())
                if not all(run['agree'] and run['summary']['work_counts_match'] for run in report['runs']):
                    raise AssertionError('benchmark correctness/work gate failed')
                if report['meta']['sources_sha256'][str(CPP.relative_to(ROOT))] != digest(paths['source']):
                    raise AssertionError('child source provenance differs')
                if report['meta']['cpu_binary_sha256'][str(active.relative_to(ROOT))] != digest(paths['binary']):
                    raise AssertionError('child binary provenance differs')
                runs.append(dict(repeat=repeat+1, variant=variant, report=str(directory.relative_to(args.out))+'/results.json',
                                 summaries={run['executor']: run['summary'] for run in report['runs']}))
    finally:
        atomic_copy(optimized_source, CPP)
        atomic_copy(variants['optimized']['binary'] if runs else original_binary, active)
    pairs = {}
    for executor in ('handwritten', 'continuous'):
        ratios = []
        for repeat in range(1, args.repeats+1):
            pair = {run['variant']: run['summaries'][executor] for run in runs if run['repeat'] == repeat}
            ratios.append(pair['optimized']['outputs_per_s']/pair['control']['outputs_per_s'])
        pairs[executor] = dict(paired_throughput_ratios=ratios, median=statistics.median(ratios),
                               minimum=min(ratios), maximum=max(ratios))
    result = dict(purpose='CPU backend compaction A/B; not an isolated scheduler speedup',
        control_ref=args.control_ref, compiler=compiler, compile_commands=commands,
        variants={name: dict(source_sha256=digest(paths['source']), binary_sha256=digest(paths['binary']))
                  for name, paths in variants.items()}, runs=runs, comparisons=pairs,
        restored_optimized_source=True, restored_binary_sha256=digest(active))
    (args.out/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(pairs, indent=2), flush=True)


if __name__ == '__main__':
    main()
