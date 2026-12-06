"""Render reproducible CPU evidence charts from saved experimental JSON only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/needle-evidence-mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'docs/diamond/figures')
    args = parser.parse_args()
    sources = dict(original=ROOT/'docs/diamond/results/cpu_compaction/profile_before.json',
        control=ROOT/'docs/diamond/results/tiled_matmul_trial/control.json',
        candidate=ROOT/'docs/diamond/results/tiled_matmul_trial/candidate.json',
        copy_ab=ROOT/'docs/diamond/results/cpu_compaction/comparison.json',
        arrivals=ROOT/'docs/diamond/results/arrival_expansion/results.json')
    data = {name: json.loads(path.read_text()) for name, path in sources.items()}
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'needle-cpu-evidence'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    fig.suptitle('Needle DIAMOND CPU experiments — Apple M3, float32', fontsize=15)
    plotted = {}
    ax = axes[0, 0]
    profiles = [data[name]['batches']['1'] for name in ('original', 'control', 'candidate')]
    tiled = np.array([p['primitives']['matmul_tiled']['seconds'] for p in profiles])
    compact = np.array([p['primitives']['compact']['seconds'] for p in profiles])
    remaining = np.array([p['primitive_profile_wall'] for p in profiles])-tiled-compact
    labels = ['Original CPU', 'Copy fix\n(kept)', 'Matmul trial\n(rejected)']
    ax.bar(labels, tiled, label='Tiled matmul', color='#3d70b2')
    ax.bar(labels, compact, bottom=tiled, label='Compaction', color='#e3a43b')
    ax.bar(labels, remaining, bottom=tiled+compact, label='Other + Python', color='#c4cad1')
    ax.set(title='A. Batch-1 primitive profile (diagnostic)', ylabel='Seconds per denoiser call')
    ax.legend(fontsize=8, loc='upper right')
    plotted['profile_seconds'] = dict(tiled=tiled.tolist(), compact=compact.tolist(), other=remaining.tolist())
    ax = axes[0, 1]
    for i, mode in enumerate(('handwritten', 'continuous')):
        values = data['copy_ab']['comparisons'][mode]['paired_throughput_ratios']
        ax.scatter(i+np.linspace(-.06, .06, len(values)), values, color='#23856b', zorder=3)
        median = float(np.median(values))
        ax.hlines(median, i-.18, i+.18, color='#155b48', linewidth=3)
        ax.text(i, median+.035, f'{median:.2f}×', ha='center')
    ax.axhline(1, color='#777777', linestyle='--', linewidth=1)
    ax.set(xticks=[0, 1], xticklabels=['Handwritten', 'Continuous'], ylim=(.92, 1.72),
           title='B. Copy fix: three controlled pairs', ylabel='Optimized / control throughput')
    plotted['copy_throughput_ratios'] = data['copy_ab']['comparisons']
    ax = axes[1, 0]
    groups = []
    for batch in ('1', '2'):
        for variant, color in [('control', '#3d70b2'), ('candidate', '#c76642')]:
            values = data[variant]['batches'][batch]['unprofiled_seconds']
            i = len(groups)
            ax.scatter(i+np.linspace(-.06, .06, len(values)), values, color=color, zorder=3)
            ax.hlines(np.median(values), i-.17, i+.17, color=color, linewidth=3)
            groups.append(dict(batch=batch, variant=variant, seconds=values))
    ax.set(xticks=range(4), xticklabels=['B1 kept', 'B1 rejected', 'B2 kept', 'B2 rejected'],
           title='C. Matmul trial: warmed, unprofiled repeats', ylabel='Seconds per denoiser call', ylim=(0, None))
    plotted['matmul_diagnostic_repeats'] = groups
    ax = axes[1, 1]
    arrival_runs = data['arrivals']['runs']
    groups = []
    for i, workload in enumerate(('staggered', 'bursts')):
        for mode, offset, color in [('handwritten', -.13, '#3d70b2'), ('continuous', .13, '#23856b')]:
            run = next(r for r in arrival_runs if r['workload']['name'] == workload and r['executor'] == mode)
            values = [r['outputs_per_s'] for r in run['repeats']]
            ax.scatter(i+offset+np.linspace(-.035, .035, len(values)), values, color=color,
                       label=mode if i == 0 else None, zorder=3)
            ax.hlines(np.median(values), i+offset-.09, i+offset+.09, color=color, linewidth=3)
            groups.append(dict(workload=workload, executor=mode, frames_per_second=values,
                completion_medians=[r['latency_p50_s'] for r in run['repeats']],
                first_frame_medians=[r['ttfo_p50_s'] for r in run['repeats']]))
    ax.set(xticks=[0, 1], xticklabels=['Staggered', 'Bursts'], ylim=(0, None),
           title='D. Arrival tests: 8 requests, active/batch cap 4', ylabel='CPU frames per second')
    ax.legend(fontsize=8, loc='lower left')
    ax.set_ylim(0, max(max(g['frames_per_second']) for g in groups)*1.12)
    plotted['arrival_repeats'] = groups
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    args.out.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        kwargs = dict(metadata={'Date': None}) if extension == 'svg' else {}
        fig.savefig(args.out/f'cpu_evidence.{extension}', dpi=180, **kwargs)
    plt.close(fig)
    fig, latency_axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    fig.suptitle('CPU arrival trade-offs — 8 requests, 4 active, batch cap 4', fontsize=13)
    for ax, field, title in zip(latency_axes, ('completion_medians', 'first_frame_medians'),
                               ('Request completion', 'First emitted frame')):
        for i, workload in enumerate(('staggered', 'bursts')):
            for mode, offset, color in [('handwritten', -.13, '#3d70b2'), ('continuous', .13, '#23856b')]:
                group = next(g for g in groups if g['workload'] == workload and g['executor'] == mode)
                values = group[field]
                ax.scatter(i+offset+np.linspace(-.035, .035, len(values)), values, color=color,
                           label=mode if i == 0 else None, zorder=3)
                ax.hlines(np.median(values), i+offset-.09, i+offset+.09, color=color, linewidth=3)
        ax.set(xticks=[0, 1], xticklabels=['Staggered', 'Bursts'], title=title, ylim=(0, None),
               ylabel='Run-level median latency (seconds)')
        ax.grid(axis='y', alpha=.18)
        ax.legend(fontsize=8, loc='lower right')
    fig.supxlabel('Each dot is one run’s median over 8 requests; lines are medians across 3 runs', fontsize=9)
    for extension in ('png', 'svg'):
        kwargs = dict(metadata={'Date': None}) if extension == 'svg' else {}
        fig.savefig(args.out/f'cpu_arrival_latency.{extension}', dpi=180, **kwargs)
    plt.close(fig)
    (args.out/'cpu_evidence.data.json').write_text(json.dumps(plotted, indent=2)+'\n')
    manifest = dict(matplotlib=matplotlib.__version__, numpy=np.__version__,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources.values()},
        outputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.out/name for name in ('cpu_evidence.png', 'cpu_evidence.svg',
            'cpu_evidence.data.json', 'cpu_arrival_latency.png', 'cpu_arrival_latency.svg')]})
    (args.out/'cpu_evidence.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
