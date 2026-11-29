"""Plot strict free-rollout differences from the checked-in CPU acceptance reports."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def main():
    sources = {label:ROOT/f'docs/diamond/results/cpu_acceptance/{label}.acceptance.json'
               for label in ('native','numpy')}
    reports = {label:json.loads(path.read_text()) for label,path in sources.items()}
    cases = ['real0','real1','synthetic3301','synthetic3302']
    data = {label:{case:[report['free_rollouts_diagnostic'][f'{case}/frame{frame}']['different_values']
                        for frame in range(8)] for case in cases} for label,report in reports.items()}
    fig,axes = plt.subplots(2,2,figsize=(10,7),sharex=True,layout='constrained')
    for ax,case in zip(axes.flat,cases):
        for label,marker,style in [('native','o','-'),('numpy','x','--')]:
            ax.plot(range(1,9),data[label][case],marker=marker,linestyle=style,label=label)
        ax.set_title(case)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Generated frame')
        ax.set_ylabel('Different channel values')
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle('Strict float32 free-rollout differences from pinned DIAMOND\n12,288 channel values/frame; diagnostic, not a quality or speed metric',fontsize=12)
    base=ROOT/'docs/diamond/figures/cpu_acceptance'
    for suffix in ('.png','.svg'):
        fig.savefig(base.with_suffix(suffix),dpi=160)
    payload=dict(data=data,matplotlib=matplotlib.__version__,
        sources_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources.values()},
        plotter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    base.with_suffix('.data.json').write_text(json.dumps(payload,indent=2)+'\n')


if __name__ == '__main__':
    main()
