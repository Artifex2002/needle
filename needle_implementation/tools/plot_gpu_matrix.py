"""Export scorecard CSV and scientific plots from passed GPU benchmark jobs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


def latest(folder):
    reports=[p for p in sorted(folder.glob('attempt-*/report.json')) if json.loads(p.read_text()).get('passed')]
    return (json.loads(reports[-1].read_text()),reports[-1]) if reports else (None,None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    plan=json.loads((args.root/'plan.json').read_text())
    rows=[];sources={};missing=[]
    for i,case in enumerate(plan['cases']):
        report,path=latest(args.root/f'case-{i:03d}-needle')
        if report is None:
            missing.append(i);continue
        sources[str(path.relative_to(args.root))]=hashlib.sha256(path.read_bytes()).hexdigest()
        inputs=report['input_manifest_sha256']
        for run in report['runs']:
            if not run['agree']:continue
            summary=run['summary']
            memory,mpath=latest(args.root/f'case-{i:03d}-memory-{run["executor"]}')
            if mpath:sources[str(mpath.relative_to(args.root))]=hashlib.sha256(mpath.read_bytes()).hexdigest()
            rows.append(dict(profile=plan['profile'],case=i,**case,mode=run['executor'],frames_per_s=summary['outputs_per_s'],
                first_frame_p95_ms=summary['ttfo_p95_s']*1000,completion_p95_ms=summary['latency_p95_s']*1000,
                calibration_us=summary['completion_calibration_width_s']*1e6,completed=summary['completed'],failed=summary['failed'],unfinished=summary['unfinished'],
                native_payload_peak_mib=memory['peak']['peak_bytes']/2**20 if memory else None,
                repeat_frames_per_s=json.dumps([r['outputs_per_s'] for r in run['repeats']]),scope='Needle exact results/work gated'))
        baseline,bpath=latest(args.root/f'case-{i:03d}-original')
        if baseline:
            if inputs!=baseline['input_manifest_sha256']:raise ValueError('framework input manifest mismatch')
            sources[str(bpath.relative_to(args.root))]=hashlib.sha256(bpath.read_bytes()).hexdigest()
            records=baseline['repeats']
            rows.append(dict(profile=plan['profile'],case=i,**case,mode='original_serial',frames_per_s=statistics.median(r['outputs_per_s'] for r in records),
                first_frame_p95_ms=statistics.median(np.percentile([v['first_output']-v['arrival'] for v in r['records']],95)*1000 for r in records),
                completion_p95_ms=statistics.median(np.percentile([v['finished']-v['arrival'] for v in r['records']],95)*1000 for r in records),
                calibration_us=statistics.median(r['completion_calibration_width_s']*1e6 for r in records),completed=len(records[0]['records']),failed=0,unfinished=0,native_payload_peak_mib=None,
                repeat_frames_per_s=json.dumps([r['outputs_per_s'] for r in records]),scope='framework/kernel context; not scheduler isolation'))
    if not rows:raise RuntimeError('no passed benchmark results; inspect job logs')
    with (args.root/'scorecard.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # One chart per case prevents aggregation across unlike work/arrival patterns.
    for i in sorted({r['case'] for r in rows}):
        values=[r for r in rows if r['case']==i]
        fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
        names=[r['mode'] for r in values]
        for ax,key,title in zip(axes,['frames_per_s','first_frame_p95_ms','completion_p95_ms'],['Frames/s','GPU-ready first-frame p95 (ms)','GPU-ready completion p95 (ms)']):
            ax.bar(range(len(values)),[r[key] for r in values]);ax.set_xticks(range(len(values)),names,rotation=35,ha='right');ax.set_title(title)
            if key=='frames_per_s':
                repeats=[json.loads(r['repeat_frames_per_s']) for r in values]
                centers=[r[key] for r in values]
                ax.errorbar(range(len(values)),centers,yerr=[[c-min(v) for c,v in zip(centers,repeats)],[max(v)-c for c,v in zip(centers,repeats)]],fmt='none',ecolor='black',capsize=3)
        fig.suptitle(f'{plan["profile"]} / case {i}: {plan["cases"][i]} | throughput median/range; descriptive tails, no universal speedup claim',fontsize=9)
        fig.savefig(args.root/f'case-{i:03d}.png',dpi=140);fig.savefig(args.root/f'case-{i:03d}.svg');plt.close(fig)
    (args.root/'plot.manifest.json').write_text(json.dumps(dict(profile=plan['profile'],sources_sha256=sources,missing_needle_cases=missing,
        scope='passed cases only; all failures remain in matrix job logs; compare within case; p95 descriptive at finite request counts'),indent=2)+'\n')


if __name__=='__main__':main()
