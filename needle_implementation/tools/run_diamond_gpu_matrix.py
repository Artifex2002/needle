"""User-run, resumable comparative observation-serving GPU experiment matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from diamond_cuda_check import run_step
from needle.harness.gpu_timing import verify_evidence

ROOT=Path(__file__).resolve().parents[2]
MODES=['handwritten','serial_graph','fixed_cohort','continuous']


def cases(profile):
    if profile=='smoke':
        configs=[(2,1),(2,2)];workloads=['equal','mixed_budgets'];gaps=[.1]
        n,repeats,frames=4,2,2
    elif profile=='report':
        configs=[(1,1),(4,1),(4,4)]
        workloads=['equal','mixed_horizons','mixed_budgets','staggered'];gaps=[.2]
        n,repeats,frames=8,3,2
    elif profile=='standard':
        configs=[(1,1),(4,1),(4,4),(8,4)]
        workloads=['equal','mixed_horizons','mixed_budgets','staggered','bursts'];gaps=[.05,.5]
        n,repeats,frames=16,3,4
    else:
        raise ValueError(f'unknown benchmark profile: {profile}')
    return [dict(active=a,batch_cap=b,workload=w,gap=g,requests=n,repeats=repeats,frames=frames)
        for a,b in configs for w in workloads for g in (gaps if w in ('staggered','bursts') else [.1])]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--measurement',type=Path,required=True)
    p.add_argument('--baseline-python',type=Path,required=True)
    p.add_argument('--profile',choices=['smoke','report','standard'],default='standard')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--start-case',type=int,default=0)
    p.add_argument('--stop-case',type=int)
    args=p.parse_args()
    evidence=verify_evidence(args.measurement)
    plan=cases(args.profile)
    if not 0<=args.start_case<len(plan):p.error('invalid start case')
    if args.out.exists() and not args.resume:p.error('existing output requires --resume')
    args.out.mkdir(parents=True,exist_ok=True)
    spec=dict(profile=args.profile,cases=plan,measurement_sha256=evidence,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    manifest=args.out/'plan.json'
    if manifest.exists() and json.loads(manifest.read_text())!=spec:p.error('resume plan/evidence mismatch')
    manifest.write_text(json.dumps(spec,indent=2)+'\n')
    env={**os.environ,'NEEDLE_BACKEND':'nd','PYTHONPATH':str(ROOT/'needle_implementation/python'),
        'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    session=len(list(args.out.glob('session-*.json')))
    run_step(f'hardware-{session}',['nvidia-smi','-q'],args.out,env)
    run_step(f'own-packages-{session}',[sys.executable,'-m','pip','freeze'],args.out,env)
    run_step(f'baseline-packages-{session}',[args.baseline_python,'-m','pip','freeze'],args.out,env)
    records=[]
    def job(name,command):
        # Never overwrite failed attempts; resume accepts only a passed report.
        folder=args.out/name
        attempts=sorted(folder.glob('attempt-*')) if folder.exists() else []
        for attempt in attempts:
            report=attempt/'report.json'
            if report.exists() and json.loads(report.read_text()).get('passed'):
                records.append(dict(job=name,passed=True,path=str(attempt),reused=True));return attempt
        folder.mkdir(exist_ok=True)
        target=folder/f'attempt-{len(attempts):03d}'
        result=run_step(name+'-'+target.name,command+['--out',target],args.out,env)
        report=target/'report.json'
        ok=result['passed'] and report.exists() and json.loads(report.read_text()).get('passed',False)
        records.append(dict(job=name,passed=bool(ok),path=str(target),reused=False,returncode=result['returncode']))
        (args.out/'jobs.latest.json').write_text(json.dumps(records,indent=2)+'\n')
        return target if ok else None
    for index,case in enumerate(plan):
        if index<args.start_case or (args.stop_case is not None and index>=args.stop_case):continue
        name=f'case-{index:03d}'
        print(f'{name}: {case}',flush=True)
        common=[sys.executable,ROOT/'needle_implementation/tools/diamond_gpu_benchmark.py','--measurement',args.measurement,
            '--workload',case['workload'],'--requests',str(case['requests']),'--frames',str(case['frames']),
            '--repeats',str(case['repeats']),'--active',str(case['active']),'--batch-cap',str(case['batch_cap']),
            '--gap',str(case['gap']),'--seed',str(2026)]
        inputs=job(name+'-inputs',common+['--inputs-only'])
        if inputs is None:continue
        external=[args.baseline_python,ROOT/'needle_implementation/tools/reference/benchmark_diamond_cuda.py',
            '--inputs',inputs,'--trace',args.measurement.parent.parent/'trace','--oracle',args.measurement.parent.parent/'oracle',
            '--repeats',str(case['repeats'])]
        # Counterbalance process-family order across adjacent configurations.
        families=[('needle',common+['--ablations']),('original',external)]
        if index%2:families.reverse()
        family_paths={family:job(name+'-'+family,cmd) for family,cmd in families}
        if all(family_paths.values()):
            identity=[json.loads((family_paths[f]/'report.json').read_text())['input_manifest_sha256'] for f in ('needle','original')]
            records.append(dict(job=name+'-input-identity',passed=identity[0]==identity[1]))
        for mode in MODES:job(name+'-memory-'+mode,common+['--memory-mode',mode])
    summary=dict(passed=bool(records) and all(r['passed'] for r in records),jobs=records,
        profile=args.profile,planned_cases=len(plan),selected_range=[args.start_case,args.stop_case],
        scope={'smoke':'plumbing only; not report evidence',
            'report':'compact comparison: 8 requests, 1/2-frame horizons, caps up to 4, one staggered load; excludes bursts, active=8 and 4-frame horizons; descriptive tails only',
            'standard':'expanded representative matrix; not universal or statistical proof'}[args.profile],
        baseline_scope='original serial framework baseline includes kernel/framework differences; own four modes isolate runtime effects',
        current_command=sys.argv)
    required=[f'case-{i:03d}-'+suffix for i in range(len(plan)) for suffix in ['inputs','needle','original']+['memory-'+m for m in MODES]]
    summary['complete_matrix']=all(any(json.loads(p.read_text()).get('passed') for p in (args.out/name).glob('attempt-*/report.json')) for name in required)
    summary['full_standard_matrix']=args.profile=='standard' and summary['complete_matrix']
    (args.out/f'session-{session:03d}.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.out/'matrix.latest.json').write_text(json.dumps(summary,indent=2)+'\n')
    return 0 if summary['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
