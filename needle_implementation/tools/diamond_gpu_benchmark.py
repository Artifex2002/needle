"""Evidence-gated DIAMOND observation benchmark worker (own Needle only)."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import needle as ndl
from needle import measurement
from needle.harness.bench import BenchConfig,FACTORIES,run_benchmark
from needle.harness.diamond import diamond_spec
from needle.harness.gpu_timing import benchmark_scope,verify_evidence
from needle.harness.workloads import equal,mixed_horizons,mixed_budgets,staggered,bursts
from needle.models.diamond import Denoiser,DenoiserConfig,InnerModelConfig,load_weights
from reference.fixture_io import verify_directory,write_arrays

ROOT=Path(__file__).resolve().parents[2]
MODES=['handwritten','serial_graph','fixed_cohort','continuous']


def workload(spec,name,n,frames,gap):
    return dict(equal=lambda:equal(spec,n),mixed_horizons=lambda:mixed_horizons(spec,n,[1,frames],seed=19),
        mixed_budgets=lambda:mixed_budgets(spec,n,[1,3],seed=29),staggered=lambda:staggered(spec,n,gap),
        bursts=lambda:bursts(spec,(n+1)//2,2,gap*2))[name]()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--measurement',type=Path,required=True)
    p.add_argument('--workload',choices=['equal','mixed_horizons','mixed_budgets','staggered','bursts'],required=True)
    p.add_argument('--requests',type=int,default=16)
    p.add_argument('--frames',type=int,default=4)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--active',type=int,default=4)
    p.add_argument('--batch-cap',type=int,default=4)
    p.add_argument('--gap',type=float,default=.1)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--memory-mode',choices=MODES)
    p.add_argument('--ablations',action='store_true')
    p.add_argument('--inputs-only',action='store_true')
    args=p.parse_args()
    if args.out.exists():p.error('--out must be new')
    if min(args.requests,args.repeats,args.active,args.batch_cap)<1 or not 2<=args.frames<=16 or not np.isfinite(args.gap) or args.gap<0:
        p.error('positive counts, frames 2..16 and nonnegative finite gap required')
    if args.workload=='bursts' and args.requests%2:p.error('bursts requires an even request count')
    evidence=verify_evidence(args.measurement)
    device=ndl.cuda()
    fixture=verify_directory(ROOT/'docs/diamond/fixtures')
    cfg=fixture['denoiser_config']
    module=Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']),cfg['sigma_data'],cfg['sigma_offset_noise']),device)
    weights=ROOT/'.reference/diamond/fixtures'
    load_weights(module,weights/'weights.needle.npz',weights/'manifest.json')
    spec=diamond_spec(module,max_frames=args.frames,max_denoise_steps=3,default_frames=args.frames,seed=args.seed)
    wl=workload(spec,args.workload,args.requests,args.frames,args.gap)
    args.out.mkdir(parents=True)
    arrays,requests={},[]
    for index,a in enumerate(wl.arrivals):
        for key,part in a.request.inputs.items():arrays[f'{index}/{key}']=np.asarray(part.payload)
        requests.append(dict(index=index,id=a.request.request_id,arrival_s=a.time,limits=dict(a.loop_limits)))
    manifest=dict(source=fixture['source'],checkpoint=fixture['checkpoint'],denoiser_config=cfg,
        seed=args.seed,requests=requests,archives={'inputs.npz':write_arrays(args.out/'inputs.npz',arrays)})
    (args.out/'inputs.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.inputs_only:
        (args.out/'report.json').write_text(json.dumps(dict(passed=True,purpose='input export only'))+'\n')
        return 0
    config=BenchConfig(executors=MODES+(['continuous_no_batching','continuous_same_step'] if args.ablations else []),
        max_active=args.active,max_batch_requests=args.batch_cap,warmup=0,repeats=args.repeats,
        virtual_idle=False,memory=False,check_results=False,cuda_measurement_report=str(args.measurement.resolve()))
    # Warm every limit/shape variant, outside timing. Includes maximum deployment
    # batch, and serial paths; the same requests are used in all execution modes.
    with benchmark_scope(spec.device,args.measurement):
        for name in (config.executors if args.memory_mode is None else [args.memory_mode]):
            ex=FACTORIES[name](spec,config);ex.prepare();ex.run(wl)
            ex.reset_metrics()
            del ex
        gc.collect();measurement.synchronize(device)
    if args.memory_mode:
        # This worker is a fresh process for one mode. No outputs from another
        # mode survive in its baseline; no tracemalloc contaminates timing runs.
        with benchmark_scope(spec.device,args.measurement):
            ex=FACTORIES[args.memory_mode](spec,config);ex.prepare()
            gc.collect();measurement.synchronize(device)
            baseline=measurement.reset_peak_allocation_stats(device)
            run=ex.run(wl)
            peak=measurement.allocation_stats(device)
            assert run.outputs==run.expected_outputs and run.evals==run.expected_evals
            run.results.clear();ex.results.clear()
            gc.collect();measurement.synchronize(device)
            end=measurement.allocation_stats(device)
            assert end['live_bytes']==baseline['live_bytes'] and end['live_allocations']==baseline['live_allocations'], 'memory pass did not return to prepared model baseline'
            assert end['failed_frees']==baseline['failed_frees'] and end['failed_allocations']==baseline['failed_allocations']
        report=dict(purpose='separate untimed native payload pass',mode=args.memory_mode,baseline=baseline,peak=peak,end=end,
            extra_peak_payload_bytes=peak['peak_bytes']-baseline['live_bytes'],scope='backend Array payload, not total resident VRAM',
            outputs=run.outputs,evals=run.evals,passed=True,evidence_sha256=evidence)
    else:
        report=asdict(run_benchmark(spec,[wl],config))
        report['passed']=all(r['agree'] and all(s['work_counts_match'] for s in r['repeats']) for r in report['runs'])
        report['measurement_report_sha256']=evidence
        report['input_manifest_sha256']=hashlib.sha256((args.out/'inputs.manifest.json').read_bytes()).hexdigest()
        report['scope']='DIAMOND observation generation only; GPU-ready latency estimates, not network delivery'
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':report['passed'],'out':str(args.out)},indent=2),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
