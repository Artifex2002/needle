"""Separate original-DIAMOND CUDA serial baseline; never Needle inference."""
import argparse
import hashlib
import json
from pathlib import Path
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from export_diamond import checked_source
from fixture_io import verify_arrays,verify_directory

ROOT=Path(__file__).resolve().parents[3]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--oracle',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.out.exists():p.error('--out must be new')
    assert torch.__version__.split('+')[0]=='2.4.1' and torch.cuda.is_available()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    metadata=json.loads((args.inputs/'inputs.manifest.json').read_text())
    verify_arrays(args.inputs/'inputs.npz',metadata['archives']['inputs.npz'])
    source=ROOT/'.reference/diamond/upstream'
    checked_source(source,metadata['source']['commit']);sys.path.insert(0,str(source/'src'))
    sys.path.insert(0,str(ROOT/'needle_implementation/tools'))
    from diamond_reference import verify
    from diamond_acceptance import comparison,quantized_check
    from needle.harness.gpu_timing import CompletionTimeline
    from models.diffusion import Denoiser,DenoiserConfig,InnerModelConfig,DiffusionSampler,DiffusionSamplerConfig
    lock=json.loads((ROOT/'docs/diamond/reference.lock.json').read_text())
    item=next(a for a in lock['artifacts'] if a['cache_path'].endswith('Breakout.pt'))
    checkpoint=ROOT/'.reference/diamond'/item['cache_path'];verify(checkpoint,item)
    cfg=metadata['denoiser_config']
    model=Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']),cfg['sigma_data'],cfg['sigma_offset_noise'])).cpu().float().eval()
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict({k.removeprefix('denoiser.'):v for k,v in state.items() if k.startswith('denoiser.')},strict=True)
    model.to('cuda')
    for parameter in model.parameters():parameter.requires_grad_(False)
    args.out.mkdir(parents=True)
    # Validate the original GPU path against the SAME saved-input CPU oracle;
    # do not demand bitwise equality of independently propagated quantized rolls.
    trace=verify_directory(args.trace);oracle=verify_directory(args.oracle)
    assert trace['source']==metadata['source']==oracle['source']
    assert oracle['trace_manifest_sha256']==hashlib.sha256((args.trace/'manifest.json').read_bytes()).hexdigest()
    checks=[]
    with np.load(args.trace/'arrays.npz') as own,np.load(args.oracle/'arrays.npz') as refs,torch.inference_mode():
        for case in trace['cases']:
            for step in range(case['frames']*3):
                key=f'{case["name"]}/step{step}'
                x,sigma,history=(torch.tensor(own[key+'/'+k],device='cuda') for k in ('noisy','sigma','history'))
                actions=torch.tensor(own[key+'/actions'],device='cuda').long()
                cs=model.compute_conditioners(sigma);raw=model.compute_model_output(x,history,actions,cs)
                combined=cs.c_skip*x+cs.c_out*raw;q=model.wrap_model_output(x,raw,cs)
                checks.append(dict(key=key,raw=comparison(raw.cpu().numpy(),refs['float32/'+key+'/raw'],refs['float64/'+key+'/raw']),
                    combined=comparison(combined.cpu().numpy(),refs['float32/'+key+'/combined'],refs['float64/'+key+'/combined']),
                    quantized=quantized_check(combined.cpu().numpy(),q.cpu().numpy(),refs['float32/'+key+'/combined'],refs['float64/'+key+'/combined'],refs['float32/'+key+'/quantized'])))
    passed=all(v['passed'] for c in checks for k,v in c.items() if k!='key')
    (args.out/'parity.json').write_text(json.dumps(dict(passed=passed,checks=checks),indent=2)+'\n')
    if not passed:raise RuntimeError('original GPU precision gate failed; timings not collected')
    with np.load(args.inputs/'inputs.npz') as archive:host={k:archive[k].copy() for k in archive.files}
    rows={'count':0}
    original=model.denoise
    def denoise(x,*rest):
        rows['count']+=x.shape[0]
        return original(x,*rest)
    model.denoise=denoise
    def request(record,emit):
        prefix=str(record['index'])+'/'
        tensor=lambda key:torch.tensor(host[prefix+key],device='cuda')
        history=tensor('history')[None];actions=tensor('actions')[None].long()
        noise=tensor('noises');next_actions=tensor('next_actions').long()
        sampler=DiffusionSampler(model,DiffusionSamplerConfig(num_steps_denoising=record['limits']['denoise']))
        frames=record['limits']['rollout']
        for f in range(frames):
            actions[:,-1]=next_actions[f]
            def supplied(*shape,**kwargs):
                assert shape==(1,3,64,64) and str(kwargs['device'])=='cuda:0'
                return noise[f:f+1]
            with patch.object(torch,'randn',side_effect=supplied):
                frame,_=sampler.sample(history,actions)
            history=torch.cat([history[:,1:],frame[:,None]],dim=1)
            actions=torch.roll(actions,-1,dims=1)
            emit(frame)
        return frame,history,actions
    class Event:
        def __init__(self):self.e=torch.cuda.Event(enable_timing=True)
        def record(self):self.e.record()
        def synchronize(self):self.e.synchronize()
        def elapsed_ms(self,end):return self.e.elapsed_time(end.e)
    records=metadata['requests']
    results=[]
    with torch.inference_mode():
        # Warm every supplied budget/horizon outside timed work.
        for record in records:request(record,lambda value:None)
        for repeat in range(args.repeats):
            torch.cuda.synchronize();rows['count']=0
            start=time.perf_counter();clock=SimpleNamespace(now=lambda:time.perf_counter()-start)
            timeline=CompletionTimeline(clock,SimpleNamespace(Event=Event))
            recs=[];outputs=[];emissions=[0]
            for record in records:
                gap=record['arrival_s']-clock.now()
                if gap>0:time.sleep(gap)
                rec=SimpleNamespace(request_id=record['id'],arrival=record['arrival_s'],first_output=None,finished=None)
                def emit(value):
                    emissions[0]+=1
                    if rec.first_output is None:timeline.mark(rec,'first_output')
                outputs.append(request(record,emit));timeline.mark(rec,'finished');recs.append(rec)
            torch.cuda.synchronize();wall=clock.now();timeline.resolve(wall)
            expected_frames=sum(r['limits']['rollout'] for r in records)
            expected_rows=sum(r['limits']['rollout']*r['limits']['denoise'] for r in records)
            assert emissions[0]==expected_frames and rows['count']==expected_rows
            digests=[hashlib.sha256(b''.join(t.cpu().numpy().tobytes() for t in out)).hexdigest() for out in outputs]
            results.append(dict(repeat=repeat,wall_s=wall,outputs=expected_frames,evals=expected_rows,
                outputs_per_s=expected_frames/wall,evals_per_s=expected_rows/wall,records=[vars(r) for r in recs],
                completion_calibration_width_s=timeline.calibration_width_s,output_sha256=digests))
            del outputs
    assert all(r['output_sha256']==results[0]['output_sha256'] for r in results)
    report=dict(passed=True,purpose=__doc__,torch=torch.__version__,cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),tf32=False,autocast=False,dtype='float32',source=metadata['source'],checkpoint_sha256=item['sha256'],
        input_manifest_sha256=hashlib.sha256((args.inputs/'inputs.manifest.json').read_bytes()).hexdigest(),repeats=results,
        scope='original framework serial observation baseline; framework/kernel differences included; not an isolated scheduler comparison')
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
