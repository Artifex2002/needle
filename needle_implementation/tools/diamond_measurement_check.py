"""User-run step 4 mechanism validation; not a throughput/performance campaign."""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import needle as ndl
from needle import measurement
from needle.backend_selection import BACKEND,array_api
from needle.models.diamond import Denoiser,DenoiserConfig,InnerModelConfig,load_weights
from needle.runtime.device import inference_mode
from diamond_cuda_check import run_step
from reference.fixture_io import verify_directory

ROOT=Path(__file__).resolve().parents[2]


def forbidden(*unused):
    raise AssertionError('output-to-host read inside measured execution')


def guard():
    stack=ExitStack()
    stack.enter_context(patch.object(ndl.Tensor,'numpy',forbidden))
    stack.enter_context(patch.object(array_api.NDArray,'numpy',forbidden))
    return stack


def timed(fn,device):
    measurement.synchronize(device)
    started=time.perf_counter()
    with guard(),measurement.CudaTimer(device,drain=False) as timer:
        value=fn()
    wall_ms=(time.perf_counter()-started)*1000
    assert 0 <= timer.elapsed_ms <= wall_ms+1, 'event interval exceeds completed wall envelope'
    return value,dict(event_ms=timer.elapsed_ms,completed_wall_ms=wall_ms)


def event_trials(device):
    rng=np.random.default_rng(4400)
    a,b=(rng.uniform(.1,.2,(256,256)).astype('float32') for _ in range(2))
    x,y=(ndl.Tensor(v,device=device,requires_grad=False) for v in (a,b))
    def work():
        for _ in range(32):
            result=x@y
        return result
    warm=work()
    del warm
    measurement.synchronize(device)
    expected=a.astype('float64')@b.astype('float64')
    records=[]
    for _ in range(7):
        value,record=timed(work,device)
        np.testing.assert_allclose(value.numpy(),expected,rtol=1e-4,atol=1e-4)
        assert record['event_ms'] > 0, 'nonempty repeated work should exceed event resolution'
        records.append(record)
        del value
    return dict(shape=[256,256,256],matmuls_per_trial=32,trials=records,
        interpretation='default-stream event envelope includes host submission gaps; no speedup or isolated-kernel claim')


def model_waves(device):
    fixture=verify_directory(ROOT/'docs/diamond/fixtures')
    verify_directory(ROOT/'docs/diamond/fixtures/acceptance')
    cfg=fixture['denoiser_config']
    module=Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']),cfg['sigma_data'],cfg['sigma_offset_noise']),device)
    weights=ROOT/'.reference/diamond/fixtures'
    metadata=verify_directory(weights)
    load_weights(module,weights/'weights.needle.npz',weights/'manifest.json')
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad=False
    with np.load(ROOT/'docs/diamond/fixtures/acceptance/arrays.npz') as archive:
        history=(archive['real0/history_uint8'].astype('float32')/255*2-1).reshape(1,12,64,64)
        actions=archive['real0/actions'][None].copy()
        actions[:,-1]=archive['real0/next_actions'][0]
        noisy=archive['real0/noise'][0][None].copy()
    values=[noisy,np.array(5.,dtype='float32'),history,actions]
    inputs=[ndl.Tensor(v,device=device,requires_grad=False) for v in values]
    def work():
        with inference_mode():
            return module.denoise(*inputs)
    warm=work()
    expected=warm.numpy().copy()
    del warm
    gc.collect()
    measurement.synchronize(device)
    base=measurement.allocation_stats(device)
    waves=[]
    for _ in range(3):
        measurement.reset_peak_allocation_stats(device)
        out,timing=timed(work,device)
        peak=measurement.allocation_stats(device)
        actual=out.numpy()
        np.testing.assert_array_equal(actual,expected)
        digest=hashlib.sha256(actual.tobytes()).hexdigest()
        del out
        gc.collect()
        measurement.synchronize(device)
        end=measurement.allocation_stats(device)
        for key in ('live_bytes','live_allocations','failed_allocations','failed_frees'):
            assert end[key]==base[key], f'model wave changed native baseline {key}'
        assert peak['peak_bytes']>=peak['live_bytes']>=base['live_bytes']
        waves.append(dict(timing=timing,peak=peak,end=end,extra_peak_payload_bytes=peak['peak_bytes']-base['live_bytes'],output_sha256=digest))
    return dict(checkpoint_sha256=metadata['checkpoint_sha256'],case='real0, first denoiser call, sigma 5',
        input_arrays_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in values],baseline=base,waves=waves,
        scope='native backend Array payload; excludes CUDA context/events, allocator padding, host arrays and other processes')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--correctness',type=Path,required=True,help='current step-3 summary.json')
    args=parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    args.out.mkdir(parents=True)
    report=dict(passed=False,purpose=__doc__,benchmark_performed=False,timing_validation_performed=False,native_payload_validation_performed=False,errors=[])
    try:
        assert BACKEND=='nd' and ndl.cuda().enabled(), 'explicit compiled CUDA backend required'
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        previous=json.loads(args.correctness.read_text())
        assert not previous.get('tracked_changes'), 'correctness source must be clean'
        assert previous['passed'] and previous['commit']==commit, 'current-source corrected CUDA correctness gates must pass first'
        for name,digest in previous['files_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, f'changed correctness input: {name}'
        report.update(commit=commit,python=sys.version,correctness_summary_sha256=hashlib.sha256(args.correctness.read_bytes()).hexdigest())
        env={**os.environ,'NEEDLE_BACKEND':'nd','NEEDLE_TEST_DEVICE':'cuda','PYTHONPATH':str(ROOT/'needle_implementation/python'),'PYTHONDONTWRITEBYTECODE':'1'}
        tests=run_step('measurement-tests',[sys.executable,'-m','pytest','needle_implementation/tests/measurement',
            'needle_implementation/tests/backend/test_measurement.py','needle_implementation/tests/backend/test_allocation_stats_header.py','-q','-ra','-p','no:cacheprovider',f'--junitxml={args.out.resolve()/"measurement.xml"}'],args.out,env)
        report['tests']=tests
        xml=ET.parse(args.out/'measurement.xml')
        cases=[c for c in xml.iter('testcase') if 'test_cuda_measurement' in c.attrib.get('classname','')]
        assert tests['passed'] and len(cases)==6 and all(c.find('skipped') is None and c.find('failure') is None and c.find('error') is None for c in cases), 'six executed GPU mechanism tests required'
        device=ndl.cuda()
        report['driver_memory_at_start']=measurement.memory_info(device)
        report['event_validation']=event_trials(device)
        report['timing_validation_performed']=True
        report['model_memory_validation']=model_waves(device)
        report['native_payload_validation_performed']=True
        gc.collect()
        measurement.synchronize(device)
        report['native_payload_after_model_release']=measurement.allocation_stats(device)
        assert report['native_payload_after_model_release']['live_bytes']==0, 'model/input buffers were not released'
        report['driver_memory_at_end']=measurement.memory_info(device)
        report['passed']=True
    except Exception:
        report['errors'].append(traceback.format_exc())
    paths=list((ROOT/'needle_implementation/src').glob('*'))+[Path(__file__).resolve(),ROOT/'needle_implementation/python/needle/measurement.py']
    paths+=list((ROOT/'needle_implementation/python/needle/backend_ndarray').glob('*.so'))
    report['files_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    report['limitations']=['mechanism validation, not representative latency/throughput or a speedup',
        'default-stream event envelope includes host gaps; not a sum of kernel time',
        'native payload counters exclude context/event/allocator overhead and do not measure process VRAM peak',
        'benchmark harness remains blocked pending review of this GPU evidence']
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','errors','limitations')},indent=2),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
