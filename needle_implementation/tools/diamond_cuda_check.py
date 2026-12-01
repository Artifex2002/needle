"""User-run CUDA correctness campaign. No benchmark or throughput claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
IMPL = ROOT/'needle_implementation'

PROBE = '''
import importlib.util
import numpy as np
import needle as ndl
assert all(importlib.util.find_spec(m) is None for m in ('torch','tensorflow','jax'))
device = ndl.cuda()
assert device.enabled(), 'compiled CUDA module is unavailable'
x = ndl.Tensor(np.arange(12,dtype='float32').reshape(3,4),device=device,requires_grad=False)
assert type(x.realize_cached_data()._handle).__module__.endswith('ndarray_backend_cuda')
np.testing.assert_array_equal((x+1).numpy(),np.arange(12,dtype='float32').reshape(3,4)+1)
print('actual CUDA allocation, execution and host readback passed; frameworks absent')
'''


def summarize_junit(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    executed_cuda = [c for c in cases if 'cuda()' in c.attrib.get('name','') and c.find('skipped') is None]
    kernels = [c for c in cases if 'test_kernels' in c.attrib.get('classname','') and c.find('skipped') is None]
    return dict(tests=len(cases),failed=sum(c.find('failure') is not None or c.find('error') is not None for c in cases),
                skipped=sum(c.find('skipped') is not None for c in cases),
                executed_cuda_parameter_cases=len(executed_cuda),executed_cuda_kernel_cases=len(kernels))


def run_step(name, command, out, env, *, timeout=7200, cwd=ROOT):
    print(f'Running {name}...',flush=True)
    log = out/f'{name}.log'
    started = time.monotonic()
    code, error = -1, None
    try:
        with log.open('w') as stream:
            result = subprocess.run([str(x) for x in command],cwd=cwd,env=env,stdout=stream,
                                    stderr=subprocess.STDOUT,timeout=timeout)
        code = result.returncode
    except Exception:
        error = traceback.format_exc()
        with log.open('a') as stream:
            stream.write(error)
    record = dict(name=name,command=[str(x) for x in command],cwd=str(cwd),returncode=code,
                  passed=code==0,diagnostic_seconds=time.monotonic()-started,log=log.name,error=error)
    print(f'{name}: {"PASS" if code == 0 else "FAIL"} ({log.name})',flush=True)
    if code != 0:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-15:]),flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference-python',type=Path,required=True)
    parser.add_argument('--skip-build',action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error('--out must be new; preserve previous attempts')
    out.mkdir(parents=True)
    env = {**os.environ,'NEEDLE_BACKEND':'nd','PYTHONPATH':str(IMPL/'python'),
           'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    env.pop('NEEDLE_TEST_DEVICE',None)
    reference_env = {**env,'CUDA_VISIBLE_DEVICES':'','WANDB_MODE':'disabled'}
    records = []
    def run(name,cmd,*,reference=False,test=False,cwd=ROOT):
        active = dict(reference_env if reference else env)
        if test:
            active['NEEDLE_TEST_DEVICE']='cuda'
        record = run_step(name,cmd,out,active,cwd=cwd)
        records.append(record)
        return record['passed']
    try:
        ready = run('gpu',['nvidia-smi'])
        ready = run('toolkit',['nvcc','--version']) and ready
        run('own_environment',[sys.executable,'-m','pip','freeze'])
        run('reference_environment',[args.reference_python,'-m','pip','freeze'],reference=True)
        run('compiler',['c++','--version'])
        run('cmake',['cmake','--version'])
        if ready and not args.skip_build:
            ready = run('configure',['cmake','-S',IMPL,'-B',out/'build',f'-DPython_EXECUTABLE={sys.executable}'])
            if ready:
                ready = run('build',['cmake','--build',out/'build','--parallel','2'])
        if ready:
            ready = run('probe',[sys.executable,'-c',PROBE])
        if ready:
            run('primitives',[sys.executable,'-m','pytest','needle_implementation/tests/cuda',
                'needle_implementation/tests/diamond','-m','not cpu_benchmark','-q','-ra','-p','no:cacheprovider',f'--junitxml={out/"primitives.xml"}'],test=True)
            run('state_ownership',[sys.executable,'-m','pytest','needle_implementation/tests/runtime/test_hardening.py',
                '-q','-ra','-p','no:cacheprovider',f'--junitxml={out/"state.xml"}'],test=True)
            collected = run('collect',[sys.executable,IMPL/'tools/diamond_acceptance.py','collect','--device','cuda','--out',out/'trace'])
            if collected:
                exported = run('oracle',[args.reference_python,IMPL/'tools/reference/export_acceptance.py',
                    '--trace',out/'trace','--out',out/'oracle'],reference=True)
                if exported:
                    run('numerics',[sys.executable,IMPL/'tools/diamond_acceptance.py','check',
                        '--trace',out/'trace','--oracle',out/'oracle','--out',out/'numerics'])
                run('runtime_parity',[sys.executable,IMPL/'tools/diamond_runtime_parity.py','--device','cuda',
                    '--acceptance-trace',out/'trace','--out',out/'runtime'])
            run('lifecycle',[sys.executable,IMPL/'tools/diamond_validate.py','--device','cuda','--out',out/'lifecycle'])
    except Exception:
        records.append(dict(name='runner_exception',passed=False,error=traceback.format_exc()))
    required = {'gpu','toolkit','probe','primitives','state_ownership','collect','oracle','numerics','runtime_parity','lifecycle'}
    names = {r['name'] for r in records}
    junit = {}
    for name,file in [('primitives','primitives.xml'),('state_ownership','state.xml')]:
        if (out/file).exists():
            try:
                junit[name] = summarize_junit(out/file)
            except Exception:
                junit[name] = dict(error=traceback.format_exc())
    executed = (junit.get('primitives',{}).get('executed_cuda_parameter_cases',0)>0
                and junit.get('primitives',{}).get('executed_cuda_kernel_cases',0)>0
                and junit.get('state_ownership',{}).get('executed_cuda_parameter_cases',0)>0)
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    paths = list((IMPL/'python/needle').rglob('*.py'))+list((IMPL/'src').glob('*'))
    paths += list((IMPL/'python/needle/backend_ndarray').glob('*.so'))
    paths += list((IMPL/'tools').rglob('*.py'))+list((IMPL/'tests').rglob('*.py'))
    paths += list((IMPL/'tools/colab').glob('*.txt'))+[IMPL/'CMakeLists.txt',ROOT/'docs/diamond/reference.lock.json']
    report = dict(schema_version=1,purpose='CUDA correctness only; diagnostic durations are not benchmark measurements',
        passed=required<=names and all(r['passed'] for r in records) and executed,
        missing_required_steps=sorted(required-names),cuda_tests_executed=executed,junit=junit,steps=records,
        commit=git('rev-parse','HEAD'),tracked_changes=git('status','--porcelain','--untracked-files=no'),
        platform=platform.platform(),python=sys.version,reference_python=str(args.reference_python),
        reference_device='CPU float32/float64 replay on identical CUDA-generated inputs',
        benchmark_performed=False,native_memory_measurement_performed=False,
        excluded_test_markers=['cpu_benchmark'],
        files_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if p.is_file()},
        limitations=['strict pixel/free-rollout equality is separately reported, not implied by tolerance acceptance',
                     'native device memory accounting, GPU timing and performance matrix are steps 4/5',
                     'one device/toolchain/checkpoint; full agent and distributed execution excluded'])
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['passed','missing_required_steps','cuda_tests_executed','junit']},indent=2),flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
