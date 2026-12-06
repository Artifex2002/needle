"""Device-specific numerical acceptance tools; plain-array oracle comparisons, no ML framework."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights
from needle.models.diamond.sampling import EulerSampler
from reference.fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[2]


def comparison(actual, ref32, ref64):
    if not (actual.shape == ref32.shape == ref64.shape) or not all(np.isfinite(v).all() for v in (actual, ref32, ref64)):
        return dict(passed=False, reason='shape or finite-value contract')
    actual, ref32, ref64 = (v.astype('float64') for v in (actual, ref32, ref64))
    base = 1e-5+1e-4*np.abs(ref64)
    budget = base+np.abs(ref32-ref64)
    error = np.abs(actual-ref64)
    return dict(passed=bool((error <= budget).all()), maximum_error=float(error.max()),
                maximum_budget=float(budget.max()), outside_budget=int((error > budget).sum()),
                strict32_pass=bool(np.allclose(actual, ref32, rtol=1e-4, atol=1e-5)))


def quantized_check(actual, quantized, ref32, ref64, q32):
    if not all(np.isfinite(v).all() for v in (actual, quantized, ref32, ref64, q32)):
        return dict(passed=False, reason='nonfinite prediction')
    if not all(v.shape == actual.shape for v in (quantized, ref32, ref64, q32)):
        return dict(passed=False, reason='shape mismatch')
    budget = 1e-5+1e-4*np.abs(ref64)+np.abs(ref32-ref64)
    lower = np.floor((np.clip(ref64-budget, -1, 1)+1)*127.5)
    upper = np.floor((np.clip(ref64+budget, -1, 1)+1)*127.5)
    scaled = (quantized.astype('float64')+1)*127.5
    code = np.rint(scaled)
    if ((quantized < -1).any() or (quantized > 1).any()
            or not np.allclose(scaled,code,rtol=0,atol=1e-4)):
        return dict(passed=False, reason='prediction outside uint8 grid')
    reference_code = np.rint((q32.astype('float64')+1)*127.5)
    difference = np.abs(code-reference_code)
    okay = ((code >= lower) & (code <= upper) & (difference <= 1))
    return dict(passed=bool(okay.all() and (budget < 2/255).all()),
                different_codes=int((difference != 0).sum()), max_code_difference=int(difference.max()),
                outside_interval=int((~okay).sum()), max_budget=float(budget.max()),
                strict_codes_equal=bool((difference == 0).all()))


def collect(args):
    fixture = verify_directory(ROOT/'docs/diamond/fixtures')
    inputs_manifest = verify_directory(ROOT/'docs/diamond/fixtures/acceptance')
    cfg = fixture['denoiser_config']
    if args.device == 'cuda' and (BACKEND != 'nd' or not ndl.cuda().enabled()):
        raise RuntimeError('CUDA explicitly requested but compiled backend is unavailable')
    device = ndl.cuda() if args.device == 'cuda' else ndl.cpu()
    model = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'], cfg['sigma_offset_noise']), device)
    weights = ROOT/'.reference/diamond/fixtures'
    load_weights(model, weights/'weights.needle.npz', weights/'manifest.json')
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    sampler = EulerSampler(model)
    with np.load(ROOT/'docs/diamond/fixtures/acceptance/arrays.npz') as archive:
        host = {name: archive[name].copy() for name in archive.files}
    arrays, traces = {}, []
    original_denoise, original_wrap = model.denoise, model.wrap_model_output
    running = {}
    def wrapped(noisy, raw, cs):
        running['raw'] = raw
        running['combined'] = cs.c_skip.broadcast_to(noisy.shape)*noisy+cs.c_out.broadcast_to(noisy.shape)*raw
        return original_wrap(noisy, raw, cs)
    def recorded(noisy, sigma, history, actions):
        running.clear()
        result = original_denoise(noisy, sigma, history, actions)
        traces.append(dict(noisy=noisy, sigma=sigma, history=history, actions=actions,
                           raw=running['raw'], combined=running['combined'], quantized=result))
        return result
    model.wrap_model_output, model.denoise = wrapped, recorded
    def tensor(value):
        return ndl.Tensor(value, device=device, requires_grad=False)
    def forbidden(*unused):
        raise AssertionError('host readback inside rollout')
    for case in inputs_manifest['cases']:
        name = case['name']
        print(f'Collecting {BACKEND} own rollout {name}: {case["frames"]} frames', flush=True)
        history = host[name+'/history_uint8'].astype('float32')/255*2-1
        traces.clear()
        with ExitStack() as stack:
            stack.enter_context(patch.object(ndl.Tensor, 'numpy', forbidden))
            if BACKEND == 'nd':
                stack.enter_context(patch.object(array_api.NDArray, 'numpy', forbidden))
            result = sampler.rollout(tensor(history[None]), tensor(host[name+'/actions'][None]),
                tensor(host[name+'/next_actions'][:, None]), tensor(host[name+'/noise'][:, None]))
        for index, trace in enumerate(traces):
            for key, value in trace.items():
                arrays[f'{name}/step{index}/{key}'] = value.numpy().copy()
        for index, record in enumerate(result.frames):
            arrays[f'{name}/frame{index}'] = record.sample.frame.numpy().copy()
        arrays[name+'/final_history'] = result.final_history.numpy().copy()
    args.out.mkdir(parents=True)
    manifest = dict(source=fixture['source'], checkpoint=fixture['checkpoint'], backend=BACKEND, device=str(device),
        cases=inputs_manifest['cases'], input_manifest_sha256=hashlib.sha256((ROOT/'docs/diamond/fixtures/acceptance/manifest.json').read_bytes()).hexdigest(),
        host_readback_guard='passed', archives={'arrays.npz':write_arrays(args.out/'arrays.npz', arrays)})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')



def protocol_check(own, cases, host, sigmas):
    checks = {}
    for case in cases:
        name = case['name']
        history = (host[name+'/history_uint8'].astype('float32')/255*2-1)[None]
        actions = host[name+'/actions'][None].copy()
        okay = True
        for frame in range(case['frames']):
            actions[:,-1] = host[name+'/next_actions'][frame]
            for step in range(3):
                prefix = f'{name}/step{frame*3+step}'
                okay &= np.array_equal(own[prefix+'/history'],history.reshape(1,12,64,64))
                okay &= np.array_equal(own[prefix+'/actions'],actions)
                okay &= np.array_equal(own[prefix+'/sigma'],sigmas[step])
                if step == 0:
                    okay &= np.array_equal(own[prefix+'/noisy'],host[name+'/noise'][frame][None])
            history = np.concatenate([history[:,1:],own[f'{name}/frame{frame}'][:,None]],axis=1)
            actions = np.roll(actions,-1,axis=1)
        okay &= np.array_equal(history,own[name+'/final_history'])
        checks[name] = bool(okay)
    return checks


def check(args):
    own_manifest = verify_directory(args.trace)
    oracle = verify_directory(args.oracle)
    trace_hash = hashlib.sha256((args.trace/'manifest.json').read_bytes()).hexdigest()
    if (own_manifest['source'] != oracle['source'] or own_manifest['checkpoint'] != oracle['checkpoint']
            or trace_hash != oracle['trace_manifest_sha256']):
        raise ValueError('reference provenance mismatch')
    with np.load(args.trace/'arrays.npz') as archive:
        own = {key:archive[key].copy() for key in archive.files}
    with np.load(args.oracle/'arrays.npz') as archive:
        reference = {key:archive[key].copy() for key in archive.files}
    verify_directory(ROOT/'docs/diamond/fixtures')
    verify_directory(ROOT/'docs/diamond/fixtures/acceptance')
    if own_manifest['input_manifest_sha256'] != hashlib.sha256((ROOT/'docs/diamond/fixtures/acceptance/manifest.json').read_bytes()).hexdigest():
        raise ValueError('input fixture provenance mismatch')
    with np.load(ROOT/'docs/diamond/fixtures/acceptance/arrays.npz') as archive:
        host = {key:archive[key].copy() for key in archive.files}
    with np.load(ROOT/'docs/diamond/fixtures/expected.b1.npz') as archive:
        sigmas = archive['sigmas'].copy()
    protocols = protocol_check(own,own_manifest['cases'],host,sigmas)
    checks = {}
    for case in own_manifest['cases']:
        for index in range(case['frames']*3):
            prefix = f'{case["name"]}/step{index}'
            checks[prefix] = dict(raw=comparison(own[prefix+'/raw'],reference['float32/'+prefix+'/raw'],reference['float64/'+prefix+'/raw']),
                combined=comparison(own[prefix+'/combined'],reference['float32/'+prefix+'/combined'],reference['float64/'+prefix+'/combined']),
                quantized=quantized_check(own[prefix+'/combined'],own[prefix+'/quantized'],reference['float32/'+prefix+'/combined'],
                    reference['float64/'+prefix+'/combined'],reference['float32/'+prefix+'/quantized']))
    free_rollouts = {}
    for case in own_manifest['cases']:
        for frame in range(case['frames']):
            key = f'{case["name"]}/frame{frame}'
            a, b = own[key], reference['free/'+key]
            diff = np.abs(a.astype('float64')-b.astype('float64'))
            free_rollouts[key] = dict(exact=bool(np.array_equal(a,b)), different_values=int((a != b).sum()), max_abs=float(diff.max()))
    report = dict(protocol_checks=protocols, free_rollouts_diagnostic=free_rollouts, policy='docs/diamond/numerical_acceptance.md', backend=own_manifest['backend'], device=own_manifest.get('device','cpu()'),
        scope='identical-input reference replay on own eight-frame rollout states; no reference substitution',
        cases=own_manifest['cases'], checks=checks, passed=all(protocols.values()) and all(v['passed'] for c in checks.values() for v in c.values()),
        strict32_raw_failures=sum(not c['raw'].get('strict32_pass',False) for c in checks.values()),
        strict_quantized_calls_differ=sum(not c['quantized'].get('strict_codes_equal',False) for c in checks.values()),
        different_quantized_values=sum(c['quantized'].get('different_codes',0) for c in checks.values()),
        trace_manifest_sha256=hashlib.sha256((args.trace/'manifest.json').read_bytes()).hexdigest(),
        oracle_manifest_sha256=hashlib.sha256((args.oracle/'manifest.json').read_bytes()).hexdigest())
    args.out.mkdir(parents=True)
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('checks','cases','free_rollouts_diagnostic')},indent=2))
    if not report['passed']:
        print(json.dumps({k:v for k,v in checks.items() if not all(c['passed'] for c in v.values())},indent=2))
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['collect','check'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--oracle', type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    if args.mode == 'check' and (args.trace is None or args.oracle is None):
        parser.error('check requires --trace and --oracle')
    (collect if args.mode == 'collect' else check)(args)


if __name__ == '__main__':
    main()
