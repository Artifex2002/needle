"""Device-specific full-runtime DIAMOND correctness; intentionally not timing instrumentation."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import Denoiser, DenoiserConfig, DiamondRolloutModel, InnerModelConfig, load_weights
from needle.models.diamond.sampling import EulerSampler, SamplerConfig
from needle.runtime import Engine, GenerationSettings, InputPart, Request, Scheduler, SchedulerConfig, SerialExecutor
from reference.fixture_io import verify_directory, write_arrays

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--acceptance-trace', type=Path, help='use the real eight-frame acceptance cases')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be new')
    baseline = verify_directory(ROOT/'docs/diamond/fixtures')
    cfg = baseline['denoiser_config']
    if args.device == 'cuda' and (BACKEND != 'nd' or not ndl.cuda().enabled()):
        raise RuntimeError('CUDA explicitly requested but compiled backend is unavailable')
    device = ndl.cuda() if args.device == 'cuda' else ndl.cpu()
    module = Denoiser(DenoiserConfig(InnerModelConfig(**cfg['inner_model']), cfg['sigma_data'], cfg['sigma_offset_noise']), device)
    cache = ROOT/'.reference/diamond/fixtures'
    weight_manifest = verify_directory(cache)
    load_weights(module, cache/'weights.needle.npz', cache/'manifest.json')
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad = False
    with np.load(ROOT/'docs/diamond/fixtures/inputs.npz') as archive:
        inputs = {key: archive[key].copy() for key in archive.files}
    if args.acceptance_trace is not None:
        trace_manifest = verify_directory(args.acceptance_trace)
        if (trace_manifest.get('device','cpu()') != str(device)
                or trace_manifest['source'] != baseline['source']
                or trace_manifest['checkpoint'] != baseline['checkpoint']):
            raise ValueError('acceptance trace must match the selected device and pinned reference')
        with np.load(ROOT/'docs/diamond/fixtures/acceptance/arrays.npz') as archive:
            acceptance = {k:archive[k].copy() for k in archive.files}
        with np.load(args.acceptance_trace/'arrays.npz') as archive:
            saved = {k:archive[k].copy() for k in archive.files}
        inputs = dict(history_uint8=np.stack([acceptance[f'real{i}/history_uint8'] for i in range(2)]),
            actions=np.stack([acceptance[f'real{i}/actions'] for i in range(2)]),
            next_actions=np.stack([acceptance[f'real{i}/next_actions'] for i in range(2)],axis=1),
            frame_noise=np.stack([acceptance[f'real{i}/noise'] for i in range(2)],axis=1))
    limits = [(0,8,3),(1,8,3)] if args.acceptance_trace is not None else [(0,3,3),(1,2,2)]
    requests, expected = [], {}
    for row, frames, steps in limits:
        host = dict(history=inputs['history_uint8'][row].astype('float32')/255*2-1,
                    actions=inputs['actions'][row], next_actions=inputs['next_actions'][:frames, row],
                    noises=inputs['frame_noise'][:frames, row])
        request = Request('diamond_rollout', {key: InputPart('array', value) for key, value in host.items()},
            request_id=f'fixture-{row}', settings=GenerationSettings(loop_limits={'rollout': frames, 'denoise': steps}))
        requests.append(request)
        def tensor(value):
            return ndl.Tensor(value, device=device, requires_grad=False)
        if args.acceptance_trace is not None:
            from types import SimpleNamespace
            expected[request.request_id] = SimpleNamespace(
                frames=[SimpleNamespace(sample=SimpleNamespace(frame=tensor(saved[f'real{row}/frame{f}']))) for f in range(frames)],
                final_history=tensor(saved[f'real{row}/final_history']),
                final_actions=None)
            # Action history cycles: replace last, then rotate left, once per frame.
            actions = host['actions'].copy()
            for action in host['next_actions']:
                actions[-1] = action
                actions = np.roll(actions,-1)
            expected[request.request_id].final_actions = tensor(actions[None].astype('float32'))
            continue
        print(f'{device} standalone request {row}: {frames} frames, {steps} steps', flush=True)
        result = EulerSampler(module, SamplerConfig(num_steps_denoising=steps)).rollout(
            tensor(host['history'][None]), tensor(host['actions'][None].astype('float32')),
            tensor(host['next_actions'][:, None].astype('float32')), tensor(host['noises'][:, None]))
        expected[request.request_id] = result
    adapter = DiamondRolloutModel(module, max_frames=max(f for _,f,_ in limits), max_denoise_steps=3)
    serial = SerialExecutor(adapter)
    checks, arrays = {}, {}
    def compare_result(prefix, result, expected_rollout):
        want = dict(final_frame=expected_rollout.frames[-1].sample.frame,
                    final_history=expected_rollout.final_history, final_actions=expected_rollout.final_actions)
        for name, value in result.items():
            a, b = value.numpy(), want[name].numpy()
            arrays[prefix+'/'+name] = a.copy()
            checks[prefix+'/'+name] = dict(exact=bool(np.array_equal(a, b)),
                max_abs=float(np.abs(a.astype('float64')-b.astype('float64')).max()),
                detached=not value.requires_grad and value.op is None)
    def forbidden(*unused):
        raise AssertionError('device-to-host read inside full runtime')
    emitted = {request.request_id: [] for request in requests}
    def committed(request, node, outputs):
        frame = adapter.stream(request, node, outputs)
        if frame is not None:
            emitted[request.request_id].append(frame)
    print('Running full serial graph and continuous scheduler with host reads forbidden...', flush=True)
    engine = Engine(adapter, on_commit=committed)
    scheduler = Scheduler(engine, SchedulerConfig(max_batch_requests=2))
    with ExitStack() as stack:
        stack.enter_context(patch.object(ndl.Tensor, 'numpy', forbidden))
        if BACKEND == 'nd':
            stack.enter_context(patch.object(array_api.NDArray, 'numpy', forbidden))
        serial_results = {request.request_id: serial.run(request) for request in requests}
        for request in requests:
            scheduler.submit(request)
        scheduler.run_until_idle()
        scheduled_results = {request.request_id: engine.result(request.request_id) for request in requests}
    for request in requests:
        rid = request.request_id
        compare_result('serial/'+rid, serial_results[rid], expected[rid])
        compare_result('scheduler/'+rid, scheduled_results[rid], expected[rid])
        count = request.settings.loop_limits['rollout']
        checks['streams/'+rid+'/count'] = dict(exact=len(emitted[rid]) == count, detached=True)
        for index, value in enumerate(emitted[rid]):
            name = f'streams/{rid}/{index}'
            arrays[name] = value.numpy().copy()
            checks[name] = dict(exact=bool(np.array_equal(arrays[name], expected[rid].frames[index].sample.frame.numpy())),
                               detached=not value.requires_grad and value.op is None)
    traces = list(scheduler.traces)
    denoiser_traces = [trace for trace in traces if trace.node == 'denoise_step']
    evals = sum(trace.rows for trace in denoiser_traces)
    checks['work_accounting'] = dict(exact=evals == sum(f*s for _,f,s in limits) and sum(map(len, emitted.values())) == sum(f for _,f,_ in limits), detached=True)
    checks['real_batch_formed'] = dict(exact=any(trace.size > 1 for trace in denoiser_traces), detached=True)
    report = dict(purpose='device-specific full-runtime correctness, not a benchmark', backend=BACKEND, device=str(device),
        source=baseline['source'], checkpoint_sha256=weight_manifest['checkpoint_sha256'],
        python=sys.version, numpy=np.__version__, platform=platform.platform(), host_readback_guard='passed',
        request_limits=[dict(request_id=r.request_id, **r.settings.loop_limits) for r in requests],
        frame_count=sum(map(len, emitted.values())), denoiser_row_evaluations=evals,
        maximum_denoiser_batch=max(trace.size for trace in denoiser_traces),
        scheduler_batches=[dict(node=t.node, requests=list(t.request_ids), iterations=t.iterations) for t in traces],
        checks=checks, passed=all(c['exact'] and c['detached'] for c in checks.values()),
        sources_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT/'needle_implementation/python/needle/models/diamond').glob('*.py'))})
    args.out.mkdir(parents=True)
    report['arrays'] = write_arrays(args.out/'arrays.npz', arrays)
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('passed', 'frame_count', 'denoiser_row_evaluations', 'maximum_denoiser_batch')}))
    if not report['passed']:
        print(json.dumps({name: check for name, check in checks.items() if not check['exact'] or not check['detached']}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
