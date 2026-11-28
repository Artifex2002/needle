"""Nested DIAMOND runtime loops against standalone Needle execution."""
from dataclasses import replace

import numpy as np
import pytest

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.models.diamond import Denoiser, DenoiserConfig, InnerModelConfig, load_weights, named_tensors
from needle.models.diamond.rollout import DiamondRolloutModel
from needle.models.diamond.sampling import EulerSampler, SamplerConfig
from needle.runtime import Engine, GenerationSettings, InputPart, Request, RequestCancelled, SerialExecutor


def devices():
    if BACKEND == 'np':
        return [ndl.cpu()]
    return [ndl.cpu_numpy()]+([ndl.cpu()] if ndl.cpu().enabled() else [])


@pytest.fixture(params=devices(), ids=str)
def module(request, tmp_path):
    cfg = InnerModelConfig(img_channels=1, num_steps_conditioning=2, cond_channels=8,
                           depths=(1,), channels=(8,), attn_depths=(0,), image_size=8)
    model = Denoiser(DenoiserConfig(cfg), request.param)
    rng = np.random.default_rng(441)
    values = {name: (rng.normal(size=t.shape)*.08).astype('float32') for name, t in named_tensors(model).items()}
    path = tmp_path/'weights.npz'
    np.savez_compressed(path, **values)
    load_weights(model, path)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def request_for(index, frames=2, steps=3):
    rng = np.random.default_rng(1729+index)
    inputs = dict(history=rng.uniform(-1, 1, (2, 1, 8, 8)).astype('float32'),
                  actions=np.array([0, 1]), next_actions=rng.integers(0, 4, frames),
                  noises=rng.normal(size=(frames, 1, 8, 8)).astype('float32'))
    return Request('diamond_rollout', {name: InputPart('array', value) for name, value in inputs.items()},
        request_id=f'diamond-{index}', settings=GenerationSettings(loop_limits={'rollout': frames, 'denoise': steps}))


def standalone(module, request):
    device = module.inner_model.conv_in.weight.device
    def tensor(value):
        return ndl.Tensor(value, device=device, requires_grad=False)
    steps = request.settings.loop_limits['denoise']
    return EulerSampler(module, SamplerConfig(num_steps_denoising=steps)).rollout(
        tensor(request.input('history').payload[None]), tensor(request.input('actions').payload[None].astype('float32')),
        tensor(request.input('next_actions').payload[:, None].astype('float32')),
        tensor(request.input('noises').payload[:, None]))


def assert_result(result, expected):
    np.testing.assert_array_equal(result['final_frame'].numpy(), expected.frames[-1].sample.frame.numpy())
    np.testing.assert_array_equal(result['final_history'].numpy(), expected.final_history.numpy())
    np.testing.assert_array_equal(result['final_actions'].numpy(), expected.final_actions.numpy())
    assert all(not value.requires_grad and value.op is None for value in result.values())


@pytest.mark.parametrize('frames,steps', [(1, 1), (2, 2), (3, 3)])
def test_serial_graph_matches_standalone(module, frames, steps, monkeypatch):
    request = request_for(1, frames, steps)
    expected = standalone(module, request)
    adapter = DiamondRolloutModel(module, max_frames=3, max_denoise_steps=3)
    executor = SerialExecutor(adapter)
    def forbidden(*args, **kwargs):
        raise AssertionError('host tensor read in graph execution')
    with monkeypatch.context() as guard:
        guard.setattr(ndl.Tensor, 'numpy', forbidden)
        if BACKEND == 'nd':
            guard.setattr(array_api.NDArray, 'numpy', forbidden)
        result = executor.run(request)
    assert_result(result, expected)
    assert executor.store.get('denoise_step').module is module
    assert adapter.declare_state() == []


def test_mixed_step_batch_and_frame_emission(module, monkeypatch):
    requests = [request_for(10, 3, 3), request_for(11, 2, 2)]
    expected = {r.request_id: standalone(module, r) for r in requests}
    adapter = DiamondRolloutModel(module, max_frames=3, max_denoise_steps=3)
    emitted = {r.request_id: [] for r in requests}
    def committed(request, node, output):
        frame = adapter.stream(request, node, output)
        if frame is not None:
            emitted[request.request_id].append(frame)
    engine = Engine(adapter, on_commit=committed)
    for request in requests:
        engine.submit(request)
    engine.admit()
    def execute(rid, node):
        task = next(t for t in engine.ready_tasks() if t.request_id == rid and t.node == node)
        engine.execute([task])
    first, second = (r.request_id for r in requests)
    execute(first, 'init_frame')
    execute(first, 'denoise_step')
    execute(second, 'init_frame')
    tasks = [t for t in engine.ready_tasks() if t.node == 'denoise_step']
    assert len(tasks) == 2
    prepared = engine.prepare(tasks)
    sigmas = [p.inputs.bundle['active_schedule'].numpy()[0, 0] for p in prepared]
    assert sigmas[0] != sigmas[1]
    def forbidden(*args, **kwargs):
        raise AssertionError('host tensor read in batched graph execution')
    with monkeypatch.context() as guard:
        guard.setattr(ndl.Tensor, 'numpy', forbidden)
        if BACKEND == 'nd':
            guard.setattr(array_api.NDArray, 'numpy', forbidden)
        engine.execute_prepared(prepared)
        while engine.step():
            pass
    for request in requests:
        rid = request.request_id
        assert_result(engine.result(rid), expected[rid])
        assert len(emitted[rid]) == request.settings.loop_limits['rollout']
        for actual, frame in zip(emitted[rid], expected[rid].frames):
            np.testing.assert_array_equal(actual.numpy(), frame.sample.frame.numpy())
            assert not actual.requires_grad and actual.op is None


def test_cancel_does_not_contaminate_other_request(module):
    adapter = DiamondRolloutModel(module, max_frames=3, max_denoise_steps=3)
    engine = Engine(adapter)
    cancelled, survivor = request_for(20), request_for(21)
    expected = standalone(module, survivor)
    engine.submit(cancelled)
    engine.submit(survivor)
    engine.admit()
    engine.step()
    engine.cancel(cancelled.request_id)
    while engine.step():
        pass
    with pytest.raises(RequestCancelled):
        engine.result(cancelled.request_id)
    assert_result(engine.result(survivor.request_id), expected)


@pytest.mark.parametrize('limits', [{'rollout': 4}, {'denoise': 4}, {'denoise': True}, {'unknown': 1}])
def test_invalid_limits(module, limits):
    adapter = DiamondRolloutModel(module, max_frames=3, max_denoise_steps=3)
    request = replace(request_for(1), settings=GenerationSettings(loop_limits=limits))
    with pytest.raises(ValueError):
        SerialExecutor(adapter).run(request)


def test_single_frame_single_step_deployment_and_output_selection(module):
    adapter = DiamondRolloutModel(module, max_frames=1, max_denoise_steps=1,
                                   sampler=SamplerConfig(num_steps_denoising=1))
    request = request_for(30, 1, 1)
    expected = standalone(module, request)
    result = SerialExecutor(adapter).run(replace(request, outputs=('final_frame',)))
    assert set(result) == {'final_frame'}
    np.testing.assert_array_equal(result['final_frame'].numpy(), expected.frames[-1].sample.frame.numpy())


def test_real_model_harness_spec(module):
    from needle.harness.diamond import diamond_spec
    from needle.harness.validation import ValidationConfig, validate
    spec = diamond_spec(module, max_frames=3, max_denoise_steps=3, default_frames=2)
    cfg = ValidationConfig(n_requests=4, max_active=2, permutations=1, require_batching=True,
        loop_limit_choices={'rollout': [1, 2], 'denoise': [1, 2, 3]}, memory_waves=2, memory_wave_size=3)
    report = validate(spec, cfg)
    assert report.passed, report.format()


def test_benchmark_counts_real_denoiser_work_and_streams_first_frame(module):
    from needle.harness.bench import BenchConfig, run_benchmark
    from needle.harness.diamond import diamond_spec
    from needle.harness.workloads import equal
    spec = diamond_spec(module, max_frames=3, max_denoise_steps=3, default_frames=2)
    report = run_benchmark(spec, [equal(spec, 2)], BenchConfig(max_active=2, warmup=0, repeats=2))
    for run in report.runs:
        assert run.agree
        for summary in run.repeats:
            assert summary['outputs'] == 4
            assert summary['evals'] == 12
            assert summary['work_counts_match']
    serial = report.get('equal', 'serial_graph').summary
    assert serial['forwards'] == 20
    assert serial['eval_forwards'] == 12
    assert all(r['first_output'] < r['finished'] for r in report.get('equal', 'handwritten').records)
