"""Correctness gates for executable fairness, result reservations and state ownership."""
import numpy as np
import pytest

import needle as ndl
from needle.backend_selection import BACKEND, array_api
from needle.runtime import (Component, Engine, EngineLimits, GenerationSettings, Graph, GraphNode,
    InputPart, Loop, Model, ModelConfig, Parallel, Request, RequestCancelled, Scheduler,
    SchedulerConfig, TensorBundle, Walk, WalkStep, to_tensor)
from needle.runtime.model import StateSpec
from needle.runtime.state import RequestState, StateError


class Gate(Component):
    def __init__(self):
        self.open = False
        self.calls = []

    def prepare_inputs(self, request_id, inputs, walk=None):
        if request_id == 'blocked' and not self.open:
            return None
        return super().prepare_inputs(request_id, inputs, walk)

    def forward(self, tensors, metas):
        self.calls.append(len(metas))
        return {'y': tensors['x']+1}


class FairModel(Model):
    def __init__(self):
        super().__init__(ModelConfig('fair'))
        self.a, self.z = Gate(), Gate()
        self.z.open = True

    nodes = ('a', 'z')

    def declare_graph(self):
        a = Loop('ticks', GraphNode('a', ['x'], ['y']), 20, carry={'y': 'x'}, outputs={'out': 'y'})
        z = Loop('ticks', GraphNode('z', ['x'], ['y']), 20, carry={'y': 'x'}, outputs={'out': 'y'})
        return Graph([Walk('a', a, {'out': 'out'}), Walk('z', z, {'out': 'out'}),
            Walk('parallel', Parallel([GraphNode('a', ['x'], {'y': 'ya'}),
                                      GraphNode('z', ['x'], {'y': 'yz'})]), {'ya': 'ya', 'yz': 'yz'})])

    def create_component(self, node, device, dtype):
        return getattr(self, node)

    def process_input(self, request):
        return TensorBundle({'x': to_tensor([[0.]])})

    def select_walks(self, request):
        return [WalkStep(request.input('walk').payload)]


def req(rid, walk='a', ticks=1):
    return Request('fair', {'walk': InputPart('text', walk)}, request_id=rid,
                   settings=GenerationSettings(loop_limits={} if walk == 'parallel' else {'ticks': ticks}))


@pytest.mark.parametrize('policy', ['oldest', 'round_robin'])
def test_fully_declined_node_cannot_starve_ready_peer(policy):
    model = FairModel()
    engine = Engine(model)
    scheduler = Scheduler(engine, SchedulerConfig(policy=policy))
    scheduler.submit(req('blocked', 'parallel'))
    scheduler.step()
    assert model.z.calls == [1]
    assert model.a.calls == []
    model.a.open = True
    scheduler.run_until_idle(max_rounds=10)
    engine.result('blocked')


def test_declined_head_cannot_lend_age_to_younger_executable_rows():
    model = FairModel()
    engine = Engine(model)
    scheduler = Scheduler(engine)
    scheduler.submit(req('blocked', ticks=20))
    scheduler.submit(req('peer', 'z', ticks=20))
    scheduler.step()
    scheduler.submit(req('younger', ticks=20))
    for _ in range(5):
        scheduler.step()
    assert len(model.z.calls) >= 2
    assert model.a.calls


def test_retained_bound_reserves_slots_for_all_active_completions():
    engine = Engine(FairModel(), limits=EngineLimits(max_active=4, max_retained=1))
    for i in range(4):
        engine.submit(req(str(i)))
    engine.run_until_idle()
    assert engine.stats()['retained'] == 1
    assert engine.stats()['active'] == 0
    assert engine.stats()['pending'] == 3
    for i in range(4):
        assert engine.stats()['retained'] <= 1
        engine.result(str(i))
        engine.run_until_idle()
    assert not any(engine.stats().values())


def test_pending_cancellation_waits_for_result_capacity_without_executing():
    model = FairModel()
    engine = Engine(model, limits=EngineLimits(max_active=4, max_retained=1))
    engine.submit(req('first'))
    engine.submit(req('cancel'))
    engine.run_until_idle()
    assert engine.cancel('cancel')
    assert engine.stats()['retained'] == 1
    assert engine.stats()['pending'] == 1
    engine.result('first')
    engine.run_until_idle()
    with pytest.raises(RequestCancelled):
        engine.result('cancel')
    assert model.a.calls == [1]
    assert not any(engine.stats().values())


def devices():
    if BACKEND == 'np':
        return [ndl.cpu()]
    return [ndl.cpu_numpy()]+([ndl.cpu()] if ndl.cpu().enabled() else [])


def overwrite(tensor, value):
    data = tensor.realize_cached_data()
    if isinstance(data, np.ndarray):
        data[...] = value
    else:
        data.fill(value)


@pytest.mark.parametrize('device', devices(), ids=str)
def test_state_snapshots_and_staged_inputs_cannot_mutate_committed_values(device, monkeypatch):
    initial = ndl.Tensor([[1.]], device=device, requires_grad=False)
    state = RequestState('r', [StateSpec('x', 'node', (1, 1))], {'x': initial}, device=device)
    overwrite(initial, 99)
    handle = state.handle('node')
    assert handle.read('x').numpy().item() == 1
    read = handle.read('x')
    overwrite(read, 88)
    assert state.value('x').numpy().item() == 1
    staged = ndl.Tensor([[2.]], device=device, requires_grad=False)
    handle.write('x', staged)
    overwrite(staged, 77)
    exposed = handle.staged['x']
    overwrite(exposed, 66)
    assert handle.read('x').numpy().item() == 2
    assert state.value('x').numpy().item() == 1
    state.commit([handle])
    assert state.value('x').numpy().item() == 2
    snapshot = state.snapshot()
    overwrite(snapshot['x'], 55)
    assert state.value('x').numpy().item() == 2
    with pytest.raises(StateError, match='earlier step'):
        handle.read('x')
    def forbidden(*args, **kwargs):
        raise AssertionError('host readback in compatible state path')
    with monkeypatch.context() as guard:
        guard.setattr(ndl.Tensor, 'numpy', forbidden)
        if BACKEND == 'nd':
            guard.setattr(array_api.NDArray, 'numpy', forbidden)
        fresh = state.handle('node')
        value = fresh.read('x')
        assert to_tensor(value, device, 'float32').device == device
        fresh.write('x', value+1)
        state.commit([fresh])
    assert state.value('x').numpy().item() == 3


def test_many_pending_cancellations_cannot_overfill_terminal_storage():
    engine = Engine(FairModel(), limits=EngineLimits(max_active=8, max_pending=6, max_retained=2))
    for i in range(6):
        engine.submit(req(str(i)))
    engine.admit()
    assert engine.stats()['active'] == 2
    for i in range(2, 6):
        assert engine.cancel(str(i))
    engine.run_until_idle()
    assert engine.stats()['retained'] == 2
    for i in range(6):
        if i < 2:
            engine.result(str(i))
        else:
            with pytest.raises(RequestCancelled):
                engine.result(str(i))
        engine.run_until_idle()
        assert engine.stats()['retained'] <= 2
        assert len(engine._reserved_results) <= 2
    assert not any(engine.stats().values())
    assert engine._pending_cancelled == set()


@pytest.mark.parametrize('device', devices(), ids=str)
def test_history_and_read_only_shared_values_are_snapshots(device):
    tensor = ndl.Tensor([[3.]], device=device, requires_grad=False)
    specs = [StateSpec('history', 'node', (1, 1), capacity=2),
             StateSpec('shared', 'node', (1, 1), lifetime='shared', intent='read')]
    state = RequestState('r', specs, {'history': [tensor]}, shared={'shared': tensor}, device=device)
    handle = state.handle('node')
    history = handle.read('history')
    overwrite(history[0], 8)
    history.clear()
    shared = handle.read('shared')
    overwrite(shared, 9)
    assert handle.read('history')[0].numpy().item() == 3
    assert tensor.numpy().item() == 3
    with pytest.raises(StateError, match='read-only'):
        handle.write('shared', tensor)
    handle.append('history', tensor+1)
    state.commit([handle])
    assert [v.numpy().item() for v in state.value('history')] == [3, 4]


@pytest.mark.parametrize('value', [True, 1.5, 0, -1])
def test_result_capacity_requires_a_positive_integer(value):
    with pytest.raises(ValueError):
        EngineLimits(max_retained=value)


def test_mutation_before_failed_forward_does_not_corrupt_retry():
    class Mutator(Gate):
        attempts = 0
        def forward_with_state(self, tensors, metas, states):
            self.attempts += 1
            read = states[0].read('state')
            overwrite(read, 99)
            states[0].write('state', to_tensor([[3.]]))
            if self.attempts == 1:
                raise RuntimeError('fail after mutating snapshot and staging')
            return {'y': states[0].read('state')}
    class ModelWithState(FairModel):
        def __init__(self):
            super().__init__()
            self.a = Mutator()
        def declare_state(self):
            return [StateSpec('state', 'a', (1, 1))]
        def initial_state(self, request):
            return {'state': to_tensor([[1.]])}
    engine = Engine(ModelWithState(), limits=EngineLimits(max_attempts=2))
    engine.submit(req('retry'))
    engine.step()
    assert engine.state_of('retry')['state'].numpy().item() == 1
    engine.run_until_idle()
    assert engine.result('retry')['out'].numpy().item() == 3


def test_state_reset_failure_is_atomic():
    state = RequestState('r', [StateSpec('x', 'node', (1, 1)),
        StateSpec('scratch', 'node', (-1,), lifetime='step')],
        {'x': [[1.]], 'scratch': [0.]})
    handle = state.handle('node')
    handle.write('x', to_tensor([[2.]]))
    with pytest.raises(StateError, match='wildcard'):
        state.commit([handle])
    assert state.version == 0
    assert state.value('x').numpy().item() == 1


def test_shared_state_input_is_owned_once_by_engine():
    class SharedModel(FairModel):
        def declare_state(self):
            return [StateSpec('w', 'a', (1, 1), lifetime='shared', intent='read')]
    supplied = to_tensor([[1.]])
    engine = Engine(SharedModel(), shared_state={'w': supplied})
    overwrite(supplied, 99)
    engine.submit(req('one'))
    engine.admit()
    handle = engine._active['one'].state.handle('a')
    assert handle.read('w').numpy().item() == 1
