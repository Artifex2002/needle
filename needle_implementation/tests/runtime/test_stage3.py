"""Stage 3: engine, runtime-owned state and request lifecycle.

Exit criterion: interleaved stateful requests match isolated execution, and
long-running requests stay bounded in memory.
"""
import numpy as np
import pytest

from needle.runtime import (
    Component, Engine, EngineFull, EngineLimits, GenerationSettings, Graph,
    GraphNode, InputPart, Loop, Model, ModelConfig, Request, RequestCancelled,
    RequestFailed, RequestStatus, StateError, TensorBundle, Walk, WalkStep,
    to_tensor,
)
from needle.runtime.model import StateSpec


def scalar(v):
    return to_tensor(np.array([[v]], dtype="float32"))


class Accumulate(Component):
    """y = x + total, where total is per-request state that accumulates x.

    Also keeps a bounded history of the last 3 inputs and a step-lifetime
    scratch value, so isolation, commits and bounds are all observable.
    """

    def __init__(self):
        self.calls = 0
        self.fail_when = None      # callable(meta, attempt_calls) -> bool
        self.decline_when = None   # callable(request_id) -> bool
        self.bad_access = None     # name of a misuse to perform

    def prepare_inputs(self, request_id, inputs, walk=None):
        if self.decline_when is not None and self.decline_when(request_id):
            return None
        return super().prepare_inputs(request_id, inputs, walk)

    def forward(self, tensors, metas):  # pragma: no cover - engine always passes state
        raise AssertionError("stateful component called without state")

    def forward_with_state(self, tensors, metas, states):
        self.calls += 1
        x = tensors["x"].numpy()
        ys = []
        for i, handle in enumerate(states):
            if self.bad_access == "foreign":
                handle.read("other")
            if self.bad_access == "write_history":
                handle.write("hist", scalar(0))
            if self.bad_access == "bad_shape":
                handle.write("total", to_tensor(np.zeros((2, 2), dtype="float32")))
            assert handle.read("scratch").numpy().item() == 0.0, "scratch must reset each step"
            handle.write("scratch", scalar(1))
            total = handle.read("total").numpy() + x[i:i + 1]
            handle.write("total", to_tensor(total))
            handle.append("hist", to_tensor(x[i:i + 1]))
            ys.append(x[i:i + 1] + total)
        # fail *after* staging writes: the engine must still discard them
        if self.fail_when is not None and self.fail_when(metas, self.calls):
            raise RuntimeError("injected failure")
        return {"y": to_tensor(np.concatenate(ys, axis=0))}


class Passthrough(Component):
    def forward(self, tensors, metas):
        return {"z": tensors["z"]}


class Counter(Model):
    def __init__(self, max_iters=1000):
        super().__init__(ModelConfig("counter"))
        self.acc = Accumulate()
        body = GraphNode("acc", {"x": "x"}, {"y": "y"})
        loop = Loop("tick", body, max_iters, carry={"y": "x"}, outputs={"out": "y"})
        self.graph = Graph([Walk("run", loop, {"y": "out"})])

    @property
    def nodes(self):
        return ("acc", "other")

    def declare_graph(self):
        return self.graph

    def declare_state(self):
        return [
            StateSpec("total", owner="acc", shape=(1, 1)),
            StateSpec("hist", owner="acc", shape=(1, 1), capacity=3),
            StateSpec("scratch", owner="acc", shape=(1, 1), lifetime="step"),
            StateSpec("other", owner="other", shape=(1, 1)),
        ]

    def initial_state(self, request):
        start = request.settings.extra.get("start_total")
        return {} if start is None else {"total": scalar(start)}

    def create_component(self, node, device, dtype):
        return self.acc if node == "acc" else Passthrough()

    def process_input(self, request):
        return TensorBundle({"x": scalar(request.inputs["x"].payload)},
                            {"tag": request.request_id})

    def select_walks(self, request):
        return [WalkStep("run")]

    def postprocess(self, request, outputs):
        return outputs["y"].numpy().item()


def req(x, ticks, rid=None, **extra):
    return Request("counter", {"x": InputPart("number", x)}, request_id=rid or "",
                   settings=GenerationSettings(loop_limits={"tick": ticks}, extra=extra))


def isolated(x, ticks, **extra):
    engine = Engine(Counter())
    rid = engine.submit(req(x, ticks, **extra))
    engine.run_until_idle()
    return engine.result(rid)


def reference(x, ticks, start=0.0):
    total = start
    for _ in range(ticks):
        total += x
        x = x + total
    return x


# ------------------------------------------------------------------ exit criterion
def test_interleaved_stateful_requests_match_isolated_execution():
    specs = [(1.0, 4), (2.0, 2), (-1.0, 5), (0.5, 3)]
    events = []
    engine = Engine(Counter(), limits=EngineLimits(max_active=4),
                    on_event=lambda e: events.append(e))
    ids = [engine.submit(req(x, t)) for x, t in specs]
    engine.run_until_idle()
    for rid, (x, t) in zip(ids, specs):
        assert engine.result(rid) == pytest.approx(isolated(x, t))
        assert isolated(x, t) == pytest.approx(reference(x, t))
    steps = [e.request_id for e in events if e.kind == "step"]
    assert steps[:4] == ids, "round-robin must interleave requests"


def test_batched_group_matches_isolated_and_commits_each_request_state():
    engine = Engine(Counter(), limits=EngineLimits(max_active=3))
    specs = [(1.0, 3), (3.0, 3), (5.0, 3)]
    ids = [engine.submit(req(x, t)) for x, t in specs]
    engine.admit()
    for _ in range(3):
        tasks = engine.ready_tasks()
        assert [t.request_id for t in tasks] == ids
        assert engine.execute(tasks) == ids  # one forward for all three
    assert engine.model.acc.calls == 3
    for rid, (x, t) in zip(ids, specs):
        assert engine.result(rid) == pytest.approx(reference(x, t))


def test_initial_state_is_applied_at_admission():
    assert isolated(1.0, 2, start_total=10.0) == pytest.approx(reference(1.0, 2, start=10.0))


# ------------------------------------------------------------ transactional commit
def test_failed_forward_leaves_state_and_cursor_unchanged_then_retry_succeeds():
    engine = Engine(Counter(), limits=EngineLimits(max_attempts=2))
    model = engine.model
    rid = engine.submit(req(1.0, 3))
    engine.step()  # tick 0 commits
    before = {k: (v.numpy().tolist() if not isinstance(v, list) else [h.numpy().tolist() for h in v])
              for k, v in engine.state_of(rid).items()}
    model.acc.fail_when = lambda metas, calls: calls == 2
    engine.step()  # tick 1 fails once; nothing committed
    after = {k: (v.numpy().tolist() if not isinstance(v, list) else [h.numpy().tolist() for h in v])
             for k, v in engine.state_of(rid).items()}
    assert after == before
    assert engine.status(rid) is RequestStatus.ACTIVE
    engine.run_until_idle()
    assert engine.result(rid) == pytest.approx(reference(1.0, 3))


def test_exhausted_attempts_fail_only_that_request():
    engine = Engine(Counter(), limits=EngineLimits(max_active=2))
    good, bad = engine.submit(req(1.0, 3)), engine.submit(req(2.0, 3, rid="bad"))
    engine.model.acc.fail_when = lambda metas, calls: any(m["tag"] == "bad" for m in metas)
    engine.run_until_idle()
    with pytest.raises(RequestFailed):
        engine.result(bad)
    assert engine.result(good) == pytest.approx(reference(1.0, 3))
    assert engine.stats()["state_tensors"] == 0


def test_declined_preparation_stays_ready_and_is_retried():
    engine = Engine(Counter())
    declines = {"n": 2}

    def decline(_rid):
        declines["n"] -= 1
        return declines["n"] >= 0

    engine.model.acc.decline_when = decline
    rid = engine.submit(req(1.0, 2))
    engine.run_until_idle()
    assert engine.result(rid) == pytest.approx(reference(1.0, 2))


@pytest.mark.parametrize("misuse,error", [
    ("foreign", "does not own"),
    ("write_history", "bounded history"),
    ("bad_shape", "does not match"),
])
def test_state_access_rules_fail_the_request(misuse, error):
    engine = Engine(Counter())
    engine.model.acc.bad_access = misuse
    rid = engine.submit(req(1.0, 2))
    engine.run_until_idle()
    with pytest.raises(RequestFailed, match=error):
        engine.result(rid)


def test_invalid_state_declarations_are_rejected_up_front():
    class BadOwner(Counter):
        def declare_state(self):
            return [StateSpec("s", owner="nope", shape=(1,))]

    with pytest.raises(StateError, match="not model nodes"):
        Engine(BadOwner())

    class NeedsShared(Counter):
        def declare_state(self):
            return [StateSpec("w", owner="acc", shape=(1,), lifetime="shared")]

    with pytest.raises(StateError, match="shared state not provided"):
        Engine(NeedsShared())


# --------------------------------------------------------------------- lifecycle
def test_cancel_pending_and_active_at_safe_boundary():
    engine = Engine(Counter(), limits=EngineLimits(max_active=1))
    first, second = engine.submit(req(1.0, 5)), engine.submit(req(2.0, 5))
    assert engine.cancel(second)  # still pending: removed immediately
    engine.step()
    assert engine.cancel(first)
    assert engine.status(first) is RequestStatus.ACTIVE  # applied at next boundary
    engine.step()
    assert engine.status(first) is RequestStatus.CANCELLED
    assert engine.stats()["state_tensors"] == 0
    for rid in (first, second):
        with pytest.raises(RequestCancelled):
            engine.result(rid)
    assert engine.cancel("unknown") is False


def test_delayed_admission_is_retryable_and_preserves_order():
    allow = {"open": False}
    events = []
    engine = Engine(Counter(), admission=lambda r: allow["open"],
                    on_event=lambda e: events.append(e.kind))
    a, b = engine.submit(req(1.0, 1)), engine.submit(req(2.0, 1))
    assert engine.admit() == [] and engine.status(a) is RequestStatus.PENDING
    assert "delayed" in events
    allow["open"] = True
    assert engine.admit() == [a, b]
    engine.run_until_idle()
    assert engine.result(a) == pytest.approx(reference(1.0, 1))


def test_completed_request_runs_postprocess_and_result_is_collected_once():
    engine = Engine(Counter())
    rid = engine.submit(req(1.0, 1))
    engine.run_until_idle()
    assert engine.status(rid) is RequestStatus.COMPLETED
    assert engine.result(rid) == pytest.approx(reference(1.0, 1))
    with pytest.raises(KeyError):
        engine.result(rid)
    engine.submit(req(1.0, 1, rid=rid))  # id may be reused once collected


# ----------------------------------------------------------------------- bounds
def test_pending_active_and_retained_are_bounded():
    engine = Engine(Counter(), limits=EngineLimits(max_active=1, max_pending=2, max_retained=1))
    a, b = engine.submit(req(1.0, 1)), engine.submit(req(2.0, 1))
    with pytest.raises(EngineFull):
        engine.submit(req(3.0, 1))
    with pytest.raises(ValueError, match="already"):
        engine.submit(req(1.0, 1, rid=a))
    engine.run_until_idle()
    # a finished and fills the retained buffer, so b is not admitted yet
    assert engine.status(a) is RequestStatus.COMPLETED
    assert engine.status(b) is RequestStatus.PENDING
    engine.result(a)
    engine.run_until_idle()
    assert engine.result(b) == pytest.approx(reference(2.0, 1))


def test_long_running_request_memory_stays_bounded_and_detached():
    engine = Engine(Counter(max_iters=500))
    rid = engine.submit(req(0.0, 500))
    sizes = set()
    for _ in range(250):
        engine.step()
        sizes.add(engine.stats()["state_tensors"])
        state = engine.state_of(rid)
        for t in [state["total"], *state["hist"]]:
            assert t.op is None and not t.inputs, "state must hold no autograd history"
    assert len(state["hist"]) == 3
    assert max(sizes) == 6  # total + 3 history + scratch + other
    engine.run_until_idle()
    engine.result(rid)
    assert engine.stats() == {"pending": 0, "active": 0, "retained": 0, "state_tensors": 0}
