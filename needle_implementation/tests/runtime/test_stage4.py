"""Stage 4: batching and continuous scheduling.

Exit criterion: requests on different graph paths and at different iterations
coexist, batch when compatible, and finish independently.
"""
import numpy as np
import pytest

from needle.runtime import (
    Component, Engine, EngineFull, EngineLimits, GenerationSettings, Graph,
    GraphNode, InputPart, Loop, Model, ModelConfig, Request, Scheduler,
    SchedulerConfig, Sequential, TensorBundle, Walk, WalkStep, concat_rows,
    split_rows, to_tensor,
)
from needle.runtime.component import PAD
from needle.runtime.device import pad_rows, unpad

from test_stage3 import Counter, req as counter_req, reference as counter_reference


def vec(values):
    return to_tensor(np.asarray(values, dtype="float32").reshape(1, -1))


class Fn(Component):
    def __init__(self, fn, max_rows=None):
        self.fn = fn
        self.max_batch_rows = max_rows
        self.batch_sizes = []

    def forward(self, tensors, metas):
        self.batch_sizes.append(len(metas))
        return self.fn(tensors)


class TwoPaths(Model):
    """Walk "short": x -> refine loop (+1).  Walk "long": x -> pre (*2) -> refine loop (+1).

    Both walks invoke the same shared "add" component, so requests on different
    paths and at different loop iterations can share one forward. Inputs may
    have different widths, which makes them batch-incompatible.
    """

    def __init__(self, max_rows=None):
        super().__init__(ModelConfig("paths"))
        self.ops = {
            "pre": Fn(lambda t: {"y": t["x"] * 2}),
            "add": Fn(lambda t: {"next": t["x"] + 1}, max_rows=max_rows),
        }
        short = Loop("refine", GraphNode("add", ["x"], ["next"]), 50,
                     carry={"next": "x"}, outputs={"out": "next"})
        long = Sequential([
            GraphNode("pre", ["x"], {"y": "x2"}),
            Loop("refine", GraphNode("add", {"x": "x2"}, ["next"]), 50,
                 carry={"next": "x2"}, outputs={"out": "next"}),
        ])
        self.graph = Graph([Walk("short", short, {"y": "out"}), Walk("long", long, {"y": "out"})])

    @property
    def nodes(self):
        return tuple(self.ops)

    def declare_graph(self):
        return self.graph

    def create_component(self, node, device, dtype):
        return self.ops[node]

    def process_input(self, request):
        return TensorBundle({"x": vec(request.inputs["x"].payload)})

    def select_walks(self, request):
        return [WalkStep(request.inputs["x"].meta.get("path", "short"))]

    def postprocess(self, request, outputs):
        return outputs["y"].numpy().ravel().tolist()


def path_req(x, path, iters, rid=""):
    return Request("paths", {"x": InputPart("vec", x, {"path": path})}, request_id=rid,
                   settings=GenerationSettings(loop_limits={"refine": iters}))


def expected(x, path, iters):
    x = np.asarray(x, dtype="float32")
    return ((x * 2 if path == "long" else x) + iters).tolist()


def serial(model_factory, requests):
    out = {}
    for r in requests:
        engine = Engine(model_factory())
        engine.submit(r)
        engine.run_until_idle()
        out[r.request_id] = engine.result(r.request_id)
    return out


# ------------------------------------------------------------------ exit criterion
def test_different_paths_and_iterations_batch_and_finish_independently():
    specs = [([1.0], "short", 2), ([2.0], "long", 4), ([3.0], "short", 6), ([4.0], "long", 1)]
    requests = [path_req(x, p, n, rid=f"r{i}") for i, (x, p, n) in enumerate(specs)]
    model = TwoPaths()
    events = []
    engine = Engine(model, limits=EngineLimits(max_active=8), on_event=events.append)
    sched = Scheduler(engine)
    for r in requests:
        sched.submit(r)
    sched.run_until_idle()

    ref = serial(TwoPaths, [path_req(x, p, n, rid=f"r{i}") for i, (x, p, n) in enumerate(specs)])
    for r, (x, p, n) in zip(requests, specs):
        assert engine.result(r.request_id) == pytest.approx(expected(x, p, n))
    assert {rid: v for rid, v in ref.items()} == {r.request_id: expected(*s) for r, s in zip(requests, specs)}

    adds = [t for t in sched.traces if t.node == "add"]
    # paths coexist in one forward
    walks = {r.request_id: s[1] for r, s in zip(requests, specs)}
    assert any(len({walks[rid] for rid in t.request_ids}) == 2 for t in adds)
    # different loop iterations share a forward
    assert any(len(set(t.iterations)) > 1 for t in adds)
    assert max(t.size for t in adds) == 4
    # requests finish independently, at different rounds
    done_order = [e.request_id for e in events if e.kind == "completed"]
    assert done_order[-1] == "r2"  # 6 iterations: finishes last, after the others left
    finished_at = {r.request_id: max(t.round for t in sched.traces if r.request_id in t.committed)
                   for r in requests}
    assert len(set(finished_at.values())) >= 3  # not one cohort finishing together
    assert sum(model.ops["add"].batch_sizes) == sum(n for *_, n in specs)


def test_incompatible_shapes_are_not_batched_together():
    model = TwoPaths()
    sched = Scheduler(Engine(model))
    for i, x in enumerate([[1.0], [2.0, 2.0], [3.0], [4.0, 4.0]]):
        sched.submit(path_req(x, "short", 2, rid=f"w{i}"))
    sched.run_until_idle()
    for t in sched.traces:
        assert set(t.request_ids) in ({"w0", "w2"}, {"w1", "w3"})
    for i, x in enumerate([[1.0], [2.0, 2.0], [3.0], [4.0, 4.0]]):
        assert sched.engine.result(f"w{i}") == pytest.approx(expected(x, "short", 2))


def test_row_and_request_limits_are_respected():
    sched = Scheduler(Engine(TwoPaths(max_rows=3)))
    for i in range(7):
        sched.submit(path_req([float(i)], "short", 1, rid=f"q{i}"))
    sched.run_until_idle()
    assert [t.size for t in sched.traces] == [3, 3, 1]
    assert all(t.rows <= 3 and t.occupancy <= 1 for t in sched.traces)

    sched = Scheduler(Engine(TwoPaths()), SchedulerConfig(max_batch_requests=2))
    for i in range(5):
        sched.submit(path_req([float(i)], "short", 1, rid=f"q{i}"))
    sched.run_until_idle()
    assert [t.size for t in sched.traces] == [2, 2, 1]


def test_arrivals_join_between_steps_and_freed_capacity_is_refilled():
    engine = Engine(TwoPaths(), limits=EngineLimits(max_active=2))
    sched = Scheduler(engine)
    for i in range(4):
        sched.submit(path_req([float(i)], "short", 1 if i == 0 else 3, rid=f"a{i}"))
    sched.step()                         # a0, a1 admitted; a0 finishes
    assert set(sched.traces[-1].admitted) == {"a0", "a1"}
    sched.step()                         # a2 refills a0's slot
    assert sched.traces[-1].admitted == ("a2",)
    late = sched.submit(path_req([9.0], "short", 1, rid="late"))
    sched.run_until_idle()
    assert any("late" in t.admitted for t in sched.traces)
    for i in range(4):
        assert engine.result(f"a{i}") == pytest.approx(expected([float(i)], "short", 1 if i == 0 else 3))
    assert engine.result(late) == pytest.approx([10.0])


def test_backpressure_try_submit():
    sched = Scheduler(Engine(TwoPaths(), limits=EngineLimits(max_pending=1)))
    assert sched.try_submit(path_req([1.0], "short", 1)) is not None
    assert sched.try_submit(path_req([1.0], "short", 1)) is None
    with pytest.raises(EngineFull):
        sched.submit(path_req([1.0], "short", 1))


def test_oldest_first_policy_does_not_starve_a_late_queue():
    # Two long-running "short" requests keep the "add" queue busy forever
    # (one row per forward). A "long" request arriving later must get its
    # "pre" step within a couple of rounds, not after "add" drains.
    def run(scheduler_cls):
        engine = Engine(TwoPaths(max_rows=1), limits=EngineLimits(max_active=8))
        sched = scheduler_cls(engine)
        for i in range(2):
            sched.submit(path_req([float(i)], "short", 40, rid=f"s{i}"))
        for _ in range(3):
            sched.step()
        sched.submit(path_req([1.0], "long", 1, rid="L"))
        arrived = sched.round
        sched.run_until_idle()
        pre_round = next(t.round for t in sched.traces if t.node == "pre")
        return pre_round - arrived, engine

    wait, engine = run(Scheduler)
    assert wait <= 3
    assert engine.result("L") == pytest.approx(expected([1.0], "long", 1))

    class BiggestQueueFirst(Scheduler):  # a policy that does starve
        def _select_prepared(self, queues):
            node = max(sorted(queues), key=lambda n: len(queues[n]))
            return node, self.engine.prepare(queues[node])

    starved_wait, _ = run(BiggestQueueFirst)
    assert starved_wait > 20


def test_round_robin_policy_alternates_nodes():
    sched = Scheduler(Engine(TwoPaths(max_rows=1)), SchedulerConfig(policy="round_robin"))
    sched.submit(path_req([1.0], "short", 3, rid="s"))
    for i in range(2):
        sched.submit(path_req([1.0], "long", 1, rid=f"l{i}"))
    sched.run_until_idle()
    first_nodes = [t.node for t in list(sched.traces)[:2]]
    assert sorted(first_nodes) == ["add", "pre"]


def test_trace_records_membership_wait_and_time():
    ticks = iter(range(10_000))
    sched = Scheduler(Engine(TwoPaths()), clock=lambda: float(next(ticks)))
    sched.submit(path_req([1.0], "short", 2, rid="t0"))
    sched.submit(path_req([2.0], "short", 2, rid="t1"))
    sched.run_until_idle()
    t = sched.traces[0]
    assert t.node == "add" and t.request_ids == ("t0", "t1") and t.rows == 2
    assert t.exec_time > 0 and all(w >= 0 for w in t.queue_wait)
    assert t.ready_queues == {"add": 2}
    summary = sched.summary()
    assert summary["batches"] == 2 and summary["max_batch_size"] == 2


# --------------------------------------------------------- stateful batching
def test_stateful_requests_batched_by_scheduler_match_isolated():
    specs = [(1.0, 4), (2.0, 2), (-1.0, 5), (0.5, 3)]
    engine = Engine(Counter(), limits=EngineLimits(max_active=4))
    sched = Scheduler(engine)
    ids = [sched.submit(counter_req(x, t)) for x, t in specs]
    sched.run_until_idle()
    assert max(t.size for t in sched.traces) == 4
    for rid, (x, t) in zip(ids, specs):
        assert engine.result(rid) == pytest.approx(counter_reference(x, t))


# ------------------------------------------------------- padding and masks
class MaskedSum(Component):
    """Per position: y = tokens * 10 + mask. Output is padded like the input."""

    stacking = {"tokens": PAD}
    unpad_outputs = {"y": "tokens"}

    def __init__(self):
        self.seen = []

    def forward(self, tensors, metas):
        self.seen.append((tuple(tensors["tokens"].shape), tensors["tokens_mask"].numpy().tolist()))
        return {"y": tensors["tokens"] * 10 + tensors["tokens_mask"]}


class Tokens(Model):
    def __init__(self):
        super().__init__(ModelConfig("tokens"))
        self.comp = MaskedSum()
        self.graph = Graph([Walk("run", GraphNode("m", ["tokens"], ["y"]), {"y": "y"})])

    @property
    def nodes(self):
        return ("m",)

    def declare_graph(self):
        return self.graph

    def create_component(self, node, device, dtype):
        return self.comp

    def process_input(self, request):
        return TensorBundle({"tokens": vec(request.inputs["t"].payload)})

    def select_walks(self, request):
        return [WalkStep("run")]

    def postprocess(self, request, outputs):
        return outputs["y"].numpy().ravel().tolist()


def test_padding_masks_and_unpadding_for_variable_lengths():
    model = Tokens()
    sched = Scheduler(Engine(model))
    seqs = {"p0": [1.0, 2.0, 3.0], "p1": [4.0], "p2": [5.0, 6.0]}
    for rid, s in seqs.items():
        sched.submit(Request("tokens", {"t": InputPart("tok", s)}, request_id=rid))
    sched.run_until_idle()
    assert len(sched.traces) == 1 and sched.traces[0].size == 3  # different lengths, one forward
    shape, mask = model.comp.seen[0]
    assert shape == (3, 3)
    assert mask == [[1, 1, 1], [1, 0, 0], [1, 1, 0]]
    for rid, s in seqs.items():
        assert sched.engine.result(rid) == pytest.approx([v * 10 + 1 for v in s])


# ------------------------------------------------------ device-native helpers
def test_concat_split_pad_roundtrip_stay_on_backend():
    a = to_tensor(np.arange(6, dtype="float32").reshape(2, 3))
    b = to_tensor(np.arange(6, 9, dtype="float32").reshape(1, 3))
    cat = concat_rows([a, b])
    assert type(cat.realize_cached_data()) is type(a.realize_cached_data())
    assert cat.numpy().tolist() == np.concatenate([a.numpy(), b.numpy()]).tolist()
    parts = split_rows(cat, [2, 1])
    assert [p.numpy().tolist() for p in parts] == [a.numpy().tolist(), b.numpy().tolist()]
    assert all(p.op is None and not p.requires_grad for p in parts + [cat])
    padded, mask, lengths = pad_rows([a, to_tensor(np.ones((1, 1), dtype="float32"))])
    assert padded.shape == (3, 3) and lengths == [3, 1]
    assert mask.numpy().tolist() == [[1, 1, 1], [1, 1, 1], [1, 0, 0]]
    assert unpad(split_rows(padded, [2, 1])[1], 1).numpy().tolist() == [[1.0]]
