"""Stage 2 exit criteria, interpreter invariants and Stage 1 integration.

Expected numbers are handwritten recurrences; the test components use actual
Needle operations and are driven through the existing Component interface.
"""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from needle.runtime import (
    Component, ExecutionCursor, ExecutionLimitError, GenerationSettings, Graph,
    GraphEdge, GraphNode, InputNotReady, InputPart, Loop, Model, ModelConfig,
    Parallel, Request, Sequential, SerialExecutor, TensorBundle, Walk, WalkStep,
    to_tensor,
)


def bundle(**values):
    return TensorBundle({k: to_tensor(np.array([[v]], dtype="float32")) for k, v in values.items()})


def number(outputs, name="y"):
    return outputs[name].numpy().item()


class Arithmetic(Component):
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def forward(self, tensors, metas):
        self.calls += 1
        return self.fn(tensors)


class Toy(Model):
    def __init__(self, graph, operations, steps=None):
        super().__init__(ModelConfig("toy", device="cpu"))
        self.graph = graph
        self.operations = operations
        self.steps = steps or [WalkStep(graph.walks[0].name)]

    @property
    def nodes(self):
        return tuple(self.operations)

    def declare_graph(self):
        return self.graph

    def create_component(self, node, device, dtype):
        return Arithmetic(self.operations[node])

    def process_input(self, request):
        return bundle(**{k: part.payload for k, part in request.inputs.items()})

    def select_walks(self, request):
        return self.steps


def request(x=1, *, limits=None, max_steps=None, outputs=()):
    return Request("toy", {"x": InputPart("number", x)}, outputs=outputs,
                   settings=GenerationSettings(loop_limits=limits or {}, max_steps=max_steps))


def pipeline():
    body = Sequential([
        GraphNode("encoder", {"x": "x"}, {"h": GraphEdge("encoded")}),
        GraphNode("predictor", {"h": "encoded"}, {"p": "predicted"}),
        GraphNode("decoder", {"p": "predicted"}, {"y": "decoded"}),
    ])
    return Toy(Graph([Walk("pipeline", body, {"y": "decoded"})]), {
        "encoder": lambda t: {"h": t["x"] * 2},
        "predictor": lambda t: {"p": t["h"] + 3},
        "decoder": lambda t: {"y": t["p"] * 5},
    })


def branches():
    # Join is deliberately declared before its producers: readiness is dataflow.
    body = Parallel([
        GraphNode("join", {"a": "image", "b": "text"}, {"y": "fused"}),
        GraphNode("image", ["x"], {"a": "image"}),
        Sequential([
            GraphNode("tokens", ["x"], {"b": "tokens"}),
            GraphNode("text", {"b": "tokens"}, {"b": "text"}),
        ]),
    ])
    return Toy(Graph([Walk("fusion", body, {"y": "fused"})]), {
        "image": lambda t: {"a": t["x"] * 2},
        "tokens": lambda t: {"b": t["x"] + 1},
        "text": lambda t: {"b": t["b"] * 3},
        "join": lambda t: {"y": t["a"] + t["b"]},
    })


def nested():
    # x -> three refinements (+1 each) -> rollout scaling (*10), twice.
    inner = Loop("refine", GraphNode("add", ["x"], ["next"]), 3,
                 carry={"next": "x"}, outputs={"refined": "next"})
    outer = Loop("rollout", Sequential([
        inner, GraphNode("scale", {"x": "refined"}, ["next_frame"]),
    ]), 2, carry={"next_frame": "x"}, outputs={"result": "next_frame"})
    return Toy(Graph([Walk("generate", outer, {"y": "result"})]), {
        "add": lambda t: {"next": t["x"] + 1},
        "scale": lambda t: {"next_frame": t["x"] * 10},
    })


def multiwalk():
    encode = Walk("encode", GraphNode("encoder", ["x"], ["h"]), {"cache": "h"})
    generate = Walk("generate", GraphNode("step", ["state", "condition"], ["next"]), {"state": "next"})
    model = Toy(Graph([encode, generate]), {
        "encoder": lambda t: {"h": t["x"] * 2},
        "step": lambda t: {"next": t["state"] + t["condition"]},
    }, [WalkStep("encode"),
        WalkStep("generate", {"cache": "condition", "seed": "state"})])
    # Encode exposes the initial state as a passthrough and the condition cache.
    model.graph = Graph([Walk("encode", encode.body, {"cache": "h", "seed": "x"}), generate])
    model.steps += [WalkStep("generate", {"cache": "condition", "state": "state"})] * 2
    return model


@pytest.mark.parametrize("factory,expected", [
    (pipeline, 25), (branches, 8), (multiwalk, 7), (nested, 430),
])
def test_four_exit_patterns(factory, expected):
    executor = SerialExecutor(factory())
    out = executor.run(request())
    name = "y" if "y" in out else "state"
    assert number(out, name) == expected
    assert out[name].op is None


def test_sequential_exposes_one_ready_node_at_a_time():
    executor = SerialExecutor(pipeline())
    cursor = executor.start(request())
    for name in ("encoder", "predictor", "decoder"):
        assert [t.node for t in cursor.ready()] == [name]
        executor.step(cursor)
    assert cursor.done and cursor.ready() == ()


def test_parallel_readiness_and_join_after_both_branches():
    executor = SerialExecutor(branches())
    cursor = executor.start(request())
    assert [t.node for t in cursor.ready()] == ["image", "tokens"]
    # Let the longer branch finish first; image remains independently ready.
    executor.step(cursor, cursor.ready()[1])
    assert [t.node for t in cursor.ready()] == ["image", "text"]
    executor.step(cursor, cursor.ready()[1])
    assert [t.node for t in cursor.ready()] == ["image"]
    executor.step(cursor)
    assert [t.node for t in cursor.ready()] == ["join"]
    executor.step(cursor)
    assert number(cursor.outputs) == 8


def test_inner_loop_restarts_and_invariant_inputs_stay_fixed():
    executor = SerialExecutor(nested())
    cursor = executor.start(request())
    seen = []
    while not cursor.done:
        task = cursor.ready()[0]
        seen.append((task.node, task.iterations))
        executor.step(cursor)
    assert [p for node, p in seen if node == "add"] == [
        (("rollout", r), ("refine", i)) for r in range(2) for i in range(3)
    ]
    assert number(cursor.outputs) == 430


def test_encode_once_and_rebind_old_output_after_intermediate_walks():
    executor = SerialExecutor(multiwalk())
    assert number(executor.run(request()), "state") == 7
    assert executor.store.get("encoder").calls == 1
    assert executor.store.get("step").calls == 3
    assert executor.store.build_counts == {"encoder": 1, "step": 1}


@pytest.mark.parametrize("limits,expected,calls", [
    ({"rollout": 1}, 40, 4), ({"refine": 1}, 210, 4),
    ({"rollout": 99, "refine": 99}, 430, 8),
])
def test_per_request_loop_caps_clamp_graph_maximum(limits, expected, calls):
    executor = SerialExecutor(nested())
    cursor = executor.start(request(limits=limits))
    while executor.step(cursor):
        pass
    assert number(cursor.outputs) == expected
    assert cursor.completed_steps == calls


def test_early_stop_inner_only_and_outer_at_safe_boundary():
    executor = SerialExecutor(nested())
    cursor = executor.start(request())
    task = cursor.ready()[0]
    cursor.complete(task, bundle(next=2), stop_loops=["refine"])
    assert cursor.ready()[0].node == "scale"
    # Outer stops only after the scale step, preserving the final result.
    cursor.stop_loop("rollout")
    executor.step(cursor)
    assert cursor.done and number(cursor.outputs) == 20


def test_stopping_outer_does_not_skip_remaining_inner_iterations():
    executor = SerialExecutor(nested())
    cursor = executor.start(request())
    cursor.stop_loop("rollout")
    while executor.step(cursor):
        pass
    assert number(cursor.outputs) == 40
    assert cursor.completed_steps == 4


def test_early_stop_does_not_leak_into_next_inner_activation():
    executor = SerialExecutor(nested())
    cursor = executor.start(request())
    cursor.complete(cursor.ready()[0], bundle(next=2), stop_loops=["refine"])
    while executor.step(cursor):
        pass
    assert number(cursor.outputs) == 230  # (1+1)*10 then (20+3)*10


def test_cursors_are_isolated_under_interleaving_and_weights_are_shared():
    executor = SerialExecutor(nested())
    a = executor.start(request(1, limits={"rollout": 1}))
    b = executor.start(request(2, limits={"refine": 2}))
    while not (a.done and b.done):
        for cursor in (a, b):
            if not cursor.done:
                executor.step(cursor)
    assert number(a.outputs) == 40
    assert number(b.outputs) == 420
    assert executor.store.build_counts == {"add": 1, "scale": 1}
    assert executor.graph.walk("generate").body.max_iters == 2


def test_loop_invariant_conditioning_is_reinjected_each_iteration():
    body = GraphNode("add", ["x", "condition"], ["next"])
    graph = Graph([Walk("w", Loop("l", body, 3, {"next": "x"}, {"y": "next"}), ["y"])])
    cursor = ExecutionCursor(graph, [WalkStep("w")], bundle(x=1, condition=2))
    for expected in (3, 5, 7):
        task = cursor.ready()[0]
        assert number(task.inputs, "condition") == 2
        cursor.complete(task, bundle(next=number(task.inputs, "x") + 2))
    assert number(cursor.outputs) == expected


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3"])
def test_invalid_loop_bounds(bad):
    with pytest.raises(ValueError, match="positive integer"):
        Loop("l", GraphNode("n", ["x"], ["y"]), bad)
    with pytest.raises(ValueError, match="positive integer"):
        ExecutionCursor(nested().graph, [WalkStep("generate")], bundle(x=1), loop_limits={"refine": bad})


def test_graph_validation_unknown_nodes_outputs_and_duplicate_names():
    model = pipeline()
    model.operations.pop("decoder")
    with pytest.raises(ValueError, match="unknown component"):
        SerialExecutor(model)
    with pytest.raises(ValueError, match="unknown edges"):
        Walk("w", GraphNode("n", ["x"], ["y"]), ["oops"])
    with pytest.raises(ValueError, match="duplicate node"):
        Walk("w", Sequential([GraphNode("n", ["x"], ["a"]), GraphNode("n", ["a"], ["b"])]), ["b"])
    with pytest.raises(ValueError, match="duplicate Walk"):
        Graph([model.graph.walks[0], model.graph.walks[0]])


@pytest.mark.parametrize("composition", [Sequential, Parallel])
def test_duplicate_producer_validation(composition):
    with pytest.raises(ValueError, match="multiple producers"):
        Walk("w", composition([GraphNode("a", ["x"], ["y"]), GraphNode("b", ["x"], ["y"])]), ["y"])


def test_cycles_and_sequential_forward_references_are_rejected():
    cyclic = [GraphNode("a", ["x"], ["y"]), GraphNode("b", ["y"], ["x"])]
    with pytest.raises(ValueError, match="cyclic"):
        Walk("w", Parallel(cyclic), ["y"])
    with pytest.raises(ValueError, match="forward references"):
        Walk("w", Sequential(list(reversed(pipeline().graph.walks[0].body.sections))), ["decoded"])


@pytest.mark.parametrize("carry,outputs", [
    ({"missing": "x"}, {"y": "y"}), ({"y": "missing"}, {"y": "y"}),
    ({"y": "x"}, {"result": "missing"}),
])
def test_invalid_loop_bindings(carry, outputs):
    with pytest.raises(ValueError, match="loop"):
        Walk("w", Loop("l", GraphNode("n", ["x"], ["y"]), 2, carry, outputs), ["result"])


@pytest.mark.parametrize("steps,inputs,message", [
    ([WalkStep("unknown")], bundle(x=1), "unknown Walk"),
    ([WalkStep("pipeline")], bundle(z=1), "missing inputs"),
    ([WalkStep("pipeline", {"y": "x"})], bundle(x=1), "unknown earlier"),
    ([WalkStep("pipeline"), WalkStep("pipeline", {"y": "bad"})], bundle(x=1), "invalid binding"),
    ([], bundle(x=1), "at least one"),
])
def test_invalid_walk_plans_fail_before_execution(steps, inputs, message):
    with pytest.raises(ValueError, match=message):
        ExecutionCursor(pipeline().graph, steps, inputs)


def test_bad_completion_and_stop_signals_do_not_advance_cursor():
    cursor = SerialExecutor(nested()).start(request())
    token = cursor.ready()[0]
    with pytest.raises(ValueError, match="output ports"):
        cursor.complete(token, bundle(wrong=5))
    with pytest.raises(ValueError, match="enclosing"):
        cursor.complete(token, bundle(next=5), stop_loops=["not-a-loop"])
    assert cursor.completed_steps == 0 and cursor.ready()[0] is token
    cursor.complete(token, bundle(next=5))
    with pytest.raises(ValueError, match="stale"):
        cursor.complete(token, bundle(next=6))


def test_foreign_tokens_and_stopped_loop_names():
    executor = SerialExecutor(nested())
    a, b = executor.start(request()), executor.start(request())
    with pytest.raises(ValueError, match="foreign"):
        b.complete(a.ready()[0], bundle(next=1))
    with pytest.raises(ValueError, match="not active"):
        a.stop_loop("unknown")
    with pytest.raises(ValueError, match="unknown loop"):
        ExecutionCursor(executor.graph, [WalkStep("generate")], bundle(x=1), loop_limits={"oops": 1})


def test_failure_and_declined_preparation_leave_same_invocation_ready():
    executor = SerialExecutor(pipeline())
    cursor = executor.start(request())
    token = cursor.ready()[0]
    comp = executor.store.get("encoder")
    original_forward, original_prepare = comp.forward, comp.prepare_inputs

    def fail(*args):
        raise RuntimeError("forward failed")

    comp.forward = fail
    with pytest.raises(RuntimeError, match="forward failed"):
        executor.step(cursor)
    comp.forward = original_forward
    comp.prepare_inputs = lambda *args, **kwargs: None
    with pytest.raises(InputNotReady):
        executor.step(cursor)
    assert cursor.ready()[0] is token and cursor.completed_steps == 0
    comp.prepare_inputs = original_prepare
    executor.step(cursor)
    assert cursor.completed_steps == 1


def test_step_budget_stops_before_an_extra_forward():
    executor = SerialExecutor(nested())
    cursor = executor.start(request(max_steps=2))
    executor.step(cursor)
    executor.step(cursor)
    with pytest.raises(ExecutionLimitError):
        executor.step(cursor)
    assert cursor.completed_steps == 2 and executor.store.get("add").calls == 2


def test_exact_budget_allows_completion_and_requested_outputs_validate_early():
    executor = SerialExecutor(pipeline())
    assert number(executor.run(request(max_steps=3, outputs=("y",)))) == 25
    with pytest.raises(ValueError, match="unknown requested"):
        executor.start(request(outputs=("absent",)))
    with pytest.raises(RuntimeError, match="not complete"):
        _ = executor.start(request()).outputs


def test_immutable_declarations_and_plan_snapshots():
    ports, sections, outs = {"x": "x"}, [], {"y": "y"}
    node = GraphNode("n", ports, outs)
    sections.append(node)
    walk = Walk("w", Sequential(sections), outs)
    graph = Graph([walk])
    ports["x"] = "bad"
    sections.clear()
    outs.clear()
    with pytest.raises(TypeError):
        node.inputs["x"] = "bad"
    with pytest.raises(FrozenInstanceError):
        node.name = "other"
    cursor = ExecutionCursor(graph, [WalkStep("w")], bundle(x=1))
    assert number(cursor.ready()[0].inputs, "x") == 1


def test_component_stop_metadata_is_honored_by_serial_driver():
    executor = SerialExecutor(nested())
    comp = executor.store.get("add")
    split = comp.split_outputs

    def stop(outputs, group):
        return [out.with_meta(stop_loops=["refine", "rollout"]) for out in split(outputs, group)]

    comp.split_outputs = stop
    assert number(executor.run(request())) == 20


def test_inference_detaches_user_tensors_and_all_loop_results():
    import needle as ndl
    x = ndl.Tensor(np.ones((1, 1), dtype="float32"), requires_grad=True)
    cursor = ExecutionCursor(nested().graph, [WalkStep("generate")], TensorBundle({"x": x}))
    while not cursor.done:
        task = cursor.ready()[0]
        assert all(t.op is None and not t.requires_grad for t in task.inputs.tensors.values())
        name = "next" if task.node == "add" else "next_frame"
        # Even a misbehaving component's tracked output is detached on commit.
        cursor.complete(task, TensorBundle({name: x * 2}))
    assert not cursor.outputs["y"].requires_grad and cursor.outputs["y"].op is None
