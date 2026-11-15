"""Boundary cases for scoped feedback, section joins, and plan bindings."""
import pytest

from needle.runtime import (
    ExecutionCursor, Graph, GraphNode, Loop, Parallel, Sequential, Walk, WalkStep,
)
from test_stage2 import bundle, number


def test_multiple_carried_tensors_and_nested_parallel_body():
    body = Parallel([
        GraphNode("sum", ["x", "y"], ["next_x"]),
        GraphNode("increment", ["y"], ["next_y"]),
    ])
    loop = Loop("l", body, 3, {"next_x": "x", "next_y": "y"},
                {"a": "next_x", "b": "next_y"})
    cursor = ExecutionCursor(Graph([Walk("w", loop, ["a", "b"])]),
                             [WalkStep("w")], bundle(x=1, y=2))
    while not cursor.done:
        # Finish in reverse order. The sum must see the current y, not next_y.
        increment = cursor.ready()[1]
        cursor.complete(increment, bundle(next_y=number(increment.inputs, "y") + 1))
        summation = cursor.ready()[0]
        cursor.complete(summation, bundle(next_x=number(summation.inputs, "x") + number(summation.inputs, "y")))
    assert number(cursor.outputs, "a") == 10  # 1+2+3+4
    assert number(cursor.outputs, "b") == 5


def test_stop_waits_for_all_branches_and_final_join():
    body = Parallel([
        GraphNode("left", ["x"], ["a"]),
        GraphNode("right", ["x"], ["b"]),
        GraphNode("join", ["a", "b"], ["y"]),
    ])
    loop = Loop("l", body, 5, {"y": "x"}, {"out": "y"})
    cursor = ExecutionCursor(Graph([Walk("w", loop, ["out"])]), [WalkStep("w")], bundle(x=1))
    cursor.complete(cursor.ready()[0], bundle(a=2), stop_loops=["l"])
    assert [t.node for t in cursor.ready()] == ["right"]
    cursor.complete(cursor.ready()[0], bundle(b=3))
    assert [t.node for t in cursor.ready()] == ["join"]
    cursor.complete(cursor.ready()[0], bundle(y=5))
    assert cursor.done and number(cursor.outputs, "out") == 5


def test_walk_rebinding_overrides_original_input_and_latest_output_wins():
    graph = Graph([Walk("w", GraphNode("n", ["x"], ["y"]), ["y"])])
    bindings = {"y": "x"}
    cursor = ExecutionCursor(graph, [WalkStep("w"), WalkStep("w", bindings), WalkStep("w", bindings)], bundle(x=1))
    bindings["missing"] = "bad"  # original caller-owned mappings are no longer used
    for value in (2, 4, 8):
        task = cursor.ready()[0]
        assert number(task.inputs, "x") == value / 2
        cursor.complete(task, bundle(y=value))
    assert cursor.done and number(cursor.outputs) == 8


def test_original_input_is_available_on_every_walk_without_rebinding():
    graph = Graph([Walk("w", GraphNode("n", ["x"], ["y"]), ["y"])])
    cursor = ExecutionCursor(graph, [WalkStep("w"), WalkStep("w")], bundle(x=1))
    cursor.complete(cursor.ready()[0], bundle(y=2))
    assert number(cursor.ready()[0].inputs, "x") == 1


def test_duplicate_binding_destinations_and_carry_destinations():
    node = GraphNode("n", ["x"], ["a", "b"])
    with pytest.raises(ValueError, match="duplicate carry"):
        Walk("w", Loop("l", node, 2, {"a": "x", "b": "x"}, {"out": "a"}), ["out"])
    walk = Walk("w", node, ["a", "b"])
    with pytest.raises(ValueError, match="duplicate Walk binding"):
        ExecutionCursor(Graph([walk]), [WalkStep("w"), WalkStep("w", {"a": "x", "b": "x"})], bundle(x=1))


def test_single_node_feedback_can_use_same_edge_name():
    # The explicit loop defines the iteration boundary, even for x -> x.
    body = Sequential([GraphNode("n", ["x"], ["x"])])
    graph = Graph([Walk("w", Loop("l", body, 2, {"x": "x"}, {"out": "x"}), ["out"])])
    cursor = ExecutionCursor(graph, [WalkStep("w")], bundle(x=1))
    cursor.complete(cursor.ready()[0], bundle(x=2))
    assert number(cursor.ready()[0].inputs, "x") == 2
    cursor.complete(cursor.ready()[0], bundle(x=3))
    assert number(cursor.outputs, "out") == 3
