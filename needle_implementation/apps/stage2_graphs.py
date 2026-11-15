"""Four deterministic Stage 2 patterns using real Needle component forwards.

Run from needle_implementation:
    NEEDLE_BACKEND=np PYTHONPATH=python python apps/stage2_graphs.py
"""
import numpy as np

from needle.runtime import (
    Component, Graph, GraphNode, InputPart, Loop, Model, ModelConfig, Parallel,
    Request, Sequential, SerialExecutor, TensorBundle, Walk, WalkStep, to_tensor,
)


class Arithmetic(Component):
    def __init__(self, operation):
        self.operation = operation

    def forward(self, tensors, metas):
        return self.operation(tensors)


class ExampleModel(Model):
    def __init__(self, graph, operations, plan):
        super().__init__(ModelConfig("stage2-example"))
        self.graph, self.operations, self.plan = graph, operations, plan

    @property
    def nodes(self):
        return tuple(self.operations)

    def declare_graph(self):
        return self.graph

    def create_component(self, node, device, dtype):
        return Arithmetic(self.operations[node])

    def process_input(self, request):
        value = np.asarray(request.input("x").payload, dtype="float32")
        return TensorBundle({"x": to_tensor(value)})

    def select_walks(self, request):
        return self.plan


def examples():
    yield "Sequential", ExampleModel(Graph([Walk("pipeline", Sequential([
        GraphNode("encode", ["x"], ["h"]),
        GraphNode("predict", ["h"], ["p"]),
        GraphNode("decode", ["p"], ["y"]),
    ]), ["y"])]), {
        "encode": lambda t: {"h": t["x"] * 2},
        "predict": lambda t: {"p": t["h"] + 3},
        "decode": lambda t: {"y": t["p"] * 5},
    }, [WalkStep("pipeline")]), 25

    yield "Branch and join", ExampleModel(Graph([Walk("fusion", Parallel([
        GraphNode("image", ["x"], ["image_features"]),
        GraphNode("text", ["x"], ["text_features"]),
        GraphNode("fuse", {"a": "image_features", "b": "text_features"}, ["y"]),
    ]), ["y"])]), {
        "image": lambda t: {"image_features": t["x"] * 2},
        "text": lambda t: {"text_features": (t["x"] + 1) * 3},
        "fuse": lambda t: {"y": t["a"] + t["b"]},
    }, [WalkStep("fusion")]), 8

    yield "Multiple Walks", ExampleModel(Graph([
        Walk("encode", GraphNode("encode", ["x"], ["h"]), {"cache": "h", "seed": "x"}),
        Walk("generate", GraphNode("step", ["state", "condition"], ["next"]), {"y": "next"}),
    ]), {
        "encode": lambda t: {"h": t["x"] * 2},
        "step": lambda t: {"next": t["state"] + t["condition"]},
    }, [WalkStep("encode"), WalkStep("generate", {"cache": "condition", "seed": "state"}),
        WalkStep("generate", {"cache": "condition", "y": "state"}),
        WalkStep("generate", {"cache": "condition", "y": "state"})]), 7

    refine = Loop("refine", GraphNode("add", ["x"], ["next"]), 3,
                  carry={"next": "x"}, outputs={"refined": "next"})
    rollout = Loop("rollout", Sequential([
        refine, GraphNode("scale", {"x": "refined"}, ["frame"]),
    ]), 2, carry={"frame": "x"}, outputs={"y": "frame"})
    yield "Nested loops", ExampleModel(Graph([Walk("generate", rollout, ["y"])]), {
        "add": lambda t: {"next": t["x"] + 1},
        "scale": lambda t: {"frame": t["x"] * 10},
    }, [WalkStep("generate")]), 430


if __name__ == "__main__":
    for name, model, expected in examples():
        executor = SerialExecutor(model)
        req = Request(model.model_id, {"x": InputPart("number", [[1]])})
        cursor = executor.start(req)
        trace = []
        while not cursor.done:
            task = cursor.ready()[0]
            trace.append(task.node + (f"{task.iterations}" if task.iterations else ""))
            executor.step(cursor)
        result = cursor.outputs["y"].numpy().item()
        assert result == expected, (name, result, expected)
        print(f"{name}: {result:g} (expected {expected})")
        print("  " + " -> ".join(trace))
