# Stage 2: graph declarations and Walk interpretation

The runtime now expresses sequential pipelines, independent branches and joins,
multiple Walks, and nested loops using the same interpreter. The examples use
real Needle tensor operations and the existing Stage 1 component interface.

From `needle_implementation`, with NumPy and pytest installed:

```sh
NEEDLE_BACKEND=np PYTHONPATH=python python apps/stage2_graphs.py
python -m pytest -q tests/runtime
```

The four example results are 25, 8, 7, and 430. The script prints node execution
order and zero-based loop indices. The tests also exercise alternate branch
orders, different request limits, early stopping, interleaved cursors, invalid
declarations, retry after failure, and inference detachment. No checkpoint,
PyTorch, GPU, or compiled backend is required for these checks.

## How this relates to M*

Reference inspected: [M* `mstar/graph/base.py` on main](https://github.com/mstar-project/mstar/blob/main/mstar/graph/base.py)
(November 15, 2026). This is an independent, smaller Needle implementation,
rather than an API-compatible port. The checklist's historical `a3d4f7c` revision
was not retrieved; the implementation was compared with the available main
source.

| M* concept | Needle Stage 2 equivalent |
| --- | --- |
| `GraphNode` and named `GraphEdge` signals | `GraphNode` port mappings and named tensor edges |
| `Sequential`, `Parallel`, `Loop` | Immutable sections with explicit scoped feedback |
| Node input readiness | Request cursor exposes invocations only when all inputs are available |
| Loop-back buffering and external-input reinjection | Feedback applied after a full body; other inputs remain fixed |
| Per-request graph progress and loop completion | Mutable frames owned by `ExecutionCursor` |
| Named graph Walk selection | `Graph` of `Walk`s plus Stage 1 `Model.select_walks()` |

M*'s graph code includes transport pointers, streaming, distributed registries,
and other serving features. Here tensors stay on the configured Needle backend,
declarations contain no tensor values, and each request has its own cursor.
Parallel expresses readiness; the reference driver executes one component at a
time on the model's device.

## The declarations

```python
from needle.runtime import (
    Graph, GraphEdge, GraphNode, Sequential, Parallel, Loop, Walk, WalkStep,
)

encode = GraphNode(
    "encoder",
    inputs={"x": "image"},
    outputs={"h": GraphEdge("encoded")},
)
decode = GraphNode("decoder", inputs={"h": "encoded"}, outputs={"y": "frame"})
graph = Graph([Walk("predict", Sequential([encode, decode]), outputs={"result": "frame"})])
```

Node names select shared components through `ComponentStore`. Component port
names (`x`, `h`, `y`) are local. Edge names (`image`, `encoded`, `frame`) wire
sections together. A node port mapping always means **port -> edge**. A list
such as `inputs=["x"]` abbreviates `inputs={"x": "x"}`. `GraphEdge("x")` and
the string `"x"` refer to the same named edge; edges route tensors, not metadata.

`Walk.outputs` maps public output names to internal edges. It may expose a
passthrough input too. `Model.process_input()` supplies a `TensorBundle` whose
tensor names match the Walk's external edges. Control metadata remains separate
and accompanies each component's inputs. Component output tensors must exactly
match the declared local output ports.

`Sequential` enforces section order. `Parallel` has independent members: every
member whose required inputs are present can become ready. A join is an ordinary
node requiring edges from multiple producers; it can sit after `Parallel`, or
inside it alongside its producers, in any declaration order. Completing a member
publishes its outputs to waiting siblings. A composite member publishes at its
section boundary, so cross-branch dependencies should connect sections at those
boundaries or be declared as nodes in the same `Parallel`.

Within a section, an edge has one producer. Multiple consumers can use that
edge. Invocation names are unique within each Walk, including nested bodies;
different Walks may reuse the same component node name. Ordinary cycles are
rejected: feedback belongs in `Loop`.

## Loops and their scopes

```python
refine = Loop(
    "refine",
    body=GraphNode("denoise", inputs=["x", "condition"], outputs=["next"]),
    max_iters=10,
    carry={"next": "x"},
    outputs={"refined": "next"},
)
```

`carry` means **body output edge -> next iteration's input edge**. `outputs`
means **outward edge -> body output edge**. Each first iteration needs all its
external inputs, including the initial `x`. At a successful body boundary the
cursor replaces carried inputs and reuses the invariant `condition`. Body
temporaries stay scoped to that activation. Only declared loop outputs are
published outside, once, using the final iteration's results.

Loops can contain any section, including branches and other loops. Every new
outer iteration creates fresh inner-loop progress and stop flags. This is the
foundation needed for a rollout loop containing a refinement loop.

Both graph maxima and request limits must be positive integers, excluding bools.
The effective bound is `min(loop.max_iters, model.loop_caps(request)[loop.name])`
when a request supplies a limit. Defaults come from
`GenerationSettings(loop_limits={"refine": 3})`. Unknown loop names fail early.
Zero-iteration loops are deliberately unsupported: model adapters should select
a different Walk when no iterations are requested.

For an early stop, call `cursor.stop_loop("refine")`, or pass
`stop_loops=("refine",)` when completing a node. Stops take effect after the
current **whole loop body** finishes, preserving pending branches and joins.
Stopping an outer loop still lets its current inner work finish. Node completion
signals may target only enclosing loops. The serial driver also reads a
`stop_loops` sequence from an output bundle's metadata; a component can provide
this through an overridden `split_outputs`. Neither scalar tensors nor
model-specific stop equations are interpreted by the generic cursor.

## Multiple Walks and preserved values

```python
def select_walks(self, request):
    return [
        WalkStep("encode"),
        WalkStep("generate", bind={"cache": "condition", "seed": "state"}),
        WalkStep("generate", bind={"cache": "condition", "prediction": "state"}),
    ]
```

Stage 1's `WalkStep.bind` means **earlier public output -> current input edge**.
The encoder Walk must expose `cache` and `seed`; the generator must expose
`prediction`. A selected value can come from any earlier Walk, so `cache` survives
the first generator invocation. Reusing an output name selects its most recent
earlier value. Only values referenced by future bindings are retained between
Walks. Original request inputs remain available to each Walk, and explicit
bindings take precedence over them. Final results are the final Walk's public
outputs; the serial driver applies `request.outputs` selection before calling
`Model.postprocess()`.

The entire plan is checked before component execution: every Walk exists,
binding sources exist in earlier outputs, destinations are required input
edges, destinations are unique, and all required inputs can be supplied.

## Driving a cursor

The minimal model integration is to return a `Graph` from `declare_graph()`;
the other Stage 1 hooks keep their signatures. See `apps/stage2_graphs.py` for
four complete adapters.

```python
executor = SerialExecutor(model)  # validates node names; weights are loaded lazily
result = executor.run(request)   # preprocess -> select Walks -> execute -> postprocess

# Or drive the same interpreter one component at a time:
cursor = executor.start(request)
while not cursor.done:
    tasks = cursor.ready()
    task = tasks[0]  # another ready branch can be chosen instead
    print(task.walk, task.node, task.iterations)
    executor.step(cursor, task)
outputs = cursor.outputs
```

`ExecutionCursor(graph, steps, inputs, request_id=..., loop_limits=...)` can also
be used independently of a model or component store. A future engine can
inspect `ready()` across cursors, execute compatible components, and call
`cursor.complete(task, output_bundle)` for each result. Tokens identify an exact
invocation; foreign tokens, repeated completions, and old iteration tokens fail.

`GenerationSettings.max_steps`, if supplied, limits total component invocations
across all selected Walks and loops. Exhaustion raises `ExecutionLimitError`
before an additional forward, rather than returning a partial result.

The driver uses the existing prepare -> execute (collate/forward/split) path
with one request. A declined preparation raises `InputNotReady`; a failed
forward propagates its exception. Both leave the invocation ready. Invalid
completion outputs or stop signals also leave it uncommitted. This guarantees
cursor progress only: a component that mutates its own state must handle those
effects itself until Stage 3 provides state ownership and commit protocols.
Cursor input and committed output tensors are detached to prevent autograd
history from crossing interpreter boundaries.

## Scope of this stage

All ten Stage 2 checklist items have implementations and tests: nodes/edges,
sequential composition, branches/joins, nested feedback loops, per-request bounds
and stopping, named Walk plans, cross-Walk rebinding, separate request progress,
and graph/plan validation. The deterministic examples satisfy the four-pattern
exit criterion without interpreter changes.

This stage provides a serial reference driver, not the Stage 3 serving engine.
State/resource ownership, transactional component state, cancellation cleanup,
capacity controls, final-consumer tensor release, continuous batching,
backpressure, and DIAMOND computation remain in their planned stages.
