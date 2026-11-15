"""Request-local graph interpretation and a single-device reference runner.

The cursor routes tensors and exposes ready invocations. It does not load
weights or execute components. SerialExecutor is deliberately small: later
engines can drive the same ready/complete boundary with their own scheduler.
"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Tuple

from .bundle import TensorBundle
from .device import inference_mode
from .graph import Graph, GraphNode, Loop, Parallel, Sequential, _bound, signature
from .loading import ComponentStore
from .model import WalkStep


class ExecutionLimitError(RuntimeError):
    """The request exhausted its component-invocation budget."""


class InputNotReady(RuntimeError):
    """A component declined preparation; the cursor remains retryable."""


@dataclass(frozen=True, eq=False)
class ReadyNode:
    """An invocation token owned by exactly one cursor at one point in a Walk.

    Pass this exact object to ``complete``. Loop indices are zero based.
    """

    node: str
    walk: str
    walk_index: int
    iterations: Tuple[Tuple[str, int], ...]
    inputs: TensorBundle


class _Frame:
    """One section activation; all mutable graph progress stays in frames."""

    def __init__(self, section, source, cursor, path=()):
        self.section, self.source, self.cursor, self.path = section, source, cursor, path
        self.values = None
        self.children = []
        self.merged = set()
        self.index = 0
        self.iteration = 0
        self.stopped = False
        self.done = False
        self.result = {}
        self.token = None

    def tick(self):
        if self.done:
            return False
        changed = False
        sec = self.section
        if self.values is None:
            needs, _ = signature(sec)
            if not needs <= self.source.keys():
                return False
            # Only explicit inputs cross section boundaries. In particular, loop
            # temporaries cannot leak into a following iteration or sibling.
            self.values = {k: self.source[k] for k in needs}
            changed = True
            if isinstance(sec, Parallel):
                self.children = [_Frame(s, self.values, self.cursor, self.path) for s in sec.sections]
        if isinstance(sec, GraphNode):
            if self.token is None:
                self.token = ReadyNode(
                    sec.name, self.cursor.walk.name, self.cursor.walk_index, self.path,
                    TensorBundle({p: self.values[e] for p, e in sec.inputs.items()}, self.cursor._meta),
                )
            return changed
        if isinstance(sec, Sequential):
            if not self.children:
                self.children.append(_Frame(sec.sections[0], self.values, self.cursor, self.path))
            child = self.children[-1]
            changed |= child.tick()
            if child.done:
                self.values.update(child.result)
                self.index += 1
                if self.index == len(sec.sections):
                    self._finish()
                else:
                    self.children.append(_Frame(sec.sections[self.index], self.values, self.cursor, self.path))
                return True
        elif isinstance(sec, Parallel):
            for index, child in enumerate(self.children):
                changed |= child.tick()
                if child.done and index not in self.merged:
                    self.values.update(child.result)
                    self.merged.add(index)
                    changed = True
            if len(self.merged) == len(self.children):
                self._finish()
                return True
        elif isinstance(sec, Loop):
            if not self.children:
                self.children = [_Frame(sec.body, self.values, self.cursor, self.path + ((sec.name, 0),))]
            child = self.children[0]
            changed |= child.tick()
            if child.done:
                self.iteration += 1
                limit = min(sec.max_iters, self.cursor.loop_limits.get(sec.name, sec.max_iters))
                if self.stopped or self.iteration >= limit:
                    self.result = {out: child.result[edge] for out, edge in sec.outputs.items()}
                    self.done = True
                else:
                    feedback = {dest: child.result[src] for src, dest in sec.carry.items()}
                    self.values.update(feedback)
                    self.children = [_Frame(
                        sec.body, self.values, self.cursor,
                        self.path + ((sec.name, self.iteration),),
                    )]
                return True
        return changed

    def _finish(self):
        self.result = {k: self.values[k] for k in signature(self.section)[1]}
        self.done = True

    def leaves(self):
        if self.done or self.values is None:
            return
        if isinstance(self.section, GraphNode):
            yield self
        elif isinstance(self.section, Sequential):
            yield from self.children[-1].leaves()
        else:
            for child in self.children:
                yield from child.leaves()

    def active_loops(self):
        if self.done or self.values is None:
            return
        if isinstance(self.section, Loop):
            yield self
        for child in self.children:
            yield from child.active_loops()


class ExecutionCursor:
    """Interpret one request's finite WalkStep sequence, without executing ops.

    WalkStep.bind is ``{earlier public output: current input edge}``. Only
    explicitly bound outputs survive for use by later Walks; original request
    inputs are available to every Walk. A repeated public output name refers
    to its most recent earlier value.
    """

    def __init__(self, graph: Graph, steps, inputs: TensorBundle, *,
                 request_id="request", loop_limits=None, max_steps=None):
        if not isinstance(graph, Graph):
            raise TypeError("declare_graph() must return a Graph")
        if not isinstance(inputs, TensorBundle):
            raise TypeError("inputs must be a TensorBundle")
        self.graph = graph
        self.request_id = request_id
        # Snapshot mappings so caller mutation cannot redirect an active plan.
        self.steps = tuple(WalkStep(s.walk, MappingProxyType(dict(s.bind))) for s in steps)
        if not self.steps:
            raise ValueError("a request requires at least one WalkStep")
        self.loop_limits = MappingProxyType(dict(loop_limits or {}))
        for name, cap in self.loop_limits.items():
            if name not in graph.loops:
                raise ValueError(f"unknown loop {name!r}")
            _bound(cap, f"loop limit {name!r}")
        if max_steps is not None:
            _bound(max_steps, "max_steps")
        self.max_steps = max_steps
        self.completed_steps = 0
        self._inputs = {k: v.detach() for k, v in inputs.tensors.items()}
        self._meta = dict(inputs.meta)
        self._retained = {}
        self._outputs = None
        self.walk_index = 0
        previous = set()
        for step in self.steps:
            walk = graph.walk(step.walk)
            if set(step.bind) - previous:
                raise ValueError(f"Walk {step.walk!r} binds unknown earlier outputs {sorted(set(step.bind) - previous)}")
            if len(set(step.bind.values())) != len(step.bind):
                raise ValueError("duplicate Walk binding destinations")
            if set(step.bind.values()) - walk.inputs:
                raise ValueError(f"Walk {step.walk!r} has invalid binding destinations")
            missing = walk.inputs - (self._inputs.keys() | set(step.bind.values()))
            if missing:
                raise ValueError(f"Walk {step.walk!r} missing inputs {sorted(missing)}")
            previous.update(walk.outputs)
        self._start_walk()
        self._settle()

    @property
    def walk(self):
        return self.graph.walk(self.steps[self.walk_index].walk)

    @property
    def done(self):
        return self._outputs is not None

    @property
    def outputs(self):
        if not self.done:
            raise RuntimeError("request is not complete")
        return self._outputs

    def _start_walk(self):
        values = dict(self._inputs)
        values.update({dest: self._retained[src] for src, dest in self.steps[self.walk_index].bind.items()})
        self._root = _Frame(self.walk.body, values, self)

    def _settle(self):
        while not self.done:
            while self._root.tick():
                pass
            if not self._root.done:
                return
            values = dict(self._root.values)
            values.update(self._root.result)
            result = {name: values[edge] for name, edge in self.walk.outputs.items()}
            if self.walk_index + 1 == len(self.steps):
                self._outputs = TensorBundle(result, self._meta)
                self._retained.clear()
                return
            needed = {src for step in self.steps[self.walk_index + 1:] for src in step.bind}
            self._retained.update({k: v for k, v in result.items() if k in needed})
            self._retained = {k: v for k, v in self._retained.items() if k in needed}
            self.walk_index += 1
            self._start_walk()

    def ready(self):
        """Return all currently ready invocation tokens in stable declaration order."""
        if self.done:
            return ()
        if self.max_steps is not None and self.completed_steps >= self.max_steps:
            raise ExecutionLimitError(f"request {self.request_id!r} exceeded max_steps={self.max_steps}")
        return tuple(frame.token for frame in self._root.leaves())

    def stop_loop(self, name):
        """Stop an active loop after its current body finishes, including joins."""
        matches = [f for f in self._root.active_loops() if f.section.name == name]
        if not matches:
            raise ValueError(f"loop {name!r} is not active")
        matches[0].stopped = True

    def complete(self, token: ReadyNode, outputs: TensorBundle, *, stop_loops=()):
        """Commit one ready invocation. Invalid output/control leaves it ready."""
        if self.done:
            raise ValueError("request is already complete")
        frame = next((f for f in self._root.leaves() if f.token is token), None)
        if frame is None:
            raise ValueError("stale or foreign invocation token")
        if self.max_steps is not None and self.completed_steps >= self.max_steps:
            raise ExecutionLimitError("component invocation budget exhausted")
        if not isinstance(outputs, TensorBundle):
            raise TypeError("component outputs must be a TensorBundle")
        expected = set(frame.section.outputs)
        if set(outputs.tensors) != expected:
            raise ValueError(f"node {token.node!r} output ports must be {sorted(expected)}, got {sorted(outputs.tensors)}")
        stop_loops = tuple(stop_loops)
        enclosing = {name for name, _ in token.iterations}
        if set(stop_loops) - enclosing:
            raise ValueError(f"stop signals must name enclosing active loops: {sorted(enclosing)}")
        result = {edge: outputs[port].detach() for port, edge in frame.section.outputs.items()}
        for name in stop_loops:
            self.stop_loop(name)
        frame.result, frame.done = result, True
        self.completed_steps += 1
        self._settle()


class SerialExecutor:
    """Reference interpreter driver using Stage 1's shared component store.

    This supplies no admission policy, request state store, batching scheduler,
    or cancellation lifecycle. Those belong to the later engine stages.
    """

    def __init__(self, model, store=None):
        self.model = model
        self.graph = model.declare_graph()
        if not isinstance(self.graph, Graph):
            raise TypeError("declare_graph() must return a Graph")
        self.graph.validate_nodes(model.nodes)
        if store is not None and store.model is not model:
            raise ValueError("component store belongs to a different model")
        self.store = store if store is not None else ComponentStore(model)

    def start(self, request):
        self.model.validate_request(request)
        steps = self.model.select_walks(request)
        if not steps:
            raise ValueError("a request requires at least one WalkStep")
        final_walk = self.graph.walk(steps[-1].walk)
        unknown = set(request.outputs) - final_walk.outputs.keys()
        if unknown:
            raise ValueError(f"unknown requested outputs {sorted(unknown)}")
        with inference_mode():
            inputs = self.model.process_input(request)
        return ExecutionCursor(
            self.graph, steps, inputs, request_id=request.request_id,
            loop_limits=self.model.loop_caps(request), max_steps=request.settings.max_steps,
        )

    def step(self, cursor, token=None):
        if cursor.graph is not self.graph:
            raise ValueError("cursor belongs to a different graph")
        ready = cursor.ready()
        if not ready:
            if cursor.done:
                return False
            raise RuntimeError("graph made no progress: no ready nodes")
        token = ready[0] if token is None else token
        if not any(token is task for task in ready):
            raise ValueError("stale or foreign invocation token")
        component = self.store.get(token.node)
        with inference_mode():
            prepared = component.prepare_inputs(cursor.request_id, token.inputs, walk=token.walk)
            if prepared is None:
                raise InputNotReady(f"node {token.node!r} declined preparation")
            results = component.execute([prepared])
        if len(results) != 1:
            raise ValueError("single-request execution must return one TensorBundle")
        result = results[0]
        cursor.complete(token, result, stop_loops=result.meta.get("stop_loops", ()))
        return True

    def run(self, request):
        cursor = self.start(request)
        while self.step(cursor):
            pass
        outputs = cursor.outputs
        if request.outputs:
            outputs = outputs.select(request.outputs)
        return self.model.postprocess(request, outputs)
