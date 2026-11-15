"""Immutable, named dataflow declarations for composite Needle models.

Ports are component-local; edges are names in a Walk's lexical scope. A port
mapping is always ``{port: edge}``. Loops introduce a scope, re-inject invariant
inputs, and explicitly bind feedback at iteration boundaries. No request state
or tensors live in these declarations.
"""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Tuple, Union


def _name(value):
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected a non-empty name, got {value!r}")
    return value


def _bound(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class GraphEdge:
    """A named tensor edge; strings are accepted as shorthand everywhere."""

    name: str

    def __post_init__(self):
        _name(self.name)


def _edge(value):
    return value.name if isinstance(value, GraphEdge) else _name(value)


def _ports(value):
    if isinstance(value, str):
        raise TypeError("ports must be a mapping or a sequence of names")
    pairs = value.items() if isinstance(value, Mapping) else ((_edge(x), x) for x in value)
    result = {_name(k): _edge(v) for k, v in pairs}
    return MappingProxyType(result)


@dataclass(frozen=True)
class GraphNode:
    """One invocation of the shared component named ``name``."""

    name: str
    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        _name(self.name)
        object.__setattr__(self, "inputs", _ports(self.inputs))
        object.__setattr__(self, "outputs", _ports(self.outputs))
        if len(set(self.outputs.values())) != len(self.outputs):
            raise ValueError(f"node {self.name!r} has duplicate output edges")


@dataclass(frozen=True)
class Sequential:
    """Sections run in declaration order, sharing their named outputs."""

    sections: Tuple["Section", ...]

    def __post_init__(self):
        object.__setattr__(self, "sections", tuple(self.sections))
        if not self.sections:
            raise ValueError("Sequential requires at least one section")


@dataclass(frozen=True)
class Parallel:
    """Sections become ready independently as their input edges arrive.

    A consumer may be included alongside its producers to express a join.
    This declares readiness, not simultaneous hardware execution.
    """

    sections: Tuple["Section", ...]

    def __post_init__(self):
        object.__setattr__(self, "sections", tuple(self.sections))
        if not self.sections:
            raise ValueError("Parallel requires at least one section")


@dataclass(frozen=True)
class Loop:
    """A bounded named loop with explicit feedback and outward outputs.

    ``carry`` maps a body output edge to a body input edge for the next
    iteration. ``outputs`` maps outward edge names to body output edges.
    Uncarried inputs stay fixed. Nested loop scopes restart on every entry.
    """

    name: str
    body: "Section"
    max_iters: int
    carry: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        _name(self.name)
        _bound(self.max_iters, f"loop {self.name!r} max_iters")
        object.__setattr__(self, "carry", _ports(self.carry))
        object.__setattr__(self, "outputs", _ports(self.outputs))


Section = Union[GraphNode, Sequential, Parallel, Loop]


def signature(section):
    """Validate a section and return its external (required, produced) edges."""
    if isinstance(section, GraphNode):
        return set(section.inputs.values()), set(section.outputs.values())
    if isinstance(section, Loop):
        needs, gives = signature(section.body)
        if set(section.carry) - gives or set(section.carry.values()) - needs:
            raise ValueError(f"loop {section.name!r} has invalid carry bindings")
        if len(set(section.carry.values())) != len(section.carry):
            raise ValueError(f"loop {section.name!r} has duplicate carry destinations")
        if set(section.outputs.values()) - gives:
            raise ValueError(f"loop {section.name!r} exposes unknown body outputs")
        return needs, set(section.outputs)
    if not isinstance(section, (Sequential, Parallel)):
        raise TypeError(f"invalid graph section: {type(section).__name__}")
    ios = [signature(s) for s in section.sections]
    produced = set()
    for _, gives in ios:
        duplicate = produced & gives
        if duplicate:
            raise ValueError(f"multiple producers for edges {sorted(duplicate)}")
        produced.update(gives)
    if isinstance(section, Sequential):
        available, required = set(), set()
        for index, (needs, gives) in enumerate(ios):
            future = set().union(*(g for _, g in ios[index + 1:]))
            forward = (needs - available - gives) & future
            if forward:
                raise ValueError(f"Sequential has forward references: {sorted(forward)}")
            required.update(needs - available)
            available.update(gives)
        return required, produced
    required = set().union(*(needs for needs, _ in ios)) - produced
    available, pending = set(required), list(ios)
    while pending:
        ready = [(n, g) for n, g in pending if n <= available]
        if not ready:
            raise ValueError("Parallel has cyclic dependencies; use explicit Loop feedback")
        for io in ready:
            available.update(io[1])
            pending.remove(io)
    return required, produced


def entities(section):
    """Collect nodes and loops, rejecting duplicate invocation names in a Walk."""
    nodes, loops = {}, {}

    def visit(sec):
        if isinstance(sec, (GraphNode, Loop)):
            if sec.name in nodes or sec.name in loops:
                raise ValueError(f"duplicate node/loop name {sec.name!r}")
            (nodes if isinstance(sec, GraphNode) else loops)[sec.name] = sec
        if isinstance(sec, Loop):
            visit(sec.body)
        elif isinstance(sec, (Sequential, Parallel)):
            for child in sec.sections:
                visit(child)

    visit(section)
    return nodes, loops


@dataclass(frozen=True)
class Walk:
    """A named traversal. Outputs map public names to internal named edges."""

    name: str
    body: Section
    outputs: Mapping[str, str]

    def __post_init__(self):
        _name(self.name)
        object.__setattr__(self, "outputs", _ports(self.outputs))
        needs, gives = signature(self.body)
        entities(self.body)
        unknown = set(self.outputs.values()) - (needs | gives)
        if unknown:
            raise ValueError(f"walk {self.name!r} exposes unknown edges {sorted(unknown)}")

    @property
    def inputs(self):
        return frozenset(signature(self.body)[0])


@dataclass(frozen=True)
class Graph:
    """A collection of named Walks sharing components through node names."""

    walks: Tuple[Walk, ...]

    def __post_init__(self):
        walks = tuple(self.walks)
        if not walks or any(not isinstance(w, Walk) for w in walks):
            raise ValueError("Graph requires at least one Walk")
        if len({w.name for w in walks}) != len(walks):
            raise ValueError("duplicate Walk names")
        object.__setattr__(self, "walks", walks)

    def walk(self, name):
        for walk in self.walks:
            if walk.name == name:
                return walk
        raise ValueError(f"unknown Walk {name!r}")

    @property
    def nodes(self):
        return frozenset(n for w in self.walks for n in entities(w.body)[0])

    @property
    def loops(self):
        return frozenset(n for w in self.walks for n in entities(w.body)[1])

    def validate_nodes(self, names):
        unknown = self.nodes - set(names)
        if unknown:
            raise ValueError(f"graph references unknown component nodes {sorted(unknown)}")
