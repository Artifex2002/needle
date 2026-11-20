"""Runtime-owned request state with transactional commits.

State categories (see docs/stage3_engine.md):

* shared weights      -- ``ComponentStore``; never touched here.
* persistent state    -- ``StateSpec(lifetime="request")``: lives until the request ends.
* scratch             -- ``StateSpec(lifetime="step")``: cleared after every commit.
* edge intermediates  -- owned by the ``ExecutionCursor``; not state.

Components never mutate state directly. They receive a :class:`StateHandle`
for their node, whose writes are *staged*. The engine commits the staged
writes only after the forward and the cursor completion both succeed, so a
failed or retried step leaves state exactly as it was.
"""
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np

import needle as ndl

from .device import concat_rows, to_tensor
from .model import StateSpec

LIFETIMES = ("request", "step", "shared")
INTENTS = ("read", "write", "read_write")


class StateError(RuntimeError):
    """Invalid state declaration or access."""


def _check_spec(spec: StateSpec) -> None:
    if spec.lifetime not in LIFETIMES:
        raise StateError(f"state {spec.name!r}: lifetime must be one of {LIFETIMES}")
    if spec.intent not in INTENTS:
        raise StateError(f"state {spec.name!r}: intent must be one of {INTENTS}")
    if spec.capacity is not None and spec.capacity < 1:
        raise StateError(f"state {spec.name!r}: capacity must be >= 1")
    if any((not isinstance(d, int)) or (d < 1 and d != -1) for d in spec.shape):
        raise StateError(f"state {spec.name!r}: shape dims must be positive ints or -1")


def _matches(spec: StateSpec, shape) -> bool:
    """Shape check; -1 is a wildcard. Bounded histories are checked per entry."""
    if len(shape) != len(spec.shape):
        return False
    return all(want in (-1, got) for want, got in zip(spec.shape, shape))


class StateHandle:
    """One node's view of one request's state during one step.

    Reads see committed values plus this step's own staged writes.
    Nothing is visible to other steps until :meth:`RequestState.commit`.
    """

    def __init__(self, store: "RequestState", node: str):
        self._store = store
        self.node = node
        self._staged: Dict[str, Any] = {}

    def _spec(self, name: str, *, write: bool) -> StateSpec:
        spec = self._store.specs.get(name)
        if spec is None:
            raise StateError(f"request {self._store.request_id}: unknown state {name!r}")
        if spec.owner != self.node:
            raise StateError(f"node {self.node!r} does not own state {name!r} (owner {spec.owner!r})")
        if write and (spec.intent == "read" or spec.lifetime == "shared"):
            raise StateError(f"state {name!r} is read-only")
        if not write and spec.intent == "write":
            raise StateError(f"state {name!r} is write-only")
        return spec

    def names(self):
        return tuple(n for n, s in self._store.specs.items() if s.owner == self.node)

    def read(self, name: str):
        """Current value: a tensor, or a list of tensors for bounded histories."""
        self._spec(name, write=False)
        if name in self._staged:
            value = self._staged[name]
        else:
            value = self._store.value(name)
        return list(value) if isinstance(value, list) else value

    def write(self, name: str, tensor: "ndl.Tensor") -> None:
        """Stage a replacement value."""
        spec = self._spec(name, write=True)
        if spec.capacity is not None:
            raise StateError(f"state {name!r} is a bounded history; use append()")
        self._staged[name] = self._store.validate(spec, tensor)

    def append(self, name: str, tensor: "ndl.Tensor") -> None:
        """Stage an append to a bounded history; oldest entries fall off."""
        spec = self._spec(name, write=True)
        if spec.capacity is None:
            raise StateError(f"state {name!r} has no capacity; use write()")
        history = self.read(name) if spec.intent != "write" else list(self._staged.get(name, []))
        history.append(self._store.validate(spec, tensor))
        self._staged[name] = history[-spec.capacity:]

    def history_tensor(self, name: str) -> "ndl.Tensor":
        """Bounded history stacked along a new leading axis (oldest first)."""
        history = self.read(name)
        if not history:
            raise StateError(f"state {name!r} is empty")
        return concat_rows([h.reshape((1,) + tuple(h.shape)) for h in history])

    @property
    def staged(self) -> Mapping[str, Any]:
        return self._staged


class RequestState:
    """All state owned by one request. Created at admission, dropped at the end."""

    def __init__(self, request_id: str, specs: Iterable[StateSpec],
                 initial: Optional[Mapping[str, Any]] = None,
                 shared: Optional[Mapping[str, Any]] = None,
                 device=None, dtype: str = "float32"):
        self.request_id = request_id
        self.device = device
        self.dtype = dtype
        self.specs: Dict[str, StateSpec] = {}
        for spec in specs:
            _check_spec(spec)
            if spec.name in self.specs:
                raise StateError(f"duplicate state name {spec.name!r}")
            self.specs[spec.name] = spec
        initial = dict(initial or {})
        unknown = set(initial) - set(self.specs)
        if unknown:
            raise StateError(f"initial values for undeclared state {sorted(unknown)}")
        self._shared = shared if shared is not None else {}
        self._values: Dict[str, Any] = {}
        for name, spec in self.specs.items():
            if spec.lifetime == "shared":
                continue
            self._values[name] = self._initial(spec, initial.get(name))
        self.version = 0
        self.closed = False

    # -- values --------------------------------------------------------------
    def _initial(self, spec: StateSpec, value):
        if spec.capacity is not None:
            return [self.validate(spec, v) for v in (value or [])][-spec.capacity:]
        if value is None:
            if -1 in spec.shape:
                raise StateError(f"state {spec.name!r} has a wildcard shape; supply an initial value")
            value = np.zeros(spec.shape, dtype=spec.dtype)
        return self.validate(spec, value)

    def validate(self, spec: StateSpec, value) -> "ndl.Tensor":
        tensor = to_tensor(value, self.device, spec.dtype or self.dtype).detach()
        if not _matches(spec, tuple(tensor.shape)):
            raise StateError(
                f"state {spec.name!r}: shape {tuple(tensor.shape)} does not match {spec.shape}"
            )
        return tensor

    def value(self, name: str):
        self._check_open()
        spec = self.specs[name]
        if spec.lifetime == "shared":
            if name not in self._shared:
                raise StateError(f"shared state {name!r} was not provided to the engine")
            return self._shared[name]
        return self._values[name]

    def snapshot(self) -> Dict[str, Any]:
        """Committed per-request values (for tests / debugging)."""
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self._values.items()}

    # -- transactions --------------------------------------------------------
    def handle(self, node: str) -> StateHandle:
        self._check_open()
        return StateHandle(self, node)

    def commit(self, handles: Iterable[StateHandle]) -> None:
        """Apply staged writes atomically, then clear step-lifetime scratch."""
        self._check_open()
        updates: Dict[str, Any] = {}
        for h in handles:
            if h._store is not self:
                raise StateError("handle belongs to a different request")
            updates.update(h.staged)
        self._values.update(updates)
        for name, spec in self.specs.items():
            if spec.lifetime == "step":
                self._values[name] = self._initial(spec, None)
        self.version += 1

    def num_tensors(self) -> int:
        return sum(len(v) if isinstance(v, list) else 1 for v in self._values.values())

    def release(self) -> None:
        """Drop every tensor this request owns."""
        self._values.clear()
        self.closed = True

    def _check_open(self):
        if self.closed:
            raise StateError(f"state of request {self.request_id} was released")
