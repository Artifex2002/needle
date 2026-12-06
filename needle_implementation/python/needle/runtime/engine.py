"""Stage 3 engine: many requests, runtime-owned state, explicit lifecycle.

Lifecycle of one request::

    submit -> PENDING --admit--> ACTIVE --(steps)--> COMPLETED | FAILED | CANCELLED
                 ^                                         |
                 +-- retry while admission is delayed      +-- held until result() is collected

Each step of an active request is:

    declare   state specs come from Model.declare_state() (checked once, at engine build)
    admit     cursor + RequestState created, initial_state applied
    prepare   Component.prepare_inputs; None declines and leaves the step ready
    forward   Component.execute with one StateHandle per request (writes are staged)
    commit    cursor.complete(...) then RequestState.commit(...): state and the
              graph cursor advance only after the forward succeeded

Scheduler boundary (the Stage 4 contract): ``ready_tasks()`` lists ready work
across all active requests, ``prepare(tasks)`` prepares one node's tasks (each
carries its ``batch_key``) and ``execute_prepared(group)`` runs one compatible
group as one batched forward. ``execute(tasks)`` does both. ``step()`` is a minimal serial scheduler
built on those two calls; Stage 4 replaces it with batching and fairness
policies without changing the engine.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

from .device import inference_mode
from .interpreter import ExecutionCursor, ExecutionLimitError, ReadyNode, SerialExecutor
from .loading import ComponentStore
from .model import Model
from .request import Request
from .state import RequestState, StateError, owned_state_tensor


class RequestStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = (RequestStatus.COMPLETED, RequestStatus.FAILED, RequestStatus.CANCELLED)


class EngineFull(RuntimeError):
    """Backpressure: the pending queue is at capacity; resubmit later."""


class RequestFailed(RuntimeError):
    pass


class RequestCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class EngineLimits:
    """Capacity bounds. Every queue and buffer the engine keeps is bounded."""

    max_active: int = 8              # requests with live cursors/state
    max_pending: int = 64            # submitted but not yet admitted
    max_retained: int = 64           # reserved execution/terminal result slots
    max_attempts: int = 1            # forward attempts per step before failing

    def __post_init__(self):
        for name in ("max_active", "max_pending", "max_retained", "max_attempts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, eq=False)
class Task:
    """One ready invocation of one request. Pass back to ``execute`` unchanged."""

    request_id: str
    token: ReadyNode

    @property
    def node(self) -> str:
        return self.token.node


@dataclass(frozen=True, eq=False)
class Prepared:
    """A task whose component inputs are prepared (``inputs.batch_key`` set)."""

    task: Task
    inputs: Any  # ComponentInputs

    @property
    def batch_key(self):
        return self.inputs.batch_key

    @property
    def rows(self) -> int:
        return self.inputs.rows


@dataclass(frozen=True)
class Event:
    """Lifecycle notification for the serving layer (Stage 5)."""

    kind: str            # submitted|admitted|delayed|declined|step|completed|failed|cancelled
    request_id: str
    detail: Any = None


@dataclass
class _Active:
    request: Request
    cursor: ExecutionCursor
    state: RequestState
    attempts: int = 0
    cancel_requested: bool = False
    used_nodes: set = field(default_factory=set)


@dataclass
class _Finished:
    status: RequestStatus
    value: Any = None


class Engine:
    def __init__(
        self,
        model: Model,
        store: Optional[ComponentStore] = None,
        limits: Optional[EngineLimits] = None,
        *,
        shared_state: Optional[Dict[str, Any]] = None,
        admission: Optional[Callable[[Request], bool]] = None,
        on_event: Optional[Callable[[Event], None]] = None,
        on_commit: Optional[Callable[[Request, str, Any], None]] = None,
    ):
        self.model = model
        self.executor = SerialExecutor(model, store)  # validates graph vs. nodes
        self.store = self.executor.store
        self.limits = limits or EngineLimits()
        self.admission = admission
        self.on_event = on_event
        self.on_commit = on_commit  # (request, node, committed outputs bundle)
        self.shared_state = dict(shared_state or {})
        # declare: check the model's state declarations once, up front.
        self.state_specs = list(model.declare_state())
        names = [s.name for s in self.state_specs]
        if len(set(names)) != len(names):
            raise StateError("duplicate state names in declare_state()")
        unknown = {s.owner for s in self.state_specs} - set(model.nodes)
        if unknown:
            raise StateError(f"state owners are not model nodes: {sorted(unknown)}")
        missing = [s.name for s in self.state_specs
                   if s.lifetime == "shared" and s.name not in self.shared_state]
        if missing:
            raise StateError(f"shared state not provided: {missing}")

        # One owned shared-state snapshot per engine; request reads cannot mutate it.
        self.shared_state = {spec.name: owned_state_tensor(spec, self.shared_state[spec.name],
            self.store.device, self.store.dtype) for spec in self.state_specs if spec.lifetime == 'shared'}

        self._pending: Deque[Request] = deque()
        self._active: "OrderedDict[str, _Active]" = OrderedDict()
        self._finished: "OrderedDict[str, _Finished]" = OrderedDict()
        self._known: set = set()  # ids pending/active/finished-uncollected
        self._reserved_results: set = set()  # execution/terminal slots, released only by result()
        self._pending_cancelled: set = set()  # bounded by the pending queue
        self._rr = 0  # round-robin pointer for step()

    # ------------------------------------------------------------------ intake
    def submit(self, request: Request) -> str:
        """Queue a request. Raises ``EngineFull`` when the pending queue is full."""
        self.model.validate_request(request)
        rid = request.request_id
        if rid in self._known:
            raise ValueError(f"request id {rid!r} is already in the engine")
        if len(self._pending) >= self.limits.max_pending:
            raise EngineFull(f"pending queue full ({self.limits.max_pending})")
        self._pending.append(request)
        self._known.add(rid)
        self._emit("submitted", rid)
        return rid

    def admit(self) -> List[str]:
        """Move pending requests to active while capacity allows. FIFO.

        If the ``admission`` policy refuses the head request it stays queued
        (retryable) and admission stops for this round, preserving order.
        Admission also pauses while uncollected results fill ``max_retained``.
        """
        self._apply_cancellations()
        admitted = []
        while (self._pending
               and len(self._active) < self.limits.max_active
               and self._has_result_slot()):
            request = self._pending[0]
            if self.admission is not None and not self.admission(request):
                self._emit("delayed", request.request_id)
                break
            self._pending.popleft()
            rid = request.request_id
            self._reserve_result(rid)
            try:
                cursor = self.executor.start(request)
                with inference_mode():
                    state = RequestState(
                        rid, self.state_specs, self.model.initial_state(request),
                        shared=self.shared_state, device=self.store.device,
                        dtype=self.store.dtype,
                    )
            except Exception as err:  # bad plan or bad initial state
                self._finish(rid, RequestStatus.FAILED, err)
                continue
            self._active[rid] = _Active(request, cursor, state)
            admitted.append(rid)
            self._emit("admitted", rid)
            if cursor.done:  # e.g. a passthrough-only Walk
                self._complete(rid)
        return admitted

    # --------------------------------------------------- scheduler boundary
    def ready_tasks(self) -> List[Task]:
        """All ready invocations across active requests, in admission order."""
        self._apply_cancellations()
        tasks = []
        for rid in list(self._active):
            act = self._active[rid]
            try:
                tokens = act.cursor.ready()
            except ExecutionLimitError as err:
                self._finish(rid, RequestStatus.FAILED, err)
                continue
            tasks.extend(Task(rid, tok) for tok in tokens)
        return tasks

    def prepare(self, tasks: Sequence[Task]) -> List["Prepared"]:
        """Prepare ready tasks of one node. Declined tasks are dropped (they stay
        ready). The result carries each request's ``batch_key`` for grouping."""
        tasks = [t for t in tasks if t.request_id in self._active]
        if not tasks:
            return []
        nodes = {t.node for t in tasks}
        if len(nodes) != 1:
            raise ValueError(f"a group must target one node, got {sorted(nodes)}")
        node = nodes.pop()
        for t in tasks:
            if not any(t.token is r for r in self._active[t.request_id].cursor.ready()):
                raise ValueError(f"stale task for request {t.request_id!r} node {node!r}")
        component = self.store.get(node)
        out = []
        with inference_mode():
            for t in tasks:
                prepared = component.prepare_inputs(t.request_id, t.token.inputs, walk=t.token.walk)
                if prepared is None:
                    self._emit("declined", t.request_id, node)
                    continue
                out.append(Prepared(t, prepared))
        return out

    def execute(self, tasks: Sequence[Task]) -> List[str]:
        """Prepare and run one group of tasks (same node) as one batched forward."""
        return self.execute_prepared(self.prepare(tasks))

    def execute_prepared(self, group: Sequence["Prepared"]) -> List[str]:
        """Run prepared tasks of one node as a single batched forward.

        Returns the ids of requests whose step was committed. A forward failure
        leaves every request in the group unchanged; each is retried up to
        ``max_attempts`` then failed. Row order follows ``group`` order.
        """
        group = [p for p in group if p.task.request_id in self._active]
        if not group:
            return []
        nodes = {p.task.node for p in group}
        if len(nodes) != 1:
            raise ValueError(f"a group must target one node, got {sorted(nodes)}")
        node = nodes.pop()
        component = self.store.get(node)
        kept = [p.task for p in group]
        handles = [self._active[t.request_id].state.handle(node) for t in kept]
        for t in kept:
            self._active[t.request_id].used_nodes.add(node)

        # forward (nothing is committed yet)
        try:
            results = component.execute([p.inputs for p in group], states=handles)
            if len(results) != len(group):
                raise ValueError(f"{node!r} returned {len(results)} results for {len(group)} requests")
        except Exception as err:
            for t in kept:
                act = self._active[t.request_id]
                act.attempts += 1
                if act.attempts >= self.limits.max_attempts:
                    self._finish(t.request_id, RequestStatus.FAILED, err)
            return []

        # commit: cursor first (validates outputs), then state
        committed = []
        for t, result, handle in zip(kept, results, handles):
            act = self._active.get(t.request_id)
            if act is None:
                continue
            try:
                act.cursor.complete(t.token, result, stop_loops=result.meta.get("stop_loops", ()))
                act.state.commit([handle])
            except Exception as err:
                self._finish(t.request_id, RequestStatus.FAILED, err)
                continue
            act.attempts = 0
            committed.append(t.request_id)
            self._emit("step", t.request_id, node)
            if self.on_commit is not None:
                self.on_commit(act.request, node, result)
            if act.cursor.done:
                self._complete(t.request_id)
        self._apply_cancellations()
        return committed

    # ------------------------------------------------- minimal scheduler
    def step(self) -> bool:
        """Admit, then run one ready task (round-robin over requests).

        Returns False when there is nothing left to do.
        """
        admitted = self.admit()
        tasks = self.ready_tasks()
        if not tasks:
            return bool(admitted) or bool(self._pending and self._can_admit())
        order = list(dict.fromkeys(t.request_id for t in tasks))
        rid = order[self._rr % len(order)]
        self._rr += 1
        task = next(t for t in tasks if t.request_id == rid)
        self.execute([task])
        return True

    def run_until_idle(self, max_steps: Optional[int] = None) -> int:
        steps = 0
        while self.step():
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        return steps

    # ----------------------------------------------------------- control
    def cancel(self, request_id: str) -> bool:
        """Cancel a request. Pending: removed now. Active: at the next safe
        boundary (between component steps). Returns False if unknown/finished."""
        for i, req in enumerate(self._pending):
            if req.request_id == request_id:
                # delete by position: deque.remove() compares Requests with ==, which
                # compares their payloads and raises for ndarray inputs
                if self._has_result_slot():
                    del self._pending[i]
                    self._reserve_result(request_id)
                    self._finish(request_id, RequestStatus.CANCELLED, None)
                else:
                    self._pending_cancelled.add(request_id)
                return True
        act = self._active.get(request_id)
        if act is None:
            return False
        act.cancel_requested = True
        return True

    def status(self, request_id: str) -> RequestStatus:
        if request_id in self._finished:
            return self._finished[request_id].status
        if request_id in self._active:
            return RequestStatus.ACTIVE
        if any(r.request_id == request_id for r in self._pending):
            return RequestStatus.PENDING
        raise KeyError(f"unknown or already-collected request {request_id!r}")

    def result(self, request_id: str):
        """Collect a finished request's result and free its retained slot."""
        fin = self._finished.get(request_id)
        if fin is None:
            raise KeyError(f"request {request_id!r} has no result yet ({self.status(request_id).value})")
        del self._finished[request_id]
        self._known.discard(request_id)
        self._reserved_results.remove(request_id)
        if fin.status is RequestStatus.FAILED:
            raise RequestFailed(f"request {request_id!r} failed: {fin.value!r}") from fin.value
        if fin.status is RequestStatus.CANCELLED:
            raise RequestCancelled(f"request {request_id!r} was cancelled")
        return fin.value

    def stats(self) -> Dict[str, int]:
        return {
            "pending": len(self._pending),
            "active": len(self._active),
            "retained": len(self._finished),
            "state_tensors": sum(a.state.num_tensors() for a in self._active.values()),
        }

    def state_of(self, request_id: str) -> Dict[str, Any]:
        """Committed state snapshot of an active request (tests/debugging)."""
        return self._active[request_id].state.snapshot()

    # ---------------------------------------------------------- internals
    def _can_admit(self) -> bool:
        return (len(self._active) < self.limits.max_active
                and self._has_result_slot()
                and (self.admission is None or self.admission(self._pending[0])))

    def _has_result_slot(self):
        return len(self._reserved_results) < self.limits.max_retained

    def _reserve_result(self, rid):
        if not self._has_result_slot():
            raise EngineFull("result capacity exhausted; collect a terminal result")
        self._reserved_results.add(rid)

    def _apply_cancellations(self):
        for rid in [r for r, a in self._active.items() if a.cancel_requested]:
            self._finish(rid, RequestStatus.CANCELLED, None)
        if self._pending_cancelled and self._has_result_slot():
            remaining = deque()
            for request in self._pending:
                if request.request_id in self._pending_cancelled and self._has_result_slot():
                    self._reserve_result(request.request_id)
                    self._finish(request.request_id, RequestStatus.CANCELLED, None)
                else:
                    remaining.append(request)
            self._pending = remaining

    def _complete(self, rid: str):
        act = self._active[rid]
        outputs = act.cursor.outputs
        try:
            if act.request.outputs:
                outputs = outputs.select(act.request.outputs)
            value = self.model.postprocess(act.request, outputs)
        except Exception as err:
            self._finish(rid, RequestStatus.FAILED, err)
            return
        self._finish(rid, RequestStatus.COMPLETED, value)

    def _finish(self, rid: str, status: RequestStatus, value: Any):
        if rid not in self._reserved_results:
            raise RuntimeError("terminal result has no reserved slot")
        self._pending_cancelled.discard(rid)
        act = self._active.pop(rid, None)
        if act is not None:
            act.state.release()
            for node in act.used_nodes:
                self.store.get(node).cleanup_request(rid)
            act.cursor = None  # drop edge intermediates
        self._finished[rid] = _Finished(status, value)
        self._emit(status.value, rid, value if status is RequestStatus.FAILED else None)

    def _emit(self, kind: str, rid: str, detail: Any = None):
        if self.on_event is not None:
            self.on_event(Event(kind, rid, detail))
