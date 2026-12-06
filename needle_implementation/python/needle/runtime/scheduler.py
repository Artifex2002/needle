"""Stage 4: batching and continuous scheduling over the Stage 3 engine.

One scheduling round:

1. ``engine.admit()``: arrivals join between component steps; capacity freed
   by finished requests is refilled.
2. ``engine.ready_tasks()``: every ready invocation across active requests.
   Tasks are queued per component node; each task remembers when it first
   became ready.
3. Pick a node queue fairly: by default the node whose oldest task has waited
   longest (no queue starves), or round-robin across nodes.
4. ``engine.prepare(...)`` that node's tasks and group them by the component's
   ``batch_key``. Take the group holding the oldest task and fill a batch in
   age order while ``Component.can_batch`` (row limit) and
   ``max_batch_requests`` allow.
5. ``engine.execute_prepared(batch)``: collate -> one batched forward -> split,
   commit per request. Requests at different Walks or loop iterations share a
   forward whenever the component says they are compatible.

The scheduler holds no request state and never touches cursors; it only
decides *which* compatible tasks run together and records a trace of it.
"""
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .engine import Engine, EngineFull, Prepared, Task
from .request import Request

POLICIES = ("oldest", "round_robin")


@dataclass(frozen=True)
class SchedulerConfig:
    max_batch_requests: Optional[int] = None  # requests per forward (None = no cap)
    policy: str = "oldest"                    # node-queue selection policy
    trace_limit: int = 10_000                 # bounded trace buffer

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.max_batch_requests is not None and (isinstance(self.max_batch_requests, bool)
                or not isinstance(self.max_batch_requests, int) or self.max_batch_requests < 1):
            raise ValueError("max_batch_requests must be >= 1")
        if isinstance(self.trace_limit, bool) or not isinstance(self.trace_limit, int) or self.trace_limit < 1:
            raise ValueError("trace_limit must be >= 1")


@dataclass(frozen=True)
class BatchTrace:
    """What one round did. ``queue_wait`` is per member, in seconds."""

    round: int
    node: str
    request_ids: Tuple[str, ...]
    iterations: Tuple[Tuple[Tuple[str, int], ...], ...]  # loop position of each member
    rows: int
    max_rows: Optional[int]
    queue_wait: Tuple[float, ...]
    exec_time: float
    committed: Tuple[str, ...]
    admitted: Tuple[str, ...]
    ready_queues: Dict[str, int]  # ready tasks per node at selection time
    active: int
    pending: int

    @property
    def size(self) -> int:
        return len(self.request_ids)

    @property
    def occupancy(self) -> Optional[float]:
        return None if not self.max_rows else self.rows / self.max_rows


class Scheduler:
    def __init__(self, engine: Engine, config: Optional[SchedulerConfig] = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.engine = engine
        self.config = config or SchedulerConfig()
        self.clock = clock
        self.traces: Deque[BatchTrace] = deque(maxlen=self.config.trace_limit)
        self.round = 0
        self._ready_since: Dict[int, float] = {}  # id(token) -> first seen ready
        self._rr = 0

    # ------------------------------------------------------------ intake
    def submit(self, request: Request) -> str:
        """Submit to the engine. Raises ``EngineFull`` under backpressure."""
        return self.engine.submit(request)

    def try_submit(self, request: Request) -> Optional[str]:
        """Like ``submit`` but returns ``None`` when the engine is full."""
        try:
            return self.engine.submit(request)
        except EngineFull:
            return None

    # ------------------------------------------------------------ rounds
    def step(self) -> bool:
        """Run one scheduling round. Returns False when there is no work."""
        admitted = tuple(self.engine.admit())
        tasks = self.engine.ready_tasks()
        now = self.clock()
        live = {id(t.token) for t in tasks}
        self._ready_since = {k: v for k, v in self._ready_since.items() if k in live}
        for t in tasks:
            self._ready_since.setdefault(id(t.token), now)
        if not tasks:
            return bool(admitted)

        queues: Dict[str, List[Task]] = {}
        for t in tasks:
            queues.setdefault(t.node, []).append(t)
        for q in queues.values():
            q.sort(key=lambda t: self._ready_since[id(t.token)])
        selection = self._select_prepared(queues)
        node, prepared = selection
        if not prepared:
            self._record(node, [], (), 0.0, [], admitted, queues)
            return True  # deferred work remains ready; callers may retry later

        batch = self._fill_batch(prepared)
        waits = tuple(max(0.0, now - self._ready_since[id(p.task.token)]) for p in batch)
        start = self.clock()
        committed = self.engine.execute_prepared(batch)
        elapsed = self.clock() - start
        for p in batch:
            self._ready_since.pop(id(p.task.token), None)
        self._record(node, batch, waits, elapsed, committed, admitted, queues)
        return True

    def run_until_idle(self, max_rounds: Optional[int] = None) -> int:
        rounds = 0
        while self.step():
            rounds += 1
            if max_rounds is not None and rounds >= max_rounds:
                break
        return rounds

    # --------------------------------------------------------- policies
    def _select_prepared(self, queues):
        """Oldest executable row wins; declined heads cannot lend it their age.

        Normal ready queues need one preparation. Only blocked/partially blocked
        queues require looking farther; raw head ages bound unseen priorities.
        """
        nodes = list(queues)
        if self.config.policy == "round_robin":
            nodes.sort()
            start = self._rr % len(nodes)
            order = nodes[start:]+nodes[:start]
        else:
            order = sorted(nodes, key=lambda n: (self._ready_since[id(queues[n][0].token)], n))
        best, priority = None, None
        for node in order:
            raw = (self._ready_since[id(queues[node][0].token)], node)
            if self.config.policy == "oldest" and priority is not None and priority <= raw:
                break
            prepared = self.engine.prepare(queues[node])
            if not prepared:
                continue
            if self.config.policy == "round_robin":
                self._rr = (nodes.index(node)+1) % len(nodes)
                return node, prepared
            candidate = (self._ready_since[id(prepared[0].task.token)], node)
            if priority is None or candidate < priority:
                best, priority = (node, prepared), candidate
        if self.config.policy == "round_robin":
            self._rr = (start+1) % len(nodes)
        return best if best is not None else (order[0], [])

    def _fill_batch(self, prepared: List[Prepared]) -> List[Prepared]:
        """Oldest task's compatibility group, filled in age order within limits."""
        component = self.engine.store.get(prepared[0].task.node)
        head = prepared[0]
        if head.batch_key is None:
            return [head]
        batch = [head]
        for p in prepared[1:]:
            if p.batch_key != head.batch_key:
                continue
            if (self.config.max_batch_requests is not None
                    and len(batch) >= self.config.max_batch_requests):
                break
            if component.can_batch([q.inputs for q in batch + [p]]):
                batch.append(p)
        return batch

    # ----------------------------------------------------------- tracing
    def _record(self, node, batch, waits, elapsed, committed, admitted, queues):
        self.round += 1
        stats = self.engine.stats()
        self.traces.append(BatchTrace(
            round=self.round,
            node=node,
            request_ids=tuple(p.task.request_id for p in batch),
            iterations=tuple(p.task.token.iterations for p in batch),
            rows=sum(p.rows for p in batch),
            max_rows=self.engine.store.get(node).max_batch_rows,
            queue_wait=waits,
            exec_time=elapsed,
            committed=tuple(committed),
            admitted=admitted,
            ready_queues={n: len(q) for n, q in queues.items()},
            active=stats["active"],
            pending=stats["pending"],
        ))

    def summary(self) -> Dict[str, float]:
        """Aggregate view of the trace buffer (for benchmarks)."""
        batches = [t for t in self.traces if t.size]
        if not batches:
            return {"rounds": self.round, "batches": 0}
        sizes = [t.size for t in batches]
        waits = [w for t in batches for w in t.queue_wait]
        occ = [t.occupancy for t in batches if t.occupancy is not None]
        return {
            "rounds": self.round,
            "batches": len(batches),
            "mean_batch_size": sum(sizes) / len(sizes),
            "max_batch_size": max(sizes),
            "mean_queue_wait": sum(waits) / len(waits),
            "total_exec_time": sum(t.exec_time for t in batches),
            "mean_occupancy": (sum(occ) / len(occ)) if occ else float("nan"),
            "batches_per_node": dict(Counter(t.node for t in batches)),
        }
