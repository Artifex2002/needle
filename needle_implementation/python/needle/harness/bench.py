"""Benchmark harness (Stage 9 groundwork): baselines, workloads, metrics, saved results.

    from needle.harness import toy_spec
    from needle.harness.bench import BenchConfig, run_benchmark, format_table, save_report
    from needle.harness.workloads import standard_suite

    spec = toy_spec()
    report = run_benchmark(spec, standard_suite(spec, n=16), BenchConfig())
    print(format_table(report)); save_report(report, "bench_results/toy")

Executors (all replay identical requests, so every one does the same work):

``handwritten``   the spec's runtime-free reference, one request at a time (FIFO)
``serial_graph``  the graph executor (``Engine.step``), one request at a time (FIFO)
``fixed_cohort``  batched: cohorts of ``max_active`` requests; a cohort starts when
                  it is full and the next one waits until it fully finishes
``continuous``    Stage 4 scheduler: arrivals join between rounds, freed slots refill

Ablations (``ABLATIONS``; each removes one feature from ``continuous``):

``fixed_cohort``            no continuous refill (batching kept)
``continuous_no_batching``  no batching: one request per forward (refill kept)
``continuous_same_step``    no mixed-step batching: only requests at the same loop
                            iteration share a forward (batching and refill kept)

Arrivals are open-loop (``Workload`` times, seconds from the start). The loop only
notices an arrival between component forwards, so latency includes that quantization
and any admission wait. With ``virtual_idle`` (default) idle gaps are skipped
instead of slept, so runs are fast but busy time is real.

Metrics: latency p50/p95 (arrival -> finish, includes admission wait), admission
wait, time to first output (first streamed partial, else completion), requests/s,
outputs/s, evals/s (declared evaluation-node rows), batch size and occupancy, queue wait,
scheduling overhead (busy time not spent inside component forwards), peak memory.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import numpy as np

from needle.runtime import SchedulerConfig

from .compare import difference, digest
from .spec import ModelSpec
from .stack import build_stack
from .workloads import Workload, warmup_workload

EXECUTORS = ("handwritten", "serial_graph", "fixed_cohort", "continuous")
# Stage 9 ablations of the continuous scheduler, one feature removed at a time
ABLATIONS = ("continuous_no_batching", "continuous_same_step")


class BenchmarkMismatch(AssertionError):
    """Executors produced different results for the same workload."""


# ------------------------------------------------------------------------ config
@dataclass
class BenchConfig:
    executors: Sequence[str] = EXECUTORS
    max_active: int = 8                       # cohort size / engine capacity
    max_batch_requests: Optional[int] = None  # scheduler cap on requests per forward
    warmup: int = 2                           # warmup requests, run and discarded
    repeats: int = 1
    virtual_idle: bool = True                 # skip (rather than sleep through) idle gaps
    memory: bool = False                      # extra tracemalloc pass for peak memory
    check_results: bool = True                # raise if executors disagree
    seed: int = 0
    cuda_measurement_report: Optional[str] = None


# ------------------------------------------------------------------------ plumbing
class Clock:
    """Run clock. ``idle_until`` waits (or, if virtual, skips) until time ``t``."""

    def __init__(self, virtual_idle: bool = True):
        self.virtual = virtual_idle
        self.start()

    def start(self):
        self._t0 = time.perf_counter()
        self.skipped = 0.0
        self.idle = 0.0

    def now(self) -> float:
        return time.perf_counter() - self._t0 + self.skipped

    def idle_until(self, t: float):
        gap = t - self.now()
        if gap > 0:
            if self.virtual:
                self.skipped += gap
            else:
                time.sleep(gap)
            self.idle += gap


def sync_device(device: str):
    """CPU no-op or an evidence-scoped native GPU fence; never host readback."""
    if str(device) in ('cuda','cuda()'):
        from .gpu_timing import approved
        if approved():
            from needle.measurement import synchronize
            synchronize('cuda')
            return
    if str(device) not in ('cpu', 'cpu()', 'needle.cpu()', 'cpu_numpy()'):
        raise NotImplementedError('benchmark requires tested native synchronization; CPU timing only for now')


class Instrument:
    """Counts and times every component forward (collate + forward + split)."""

    def __init__(self, store, nodes, device: str, evaluation_nodes=None):
        self.device = device
        self.evaluation_nodes = set(nodes if evaluation_nodes is None else evaluation_nodes)
        if self.evaluation_nodes-set(nodes):
            raise ValueError("unknown evaluation nodes")
        self.hook: Optional[Callable[[str, Any, Any], None]] = None
        self.reset()
        for node in nodes:
            comp = store.get(node)
            comp.execute = self._wrap(node, comp.execute)

    def reset(self):
        self.forwards = 0
        self.rows = 0
        self.requests = 0
        self.max_group = 0
        self.time = 0.0
        self.eval_rows = self.eval_forwards = self.eval_requests = self.max_eval_group = 0

    def _wrap(self, node, original):
        def execute(group, states=None):
            t0 = time.perf_counter()
            out = original(group, states=states)
            self.time += time.perf_counter() - t0
            self.forwards += 1
            self.rows += sum(g.rows for g in group)
            self.requests += len(group)
            if node in self.evaluation_nodes:
                self.eval_rows += sum(g.rows for g in group)
                self.eval_requests += len(group)
                self.eval_forwards += 1
                self.max_eval_group = max(self.max_eval_group, sum(g.rows for g in group))
            self.max_group = max(self.max_group, len(group))
            if self.hook is not None:
                self.hook(node, group, out)
            return out

        return execute


@dataclass
class RequestRecord:
    request_id: str
    index: int
    arrival: float
    admitted: Optional[float] = None
    first_output: Optional[float] = None
    finished: Optional[float] = None
    status: str = "pending"
    digest: Optional[str] = None
    first_output_enqueued: Optional[float] = None
    finished_enqueued: Optional[float] = None


@dataclass
class RunResult:
    executor: str
    workload: str
    wall: float
    idle: float
    records: List[RequestRecord]
    results: Dict[str, Any]
    forwards: Optional[int]
    forward_rows: Optional[int]
    forward_time: Optional[float]
    evals: Optional[int]
    outputs: int
    traces: List[Dict[str, Any]]
    max_active: Optional[int]
    max_batch: Optional[int] = None
    eval_forwards: Optional[int] = None
    eval_requests: Optional[int] = None
    batch_capacity: Optional[int] = None
    expected_outputs: Optional[int] = None
    expected_evals: Optional[int] = None
    peak_python_memory_bytes: Optional[int] = None
    completion_calibration_width_s: float = 0.0


# --------------------------------------------------------------------- executors
class Executor:
    name = "base"

    def __init__(self, spec: ModelSpec, cfg: BenchConfig):
        self.spec = spec
        self.cfg = cfg
        self.clock = Clock(cfg.virtual_idle)
        self.records: Dict[str, RequestRecord] = {}
        self.results: Dict[str, Any] = {}
        self.outputs = 0
        self.evals = 0
        self.reference_eval_forwards = self.reference_max_rows = 0
        self.instr: Optional[Instrument] = None

    # lifecycle: prepare() builds the model once; run() may be called repeatedly
    def prepare(self):
        raise NotImplementedError

    def reset_metrics(self):
        self.records, self.results, self.outputs = {}, {}, 0
        self.evals = 0
        self.reference_eval_forwards = self.reference_max_rows = 0
        if self.instr is not None:
            self.instr.reset()

    def _loop(self, workload: Workload):
        raise NotImplementedError

    def run(self, workload: Workload) -> RunResult:
        self.reset_metrics()
        for a in workload.arrivals:
            self.records[a.request.request_id] = RequestRecord(a.request.request_id, a.index, a.time)
        sync_device(self.spec.device)
        self.clock.start()
        from .gpu_timing import approved,CompletionTimeline
        self.timeline=CompletionTimeline(self.clock) if approved() else None
        self._loop(workload)
        sync_device(self.spec.device)
        wall = self.clock.now()
        calibration=0.
        if self.timeline is not None:
            self.timeline.resolve(wall)
            calibration=self.timeline.calibration_width_s
        for rid, rec in self.records.items():
            if rec.finished is None:
                rec.status = "unfinished"
            if rid in self.results and rec.status == "completed":
                rec.digest = digest(self.results[rid])
        return RunResult(
            executor=self.name, workload=workload.name, wall=wall, idle=self.clock.idle,
            records=list(self.records.values()), results=dict(self.results),
            completion_calibration_width_s=calibration,
            forwards=self.instr.forwards if self.instr else None,
            forward_rows=self.instr.rows if self.instr else None,
            forward_time=self.instr.time if self.instr else None,
            evals=self.instr.eval_rows if self.instr else (self.evals if self.spec.reference_with_stream else None),
            eval_forwards=self.instr.eval_forwards if self.instr else (self.reference_eval_forwards if self.spec.reference_with_stream else None),
            eval_requests=self.instr.eval_requests if self.instr else (self.reference_eval_forwards if self.spec.reference_with_stream else None),
            batch_capacity=self._batch_capacity(),
            expected_outputs=sum(self.spec.work_counts(a.request)['outputs'] for a in workload.arrivals) if self.spec.work_counts else None,
            expected_evals=sum(self.spec.work_counts(a.request)['evals'] for a in workload.arrivals) if self.spec.work_counts else None,
            outputs=self.outputs, traces=self._traces(), max_active=self._capacity(),
            max_batch=self.instr.max_eval_group if self.instr else (self.reference_max_rows if self.spec.reference_with_stream else None))

    def _stamp(self,rec,field):
        if getattr(self,'timeline',None) is not None:
            setattr(rec,field+'_enqueued',self.clock.now())
            self.timeline.mark(rec,field)
        else:
            setattr(rec,field,self.clock.now())

    def _traces(self) -> List[Dict[str, Any]]:
        return []

    def _capacity(self) -> Optional[int]:
        return None

    def _batch_capacity(self):
        return None


class Handwritten(Executor):
    name = "handwritten"

    def prepare(self):
        if self.spec.reference is None:
            raise ValueError(f"spec '{self.spec.name}' has no handwritten reference")

    def _loop(self, workload):
        for a in sorted(workload.arrivals, key=lambda a: (a.time, a.index)):
            rec = self.records[a.request.request_id]
            self.clock.idle_until(a.time)
            rec.admitted = self.clock.now()
            def emit(value):
                self.outputs += 1
                if rec.first_output is None:
                    self._stamp(rec,"first_output")
            def evaluated(rows):
                if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
                    raise ValueError("evaluation row count must be a positive integer")
                self.evals += rows
                self.reference_eval_forwards += 1
                self.reference_max_rows = max(self.reference_max_rows, rows)
            if self.spec.reference_with_stream is not None:
                value = self.spec.reference_with_stream(a.request, emit, evaluated)
            else:
                if self.spec.work_counts and self.spec.work_counts(a.request)['outputs'] != 1:
                    raise ValueError('multi-output handwritten benchmark requires reference_with_stream')
                value = self.spec.reference(a.request)
                emit(value)
            self.results[a.request.request_id] = value
            from .gpu_timing import approved
            if not approved():
                sync_device(self.spec.device)
            self._stamp(rec,"finished")
            rec.status = "completed"



class _Batched(Executor):
    """Shared engine/scheduler wiring for the engine-based executors."""

    mode = "scheduler"

    def capacity(self) -> int:
        return self.cfg.max_active

    def batch_cap(self) -> Optional[int]:
        return self.cfg.max_batch_requests

    def prepare(self):
        self.stack = build_stack(
            self.spec, self.mode, max_active=self.capacity(), max_pending=10_000_000,
            max_retained=10_000_000,
            scheduler=SchedulerConfig(max_batch_requests=self.batch_cap(), trace_limit=1_000_000),
            on_event=self._on_event, on_commit=self._on_commit)
        self.model = self.stack.model
        self.instr = Instrument(self.stack.engine.store, self.model.nodes, self.spec.device, self.spec.evaluation_nodes)
        self.open: set = set()

    def reset_metrics(self):
        super().reset_metrics()
        self.open = set()
        if self.stack.mode == "scheduler":
            self.stack.driver.traces.clear()
            self.stack.driver.round = 0

    def _on_event(self, event):
        rec = self.records.get(event.request_id)
        if rec is None:
            return
        if event.kind == "admitted":
            rec.admitted = self.clock.now()
        elif event.kind in ("completed", "failed", "cancelled"):
            if rec.first_output is None:
                self._stamp(rec,"first_output")
            self._stamp(rec,"finished")
            rec.status = event.kind

    def _on_commit(self, request, node, bundle):
        if self.model.stream(request, node, bundle) is not None:
            self.outputs += 1
            rec = self.records.get(request.request_id)
            if rec is not None and rec.first_output is None:
                self._stamp(rec,"first_output")

    def _submit(self, arrival) -> bool:
        if self.stack.try_submit(arrival.request) is None:
            return False
        self.open.add(arrival.request.request_id)
        return True

    def _collect(self):
        done = self.stack.finished(self.open)
        self.open -= set(done)
        self.results.update(done)

    def _traces(self):
        out = []
        for t in self.stack.traces:
            out.append({"round": t.round, "node": t.node, "request_ids": list(t.request_ids),
                        "iterations": [[list(p) for p in it] for it in t.iterations],
                        "rows": t.rows, "max_rows": t.max_rows, "queue_wait": list(t.queue_wait),
                        "exec_time": t.exec_time, "committed": list(t.committed),
                        "admitted": list(t.admitted), "ready_queues": dict(t.ready_queues),
                        "active": t.active, "pending": t.pending})
        return out

    def _capacity(self):
        return self.capacity()

    def _batch_capacity(self):
        return min(self.capacity(), self.batch_cap() or self.capacity())


class FixedCohort(_Batched):
    name = "fixed_cohort"

    def _loop(self, workload):
        arrivals = sorted(workload.arrivals, key=lambda a: (a.time, a.index))
        size = self.cfg.max_active
        for start in range(0, len(arrivals), size):
            cohort = arrivals[start:start + size]
            self.clock.idle_until(max(a.time for a in cohort))  # wait for a full cohort
            for a in cohort:
                if not self._submit(a):
                    raise RuntimeError("engine refused a cohort member")
            while self.stack.step():
                self._collect()
            self._collect()


class Continuous(_Batched):
    name = "continuous"

    def _loop(self, workload):
        arrivals = sorted(workload.arrivals, key=lambda a: (a.time, a.index))
        n, i = len(arrivals), 0
        backlog: Deque = deque()
        while True:
            now = self.clock.now()
            while i < n and arrivals[i].time <= now:
                backlog.append(arrivals[i])
                i += 1
            while backlog and self._submit(backlog[0]):
                backlog.popleft()
            progressed = self.stack.step()
            self._collect()
            if progressed:
                continue
            if backlog:
                raise RuntimeError("engine is full but cannot make progress")
            if i < n:
                self.clock.idle_until(arrivals[i].time)
                continue
            break


class ContinuousNoBatching(Continuous):
    """Ablation: continuous admission and refill, but never more than one request per forward."""

    name = "continuous_no_batching"

    def batch_cap(self) -> Optional[int]:
        return 1


class ContinuousSameStep(Continuous):
    """Ablation: requests batch only with others at the *same loop iteration*.

    The scheduler groups by ``batch_key``; appending each task's loop position to
    it removes mixed-step batching and nothing else.
    """

    name = "continuous_same_step"

    def prepare(self):
        super().prepare()
        engine = self.stack.engine
        original = engine.prepare

        def prepare(tasks):
            prepared = original(tasks)
            for p in prepared:
                if p.inputs.batch_key is not None:
                    p.inputs.batch_key = (p.inputs.batch_key, p.task.token.iterations)
            return prepared

        engine.prepare = prepare


class SerialGraph(Continuous):
    """Graph executor, strictly one request at a time (FIFO), no batching.

    Uses ``Engine.step()`` with ``max_active=1``. ``SerialExecutor`` itself cannot
    serve this role: it has no state store, so it cannot run stateful components
    (e.g. a frame history).
    """

    name = "serial_graph"
    mode = "engine"

    def capacity(self) -> int:
        return 1


FACTORIES: Dict[str, Callable[[ModelSpec, BenchConfig], Executor]] = {
    "handwritten": Handwritten, "serial_graph": SerialGraph,
    "fixed_cohort": FixedCohort, "continuous": Continuous,
    "continuous_no_batching": ContinuousNoBatching, "continuous_same_step": ContinuousSameStep,
}


# ------------------------------------------------------------------------ metrics
def pct(values: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(values, q)) if len(values) else None


def summarize(run: RunResult) -> Dict[str, Any]:
    recs = run.records
    done = [r for r in recs if r.status == "completed"]
    lat = [r.finished - r.arrival for r in done]
    wait = [r.admitted - r.arrival for r in done if r.admitted is not None]
    ttfo = [r.first_output - r.arrival for r in done if r.first_output is not None]
    busy = max(run.wall - run.idle, 1e-12)
    waits = [w for t in run.traces for w in t["queue_wait"]]
    out: Dict[str, Any] = {
        "requests": len(recs), "completed": len(done),
        "failed": sum(r.status in ("failed", "cancelled") for r in recs),
        "unfinished": sum(r.status in ("pending", "unfinished") for r in recs),
        "wall_s": run.wall, "busy_s": busy, "idle_s": run.idle,
        "requests_per_s": len(done) / run.wall if run.wall > 0 else None,
        "outputs": run.outputs, "outputs_per_s": run.outputs / run.wall if run.wall > 0 else None,
        "evals": run.evals, "evals_per_s": run.evals / run.wall if run.evals is not None and run.wall > 0 else None,
        "latency_p50_s": pct(lat, 50), "latency_p95_s": pct(lat, 95),
        "latency_mean_s": float(np.mean(lat)) if lat else None,
        "admission_wait_p50_s": pct(wait, 50), "admission_wait_p95_s": pct(wait, 95),
        "ttfo_p50_s": pct(ttfo, 50), "ttfo_p95_s": pct(ttfo, 95),
        "forwards": run.forwards,
        "eval_forwards": run.eval_forwards,
        "expected_outputs": run.expected_outputs, "expected_evals": run.expected_evals,
        "work_counts_match": (run.outputs == run.expected_outputs and run.evals == run.expected_evals)
        if run.expected_outputs is not None else None,
        "mean_batch_size": (run.evals / run.eval_forwards) if run.eval_forwards else None,
        "mean_batch_requests": run.eval_requests / run.eval_forwards if run.eval_forwards else None,
        "batch_request_capacity": run.batch_capacity,
        "batch_occupancy": ((run.eval_requests / run.eval_forwards) / run.batch_capacity)
        if run.eval_forwards and run.batch_capacity else None,
        "queue_wait_mean_s": float(np.mean(waits)) if waits else None,
        "queue_wait_p95_s": pct(waits, 95),
        "forward_time_s": run.forward_time,
        "scheduling_overhead_frac": (1.0 - run.forward_time / busy) if run.forward_time is not None else None,
        "max_batch_size": run.max_batch,
        "peak_python_memory_mb": run.peak_python_memory_bytes / 2**20 if run.peak_python_memory_bytes is not None else None,
        "peak_native_memory_mb": None, "peak_device_memory_mb": None,
        "completion_calibration_width_s": run.completion_calibration_width_s,
    }
    return out


def median_summary(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for key in summaries[0]:
        vals = [s[key] for s in summaries if s[key] is not None]
        out[key] = all(vals) if vals and isinstance(vals[0], bool) else (statistics.median(vals) if vals else None)
    return out


# ------------------------------------------------------------------------ driver
@dataclass
class BenchRun:
    workload: Dict[str, Any]
    executor: str
    summary: Dict[str, Any]
    repeats: List[Dict[str, Any]]
    agrees_with: Optional[str] = None
    agree: Optional[bool] = None
    mismatch: Optional[str] = None
    records: List[Dict[str, Any]] = field(default_factory=list)
    traces: List[Dict[str, Any]] = field(default_factory=list)
    repetition_records: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BenchReport:
    meta: Dict[str, Any]
    config: Dict[str, Any]
    spec: str
    runs: List[BenchRun]

    def get(self, workload: str, executor: str) -> BenchRun:
        for r in self.runs:
            if r.workload["name"] == workload and r.executor == executor:
                return r
        raise KeyError((workload, executor))


def environment(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True,
                                timeout=5).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True,
                                    text=True, timeout=5).stdout.strip())
    except Exception:
        commit, dirty = None, None
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv), "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "NEEDLE_BACKEND": os.environ.get("NEEDLE_BACKEND"), "git_commit": commit, "git_dirty": dirty,
    }
    meta.update(extra or {})
    return meta


def _peak_memory(spec: ModelSpec, name: str, cfg: BenchConfig, workload: Workload) -> int:
    ex = FACTORIES[name](spec, cfg)
    ex.prepare()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        ex.run(workload)
        return max(0, tracemalloc.get_traced_memory()[1] - base)
    finally:
        tracemalloc.stop()


def run_benchmark(spec,workloads,cfg=None,progress=None):
    from .gpu_timing import benchmark_scope
    cfg=cfg or BenchConfig()
    gpu=str(spec.device) in ('cuda','cuda()')
    with benchmark_scope(spec.device,cfg.cuda_measurement_report):
        if gpu and (cfg.virtual_idle or cfg.memory):
            raise ValueError('CUDA requires real arrival time; measure memory separately in a fresh process')
        report=_run_benchmark(spec,workloads,cfg,progress)
    if gpu:
        report.meta.update(timing='GPU-ready completion estimates from deferred stream-0 events, final host correlation bracket; native device fences only at workload boundaries',
            forward_time_scope='CPU submission time, not GPU work; scheduling overhead fraction suppressed',
            memory='separate fresh-process native payload measurement; not total VRAM')
        for run in report.runs:
            for summary in [run.summary]+run.repeats:
                summary['forward_time_s']=None
                summary['scheduling_overhead_frac']=None
    return report


def _run_benchmark(spec: ModelSpec, workloads: Sequence[Workload], cfg: Optional[BenchConfig] = None,
                  progress: Optional[Callable[[str], None]] = None) -> BenchReport:
    cfg = cfg or BenchConfig()
    sync_device(spec.device)  # fail before loading/executing on unsupported hardware
    names = [n for n in cfg.executors if not (n == "handwritten" and spec.reference is None)]
    unknown = set(names)-set(FACTORIES)
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f'invalid executors {names}; unknown: {sorted(unknown)}')
    if cfg.repeats < 1 or cfg.max_active < 1 or cfg.warmup < 0:
        raise ValueError('positive repeats/capacity and nonnegative warmup required')
    warm = warmup_workload(spec, cfg.warmup) if cfg.warmup else None
    executors = {}
    for name in names:
        ex = FACTORIES[name](spec, cfg)
        ex.prepare()
        if warm is not None:
            ex.run(warm)
        executors[name] = ex
    runs, mismatches, execution_order = [], [], []
    baseline = "serial_graph" if "serial_graph" in names else names[0]
    for wl in workloads:
        wanted_ids = {a.request.request_id for a in wl.arrivals}
        if len(wanted_ids) != len(wl.arrivals):
            raise ValueError('workload request IDs must be unique')
        reps = {name: [] for name in names}
        errors = {name: [] for name in names}
        for repeat in range(cfg.repeats):
            order = names if repeat % 2 == 0 else list(reversed(names))
            execution_order.append(dict(workload=wl.name, repeat=repeat, executors=list(order)))
            for name in order:
                if progress:
                    progress(f"{wl.name} / repeat {repeat+1} / {name}")
                reps[name].append(executors[name].run(wl))
            # Check every repetition, including failures/missing/extra results.
            wants = reps[baseline][-1].results
            for name in names:
                run = reps[name][-1]
                messages = []
                if set(run.results) != wanted_ids or set(wants) != wanted_ids:
                    messages.append('missing or extra request results')
                if any(r.status != 'completed' for r in run.records):
                    messages.append('request failed, cancelled or unfinished')
                if run.expected_outputs is not None and (run.outputs != run.expected_outputs or run.evals != run.expected_evals):
                    messages.append(f'work counts differ: outputs={run.outputs}/{run.expected_outputs}, evals={run.evals}/{run.expected_evals}')
                for rid in sorted(wanted_ids & set(wants) & set(run.results)):
                    got, want = run.results[rid], wants[rid]
                    message = ('missing or failed' if isinstance(want, BaseException) or isinstance(got, BaseException)
                               else difference(got, want, spec.rtol, spec.atol, rid))
                    if message:
                        messages.append(f'{rid}: {message}')
                        break
                if messages:
                    detail = f'repeat {repeat+1}: '+"; ".join(messages)
                    errors[name].append(detail)
                    mismatches.append(f'{wl.name}/{name}: {detail}')
        for name in names:
            summaries = [summarize(run) for run in reps[name]]
            if cfg.memory:
                peak = _peak_memory(spec, name, cfg, wl)
                for summary in summaries:
                    summary['peak_python_memory_mb'] = peak/2**20
            first = reps[name][0]
            runs.append(BenchRun(workload=wl.describe(), executor=name, summary=median_summary(summaries), repeats=summaries,
                agrees_with=baseline, agree=not errors[name], mismatch="; ".join(errors[name]) or None,
                records=[asdict(r) for r in first.records], traces=first.traces,
                repetition_records=[dict(repeat=i+1, records=[asdict(r) for r in run.records], traces=run.traces)
                                    for i, run in enumerate(reps[name])]))
    meta = environment(dict(benchmark_schema=2, execution_order=execution_order, output_unit=spec.output_unit,
        evaluation_unit=spec.evaluation_unit, evaluation_nodes=spec.evaluation_nodes,
        timing='synchronous CPU wall clock; no per-component output readback',
        memory='tracemalloc Python-tracked allocations only; native/device bytes unavailable'))
    report = BenchReport(meta, {**asdict(cfg), "executors": names}, spec.name, runs)
    if mismatches and cfg.check_results:
        raise BenchmarkMismatch("executors disagree:\n  " + "\n  ".join(mismatches))
    return report


# ----------------------------------------------------------------------- output
def _ms(x):
    return "-" if x is None else f"{x * 1000:8.2f}"


def _f(x, spec="8.1f"):
    return "-" if x is None else format(x, spec)


def format_table(report: BenchReport) -> str:
    head = (f"{'workload':<16}{'executor':<24}{'req/s':>8}{'lat p50':>9}{'lat p95':>9}{'ttfo p50':>9}"
            f"{'out/s':>9}{'evals/s':>9}{'batch':>7}{'occ':>6}{'ovh%':>6}{'ok':>4}")
    lines = [f"benchmark: {report.spec}  (latencies in ms)", head, "-" * len(head)]
    for r in report.runs:
        s = r.summary
        lines.append(
            f"{r.workload['name']:<16}{r.executor:<24}{_f(s['requests_per_s']):>8}"
            f"{_ms(s['latency_p50_s']):>9}{_ms(s['latency_p95_s']):>9}{_ms(s['ttfo_p50_s']):>9}"
            f"{_f(s['outputs_per_s']):>9}{_f(s['evals_per_s']):>9}{_f(s['mean_batch_size'], '7.2f'):>7}"
            f"{_f(s['batch_occupancy'], '6.2f'):>6}"
            f"{_f(None if s['scheduling_overhead_frac'] is None else s['scheduling_overhead_frac'] * 100, '6.1f'):>6}"
            f"{'yes' if r.agree else 'NO':>4}")
    return "\n".join(lines)


def save_report(report: BenchReport, outdir: str, command: Optional[str] = None) -> str:
    """Write ``results.json`` (everything, incl. per-request records and scheduler traces),
    ``summary.csv`` and ``command.txt``. Returns the directory."""
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(asdict(report), f, indent=1, default=str)
    keys = list(report.runs[0].summary) if report.runs else []
    with open(os.path.join(outdir, "summary.csv"), "w") as f:
        f.write(",".join(["workload", "executor", "agree"] + keys) + "\n")
        for r in report.runs:
            f.write(",".join([r.workload["name"], r.executor, str(r.agree)]
                             + ["" if r.summary[k] is None else repr(r.summary[k]) for k in keys]) + "\n")
    with open(os.path.join(outdir, "command.txt"), "w") as f:
        f.write((command or report.meta["command"]) + "\n")
    return outdir
