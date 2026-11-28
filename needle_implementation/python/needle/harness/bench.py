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
outputs/s (frames/tokens), evals/s (request-steps on the spec's eval_nodes), batch size and occupancy, queue wait,
scheduling overhead (busy time not spent inside component forwards), Python peak memory.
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


def sync_device(device: str, bundles=()):
    """Make asynchronous device work finish before reading a clock (CUDA)."""
    if "cuda" not in str(device):
        return
    for b in bundles:
        for t in b.tensors.values():
            t.numpy()  # copying to host blocks until the kernels are done
            return


class Instrument:
    """Counts and times every component forward (collate + forward + split)."""

    def __init__(self, store, nodes, device: str, eval_nodes=None):
        self.device = device
        unknown = set(eval_nodes or ()) - set(nodes)
        if unknown:
            raise ValueError(f"eval_nodes not in the model: {sorted(unknown)}")
        self.eval_nodes = frozenset(nodes if eval_nodes is None else eval_nodes)
        self.hook: Optional[Callable[[str, Any, Any], None]] = None
        self.reset()
        for node in nodes:
            comp = store.get(node)
            comp.execute = self._wrap(node, comp.execute)

    def reset(self):
        self.forwards = 0
        self.rows = 0
        self.evals = 0           # request-steps on eval nodes
        self.eval_forwards = 0   # batched forwards of eval nodes
        self.max_group = 0
        self.time = 0.0

    def _wrap(self, node, original):
        def execute(group, states=None):
            t0 = time.perf_counter()
            out = original(group, states=states)
            sync_device(self.device, out)
            self.time += time.perf_counter() - t0
            self.forwards += 1
            self.rows += sum(g.rows for g in group)
            if node in self.eval_nodes:
                self.evals += len(group)
                self.eval_forwards += 1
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
    eval_forwards: Optional[int]
    outputs: Optional[int]
    traces: List[Dict[str, Any]]
    max_active: Optional[int]
    max_batch: Optional[int] = None
    peak_memory_bytes: Optional[int] = None


# --------------------------------------------------------------------- executors
class Executor:
    name = "base"

    def __init__(self, spec: ModelSpec, cfg: BenchConfig):
        self.spec = spec
        self.cfg = cfg
        self.clock = Clock(cfg.virtual_idle)
        self.records: Dict[str, RequestRecord] = {}
        self.results: Dict[str, Any] = {}
        self.emitted: Dict[str, int] = {}
        self.instr: Optional[Instrument] = None

    # lifecycle: prepare() builds the model once; run() may be called repeatedly
    def prepare(self):
        raise NotImplementedError

    def reset_metrics(self):
        self.records, self.results, self.emitted = {}, {}, {}
        if self.instr is not None:
            self.instr.reset()

    def _loop(self, workload: Workload):
        raise NotImplementedError

    def run(self, workload: Workload) -> RunResult:
        self.reset_metrics()
        for a in workload.arrivals:
            self.records[a.request.request_id] = RequestRecord(a.request.request_id, a.index, a.time)
        self.clock.start()
        self._loop(workload)
        sync_device(self.spec.device)
        wall = self.clock.now()
        outputs = self._count_outputs()
        for rid, rec in self.records.items():
            if rec.finished is None:
                rec.status = "unfinished"
            if rid in self.results and rec.status == "completed":
                rec.digest = digest(self.results[rid])
        return RunResult(
            executor=self.name, workload=workload.name, wall=wall, idle=self.clock.idle,
            records=list(self.records.values()), results=dict(self.results),
            forwards=self.instr.forwards if self.instr else None,
            forward_rows=self.instr.rows if self.instr else None,
            forward_time=self.instr.time if self.instr else None,
            evals=self.instr.evals if self.instr else None,
            eval_forwards=self.instr.eval_forwards if self.instr else None,
            outputs=outputs, traces=self._traces(), max_active=self._capacity(),
            max_batch=self.instr.max_group if self.instr else None)

    def _count_outputs(self) -> Optional[int]:
        """Output units produced: streamed partials (frames/tokens), or one per completed
        request that streams nothing. ``None`` if this executor cannot observe them."""
        return None

    def _traces(self) -> List[Dict[str, Any]]:
        return []

    def _capacity(self) -> Optional[int]:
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
            self.results[a.request.request_id] = self.spec.reference(a.request)
            sync_device(self.spec.device)
            rec.first_output = rec.finished = self.clock.now()  # no partial outputs: first == last
            rec.status = "completed"


class _Batched(Executor):
    """Shared engine/scheduler wiring for the engine-based executors."""

    mode = "scheduler"

    def capacity(self) -> int:
        return self.cfg.max_active

    def batch_cap(self) -> Optional[int]:
        return self.cfg.max_batch_requests

    def prepare(self):
        cfg = self.cfg
        self.stack = build_stack(
            self.spec, self.mode, max_active=self.capacity(), max_pending=10_000_000,
            max_retained=10_000_000,
            scheduler=SchedulerConfig(max_batch_requests=self.batch_cap(), trace_limit=1_000_000),
            on_event=self._on_event, on_commit=self._on_commit)
        self.model = self.stack.model
        self.instr = Instrument(self.stack.engine.store, self.model.nodes, self.spec.device,
                                self.spec.eval_nodes)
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
            rec.finished = self.clock.now()
            rec.status = event.kind
            if rec.first_output is None:
                rec.first_output = rec.finished

    def _on_commit(self, request, node, bundle):
        if self.model.stream(request, node, bundle) is not None:
            self.emitted[request.request_id] = self.emitted.get(request.request_id, 0) + 1
            rec = self.records.get(request.request_id)
            if rec is not None and rec.first_output is None:
                rec.first_output = self.clock.now()

    def _count_outputs(self) -> int:
        return sum(self.emitted.get(rid, 0) or (rec.status == "completed")
                   for rid, rec in self.records.items())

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


def _rate(count: Optional[int], wall: float) -> Optional[float]:
    return count / wall if count is not None and wall > 0 else None


def _same_work_counts(runs: Sequence["BenchRun"]):
    """The handwritten baseline has no graph to instrument. It runs the same requests as
    the runtime executors (the agreement gate checks the results), so it takes their
    output and evaluation counts. Without a fully completed runtime run they stay unknown."""
    source = next((r for r in runs if r.executor != "handwritten"
                   and all(s["completed"] == s["requests"] for s in r.repeats)), None)
    if source is None:
        return
    for run in runs:
        if run.executor != "handwritten" or not run.agree:
            continue
        for s in run.repeats:
            if s["completed"] != s["requests"]:
                continue
            for key in ("outputs", "evals"):
                s[key] = source.repeats[0][key]
                s[f"{key}_per_s"] = _rate(s[key], s["wall_s"])
        run.summary = median_summary(run.repeats)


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
        "outputs": run.outputs, "outputs_per_s": _rate(run.outputs, run.wall),
        "evals": run.evals, "evals_per_s": _rate(run.evals, run.wall),
        "latency_p50_s": pct(lat, 50), "latency_p95_s": pct(lat, 95),
        "latency_mean_s": float(np.mean(lat)) if lat else None,
        "admission_wait_p50_s": pct(wait, 50), "admission_wait_p95_s": pct(wait, 95),
        "ttfo_p50_s": pct(ttfo, 50), "ttfo_p95_s": pct(ttfo, 95),
        "forwards": run.forwards,
        "mean_batch_size": (run.evals / run.eval_forwards) if run.eval_forwards else None,
        "batch_occupancy": ((run.forward_rows / run.forwards) / run.max_active)
        if run.forwards and run.max_active else None,
        "queue_wait_mean_s": float(np.mean(waits)) if waits else None,
        "queue_wait_p95_s": pct(waits, 95),
        "forward_time_s": run.forward_time,
        "scheduling_overhead_frac": (1.0 - run.forward_time / busy) if run.forward_time is not None else None,
        "max_batch_size": run.max_batch,
        # tracemalloc sees Python allocations only, not native (C++) or device tensor memory
        "python_peak_memory_mb": run.peak_memory_bytes / 2**20 if run.peak_memory_bytes is not None else None,
    }
    return out


def median_summary(summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for key in summaries[0]:
        vals = [s[key] for s in summaries if s[key] is not None]
        out[key] = statistics.median(vals) if vals else None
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


def run_benchmark(spec: ModelSpec, workloads: Sequence[Workload], cfg: Optional[BenchConfig] = None,
                  progress: Optional[Callable[[str], None]] = None) -> BenchReport:
    cfg = cfg or BenchConfig()
    names = [n for n in cfg.executors if not (n == "handwritten" and spec.reference is None)]
    unknown = set(names) - set(FACTORIES)
    if unknown:
        raise ValueError(f"unknown executors {sorted(unknown)}; available: {sorted(FACTORIES)}")
    warm = warmup_workload(spec, cfg.warmup) if cfg.warmup else None
    executors = {}
    for n in names:
        ex = FACTORIES[n](spec, cfg)
        ex.prepare()
        if warm is not None:
            ex.run(warm)  # warm caches/allocators; metrics are reset by the next run
        executors[n] = ex

    runs: List[BenchRun] = []
    mismatches: List[str] = []
    for wl in workloads:
        results: Dict[str, Dict[str, Any]] = {}
        wl_runs: List[BenchRun] = []
        for n in names:
            if progress:
                progress(f"{wl.name} / {n}")
            reps = []
            for _ in range(max(1, cfg.repeats)):
                run = executors[n].run(wl)
                reps.append(run)
            first = reps[0]
            if cfg.memory:
                first.peak_memory_bytes = _peak_memory(spec, n, cfg, wl)
            results[n] = first.results
            summaries = [summarize(r) for r in reps]
            if cfg.memory:
                for s in summaries:
                    s["python_peak_memory_mb"] = first.peak_memory_bytes / 2**20
            wl_runs.append(BenchRun(
                workload=wl.describe(), executor=n, summary=median_summary(summaries), repeats=summaries,
                records=[asdict(r) for r in first.records], traces=first.traces))
        # every executor must have computed the same answers for the same requests
        baseline = "serial_graph" if "serial_graph" in results else names[0]
        for br in wl_runs:
            br.agrees_with = baseline
            br.agree, br.mismatch = True, None
            for rid, want in results[baseline].items():
                got = results[br.executor].get(rid)
                if isinstance(want, BaseException) or isinstance(got, BaseException) or got is None:
                    msg = f"{rid}: missing or failed"
                else:
                    msg = difference(got, want, spec.rtol, spec.atol, rid)
                if msg:
                    br.agree, br.mismatch = False, msg
                    mismatches.append(f"{wl.name}/{br.executor} vs {baseline}: {msg}")
                    break
        _same_work_counts(wl_runs)
        runs.extend(wl_runs)

    report = BenchReport(environment(), {**asdict(cfg), "executors": names}, spec.name, runs)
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
