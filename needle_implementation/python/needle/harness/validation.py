"""Validation harness (Stage 8 groundwork): reusable checks for any ``Model``.

    from needle.harness import validate, toy_spec
    report = validate(toy_spec())
    print(report.format())
    report.raise_if_failed()

Every check compares the runtime against *isolated* execution (one request alone
in a fresh engine) and/or a handwritten reference, so a check can only pass if
batching, interleaving and lifecycle handling leave results unchanged.

Checks (each runs per mode, ``engine`` = Stage 3 serial, ``scheduler`` = Stage 4):

``batched_equals_isolated``   all requests together == each request alone
``order_invariance``          submission/batch-row order does not change results
``staggered_arrivals``        requests arriving between rounds, with refill
``mixed_limits_independent``  mixed loop limits finish independently (scheduler)
``cancellation_cleanup``      cancelled requests clean up; survivors unaffected
``failure_cleanup``           transient failures leave no corrupt state; permanent
                              failures clean up
``streamed_outputs_match``    streamed partial outputs (frames/tokens): none dropped,
                              duplicated or reordered vs. isolated runs
``no_autograd_history``       no tensor produced or kept carries an autograd graph
``bounded_memory``            queues, state and live tensors stay bounded over a long run
``matches_reference``         isolated runtime == handwritten reference (if given)

CLI:  PYTHONPATH=python python -m needle.harness validate [--n 12] [--json out.json]
"""
import gc
import json
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import needle as ndl
from needle.runtime import (
    ComponentStore, Engine, EngineFull, RequestCancelled, RequestFailed,
    RequestStatus, SchedulerConfig,
)

from .compare import difference
from .spec import ModelSpec
from .stack import MODES, Stack, build_stack


class ValidationFailure(AssertionError):
    """A check found a real discrepancy."""


def fail(message: str):
    raise ValidationFailure(message)


class CheckSkipped(Exception):
    """A check did not exercise what it is meant to test. Reported as SKIP, never PASS."""


def skip(message: str):
    raise CheckSkipped(message)


# ----------------------------------------------------------------------- config
@dataclass
class ValidationConfig:
    n_requests: int = 12
    seed: int = 0
    modes: Tuple[str, ...] = MODES
    max_active: int = 4                 # smaller than n_requests so refill is exercised
    loop_limit_choices: Optional[Mapping[str, Sequence[int]]] = None  # default: derived from the spec
    permutations: int = 3
    require_batching: bool = False      # fail if the scheduler never batched >1 request
    strict_failure_isolation: bool = False  # fail if a poisoned request takes down its batch-mates
    memory_waves: int = 6
    memory_wave_size: int = 0           # 0 => 3 * max_active
    tensor_slack: int = 8               # tolerated growth in live tensors between waves
    max_rounds: int = 200_000


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    seconds: float = 0.0
    error: Optional[str] = None
    skipped: bool = False    # nothing was tested; ``passed`` stays True so it does not fail the gate


@dataclass
class Report:
    spec: str
    results: List[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def failures(self) -> List[CheckResult]:
        return [r for r in self.results if not r.passed]

    def skips(self) -> List[CheckResult]:
        return [r for r in self.results if r.skipped]

    def format(self) -> str:
        width = max((len(r.name) for r in self.results), default=10)
        ran = [r for r in self.results if not r.skipped]
        summary = f"{sum(r.passed for r in ran)}/{len(ran)} checks passed"
        if self.skips():
            summary += f", {len(self.skips())} skipped (not tested)"
        lines = [f"validation of '{self.spec}': {summary}"]
        for r in self.results:
            mark = "SKIP" if r.skipped else "PASS" if r.passed else "FAIL"
            lines.append(f"  [{mark}] {r.name:<{width}}  {r.detail}  ({r.seconds:.2f}s)")
            if r.error:
                lines.extend("         " + ln for ln in r.error.rstrip().splitlines()[-6:])
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"spec": self.spec, "passed": self.passed,
                "results": [r.__dict__ for r in self.results]}

    def raise_if_failed(self):
        if not self.passed:
            raise ValidationFailure(self.format())


# ---------------------------------------------------------------------- context
class Context:
    """Per-run shared inputs: the request set and its isolated reference results."""

    def __init__(self, spec: ModelSpec, cfg: ValidationConfig):
        self.spec = spec
        self.cfg = cfg
        self.choices = dict(cfg.loop_limit_choices or default_choices(spec))
        self.requests = make_requests(spec, cfg.n_requests, cfg.seed, self.choices)
        ids = [r.request_id for r in self.requests]
        if len(set(ids)) != len(ids):
            fail("spec.make_request must give every index a unique request_id")
        self._reference: Optional[Dict[str, Any]] = None
        self._streams: Optional[Dict[str, list]] = None

    @property
    def streams(self) -> Dict[str, list]:
        if self._streams is None:
            self._streams = isolated_streams(self.spec, self.requests)
        return self._streams

    @property
    def reference(self) -> Dict[str, Any]:
        if self._reference is None:
            self._reference = isolated_results(self.spec, self.requests)
        return self._reference

    def new_stack(self, mode: str, **kwargs) -> Stack:
        kwargs.setdefault("max_active", self.cfg.max_active)
        return build_stack(self.spec, mode, **kwargs)

    def compare(self, got: Mapping[str, Any], label: str, ids: Optional[Sequence[str]] = None):
        for rid in ids if ids is not None else self.reference:
            if rid not in got:
                fail(f"{label}: no result for {rid}")
            if isinstance(got[rid], BaseException):
                fail(f"{label}: {rid} raised {got[rid]!r}")
            diff = difference(got[rid], self.reference[rid], self.spec.rtol, self.spec.atol, rid)
            if diff:
                fail(f"{label}: {diff}")


def default_choices(spec: ModelSpec) -> Dict[str, List[int]]:
    return {name: sorted({1, max(1, d - 1), d, d + 2}) for name, d in spec.default_loop_limits.items()}


def make_requests(spec: ModelSpec, n: int, seed: int, choices: Mapping[str, Sequence[int]], start: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(start, start + n):
        limits = {k: int(rng.choice(list(v))) for k, v in choices.items()}
        out.append(spec.request(i, limits))
    return out


def isolated_results(spec: ModelSpec, requests) -> Dict[str, Any]:
    """Each request alone in its own engine (one shared set of loaded weights)."""
    model = spec.model_factory()
    store = ComponentStore(model)
    out = {}
    for r in requests:
        engine = Engine(model, store=store)
        engine.submit(r)
        engine.run_until_idle()
        out[r.request_id] = engine.result(r.request_id)
    return out


def drain(stack: Stack, ids: Sequence[str], max_rounds: int) -> Dict[str, Any]:
    stack.run_until_idle(max_rounds)
    done = stack.finished(ids)
    missing = [i for i in ids if i not in done]
    if missing:
        fail(f"requests never finished: {missing}")
    return done


def assert_clean(stack: Stack, label: str):
    stats = stack.engine.stats()
    bad = {k: v for k, v in stats.items() if v}
    if bad:
        fail(f"{label}: engine not clean after run: {bad}")


# ----------------------------------------------------------------------- checks
def check_batched_equals_isolated(ctx: Context, mode: str) -> str:
    stack = ctx.new_stack(mode)
    for r in ctx.requests:
        stack.submit(r)
    got = drain(stack, [r.request_id for r in ctx.requests], ctx.cfg.max_rounds)
    ctx.compare(got, f"{mode} vs isolated")
    assert_clean(stack, mode)
    sizes = [t.size for t in stack.traces if t.size]
    biggest = max(sizes, default=1)
    if mode == "scheduler" and ctx.cfg.require_batching and ctx.cfg.n_requests > 1 and biggest < 2:
        fail("scheduler never batched more than one request")
    return f"{len(got)} requests equal isolated; max batch {biggest}"


def check_order_invariance(ctx: Context, mode: str) -> str:
    rng = np.random.default_rng(ctx.cfg.seed + 1)
    orders = [list(reversed(range(len(ctx.requests))))]
    orders += [list(rng.permutation(len(ctx.requests))) for _ in range(ctx.cfg.permutations)]
    for k, order in enumerate(orders):
        stack = ctx.new_stack(mode)
        for i in order:
            stack.submit(ctx.requests[i])
        got = drain(stack, [r.request_id for r in ctx.requests], ctx.cfg.max_rounds)
        ctx.compare(got, f"{mode} order #{k}")
    return f"{len(orders)} submission orders give identical results"


def check_staggered_arrivals(ctx: Context, mode: str) -> str:
    stack = ctx.new_stack(mode)
    n = len(ctx.requests)
    arrival = [i // 2 + (i % 3) for i in range(n)]  # round at which each request shows up
    order = sorted(range(n), key=lambda i: (arrival[i], i))
    nxt, rnd, midrun = 0, 0, 0
    while True:
        while nxt < n and arrival[order[nxt]] <= rnd:
            if stack.engine.stats()["active"] > 0:
                midrun += 1
            stack.submit(ctx.requests[order[nxt]])
            nxt += 1
        progressed = stack.step()
        rnd += 1
        if not progressed and nxt >= n:
            break
        if rnd > ctx.cfg.max_rounds:
            fail("staggered run did not terminate")
    got = stack.finished([r.request_id for r in ctx.requests])
    ctx.compare(got, f"{mode} staggered")
    assert_clean(stack, mode)
    if not midrun:
        skip("no request joined while others were active, so mid-run arrival was not tested "
             "(results still equal isolated)")
    return f"{midrun} requests joined while others were active; all equal isolated"


def check_mixed_limits_independent(ctx: Context, mode: str) -> str:
    if mode != "scheduler":
        skip("needs the scheduler")
    limits = {tuple(sorted(r.settings.loop_limits.items())) for r in ctx.requests}
    if len(limits) < 2:
        skip("spec has no loop limits to vary")
    stack = ctx.new_stack(mode)
    for r in ctx.requests:
        stack.submit(r)
    drain(stack, [r.request_id for r in ctx.requests], ctx.cfg.max_rounds)
    last = {}
    for t in stack.traces:
        for rid in t.committed:
            last[rid] = t.round
    if len(set(last.values())) < 2:
        fail("requests with different loop limits all finished in the same round")
    return f"{len(limits)} distinct limit settings finished at {len(set(last.values()))} different rounds"


def check_cancellation_cleanup(ctx: Context, mode: str) -> str:
    stack = ctx.new_stack(mode)
    ids = [r.request_id for r in ctx.requests]
    for r in ctx.requests:
        stack.submit(r)
    # advance a few rounds so some requests are mid-run, but stop once half have finished:
    # short (e.g. one-step) models would otherwise complete before anything is cancelled
    for _ in range(3):
        stack.step()
        if 2 * stack.engine.stats()["retained"] >= len(ids):
            break
    targets = {ids[0], ids[len(ids) // 2], ids[-1]}
    cancelled_now = {rid for rid in targets if stack.engine.cancel(rid)}
    got = drain(stack, ids, ctx.cfg.max_rounds)
    cancelled = {rid for rid, v in got.items() if isinstance(v, RequestCancelled)}
    if not cancelled:
        fail("nothing was cancelled (cancellation not exercised; raise n_requests?)")
    if not cancelled <= cancelled_now:
        fail(f"requests cancelled that nobody cancelled: {sorted(cancelled - cancelled_now)}")
    ctx.compare(got, f"{mode} survivors", [i for i in ids if i not in cancelled])
    assert_clean(stack, mode)
    return f"{len(cancelled)} cancelled; {len(ids) - len(cancelled)} survivors equal isolated; engine empty"


def inject_failure(stack: Stack, target: str, times: Optional[int]) -> Dict[str, int]:
    """Make every forward that includes ``target`` raise *after* running (so staged
    state writes exist and must be discarded). ``times=None`` means always."""
    count = {"raised": 0}
    for node in stack.model.nodes:
        comp = stack.engine.store.get(node)
        original = comp.execute

        def wrapped(group, states=None, _orig=original):
            result = _orig(group, states=states)
            if any(g.request_id == target for g in group) and (times is None or count["raised"] < times):
                count["raised"] += 1
                raise RuntimeError("injected failure")
            return result

        comp.execute = wrapped
    return count


def check_failure_cleanup(ctx: Context, mode: str) -> str:
    ids = [r.request_id for r in ctx.requests]
    target = ids[1] if len(ids) > 1 else ids[0]

    # 1. transient: fail twice, retry succeeds, nothing may be corrupted by the failed attempts
    stack = ctx.new_stack(mode, max_attempts=3)
    count = inject_failure(stack, target, times=2)
    for r in ctx.requests:
        stack.submit(r)
    got = drain(stack, ids, ctx.cfg.max_rounds)
    if count["raised"] != 2:
        fail(f"transient failure was not injected ({count['raised']} raised)")
    ctx.compare(got, f"{mode} after transient failures")
    assert_clean(stack, f"{mode} transient")

    # 2. permanent: the request fails; everything is cleaned up; others unaffected or cleanly failed
    stack = ctx.new_stack(mode, max_attempts=1)
    inject_failure(stack, target, times=None)
    for r in ctx.requests:
        stack.submit(r)
    got = drain(stack, ids, ctx.cfg.max_rounds)
    if not isinstance(got[target], RequestFailed):
        fail(f"poisoned request {target} did not fail (got {got[target]!r})")
    failed = {rid for rid, v in got.items() if isinstance(v, RequestFailed)}
    collateral = sorted(failed - {target})
    if collateral and ctx.cfg.strict_failure_isolation:
        fail(f"failure of {target} also failed batch-mates {collateral}")
    survivors = [i for i in ids if i not in failed]
    ctx.compare(got, f"{mode} survivors of permanent failure", survivors)
    assert_clean(stack, f"{mode} permanent")
    note = f"; collateral: {len(collateral)} batch-mate(s) also failed" if collateral else ""
    return f"transient retried cleanly; permanent failure cleaned up{note}"


def stream_collector(model):
    """``on_commit`` hook that logs every streamed partial output per request, in order."""
    log: Dict[str, list] = defaultdict(list)

    def on_commit(request, node, bundle):
        out = model.stream(request, node, bundle)
        if out is not None:
            log[request.request_id].append((node, out))

    return log, on_commit


def isolated_streams(spec: ModelSpec, requests) -> Dict[str, list]:
    model = spec.model_factory()
    store = ComponentStore(model)
    log, hook = stream_collector(model)
    for r in requests:
        engine = Engine(model, store=store, on_commit=hook)
        engine.submit(r)
        engine.run_until_idle()
        engine.result(r.request_id)
    return dict(log)


def check_streamed_outputs_match(ctx: Context, mode: str) -> str:
    want = ctx.streams
    if not want:
        skip("model streams no partial outputs")
    model = ctx.spec.model_factory()
    log, hook = stream_collector(model)
    stack = ctx.new_stack(mode, model=model, on_commit=hook)
    for r in ctx.requests:
        stack.submit(r)
    drain(stack, [r.request_id for r in ctx.requests], ctx.cfg.max_rounds)
    total = 0
    for rid, expected in want.items():
        got = log.get(rid, [])
        if len(got) != len(expected):
            fail(f"{mode}: {rid} streamed {len(got)} partial outputs, isolated run streamed {len(expected)}"
                 " (dropped or duplicated)")
        for k, ((n1, a), (n2, b)) in enumerate(zip(got, expected)):
            diff = None if n1 == n2 else f"node {n1!r} vs {n2!r}"
            diff = diff or difference(a, b, ctx.spec.rtol, ctx.spec.atol, f"{rid} partial #{k}")
            if diff:
                fail(f"{mode}: streamed output differs from isolated run: {diff}")
        total += len(got)
    extra = set(log) - set(want)
    if extra:
        fail(f"{mode}: partial outputs for unexpected requests {sorted(extra)}")
    return f"{total} streamed outputs over {len(want)} requests match isolated order and values"



def _tensor_problems(bundle_or_value, where: str, out: List[str]):
    if isinstance(bundle_or_value, ndl.Tensor):
        t = bundle_or_value
        if t.requires_grad or not t.is_leaf():
            out.append(f"{where}: requires_grad={t.requires_grad}, leaf={t.is_leaf()}")
    elif isinstance(bundle_or_value, (list, tuple)):
        for i, v in enumerate(bundle_or_value):
            _tensor_problems(v, f"{where}[{i}]", out)
    elif isinstance(bundle_or_value, dict):
        for k, v in bundle_or_value.items():
            _tensor_problems(v, f"{where}.{k}", out)


def count_tensors() -> int:
    gc.collect()
    return sum(1 for o in gc.get_objects() if isinstance(o, ndl.Tensor))


def count_grad_graph_tensors() -> int:
    gc.collect()
    return sum(1 for o in gc.get_objects()
               if isinstance(o, ndl.Tensor) and o.requires_grad and not o.is_leaf())


def check_no_autograd_history(ctx: Context, mode: str) -> str:
    problems: List[str] = []
    holder: Dict[str, Stack] = {}
    checked = [0]

    def on_commit(request, node, bundle):
        checked[0] += 1
        if len(problems) < 5:
            _tensor_problems(dict(bundle.tensors), f"{request.request_id}/{node} output", problems)
            _tensor_problems(holder["s"].engine.state_of(request.request_id),
                             f"{request.request_id}/{node} state", problems)

    stack = ctx.new_stack(mode, on_commit=on_commit)
    holder["s"] = stack
    for r in ctx.requests:
        stack.submit(r)
    drain(stack, [r.request_id for r in ctx.requests], ctx.cfg.max_rounds)
    if problems:
        fail("autograd history retained: " + "; ".join(problems[:3]))
    alive = count_grad_graph_tensors()
    if alive:
        fail(f"{alive} tensors with an autograd graph are still alive after the run")
    return f"{checked[0]} committed outputs and states carry no autograd history"


def check_bounded_memory(ctx: Context, mode: str) -> str:
    cfg = ctx.cfg
    wave = cfg.memory_wave_size or 3 * cfg.max_active
    stack = ctx.new_stack(mode, max_active=cfg.max_active, max_pending=cfg.max_active,
                          max_retained=cfg.max_active)
    limits = stack.engine.limits
    warm = ctx.spec.request(9_999, _choice(ctx, 0))  # loads the weights, then take the baseline
    stack.submit(warm)
    stack.run_until_idle(cfg.max_rounds)
    stack.finished([warm.request_id])
    base = count_tensors()
    peaks, live, collected, index = [], [], 0, 0
    total = cfg.memory_waves * wave
    inflight: List[str] = []
    wave_peak, boundary = 0, wave
    guard = 0
    while collected < total:
        guard += 1
        if guard > cfg.max_rounds:
            fail("bounded-memory run did not terminate")
        while index < total:
            req = ctx.spec.request(10_000 + index, _choice(ctx, index))
            if stack.try_submit(req) is None:
                break
            inflight.append(req.request_id)
            index += 1
        progressed = stack.step()
        stats = stack.engine.stats()
        if (stats["active"] > limits.max_active or stats["pending"] > limits.max_pending
                or stats["retained"] > limits.max_retained):
            fail(f"engine exceeded its bounds: {stats} vs {limits}")
        wave_peak = max(wave_peak, stats["state_tensors"])
        done = stack.finished(inflight)
        collected += len(done)
        inflight = [i for i in inflight if i not in done]
        if collected >= boundary or collected >= total:
            peaks.append(wave_peak)
            live.append(count_tensors())
            wave_peak, boundary = 0, boundary + wave
        if not progressed and not inflight and index >= total:
            break
    assert_clean(stack, mode)
    # state is bounded by what the model declares: capacity (or 1) per spec, per active request
    per_request = sum(s.capacity or 1 for s in stack.engine.state_specs if s.lifetime != "shared")
    bound = per_request * limits.max_active
    if max(peaks) > bound:
        fail(f"state tensors peaked at {max(peaks)}, above the declared bound {bound} "
             f"({per_request} per request x {limits.max_active} active)")
    if live[-1] > base + cfg.tensor_slack:
        fail(f"{live[-1] - base} tensors outlive the run (leak): baseline {base}, per-wave {live}")
    return (f"{total} requests in {len(peaks)} waves; peak state tensors {max(peaks)} <= {bound}; "
            f"live tensors {base} -> {live[-1]} after the last wave")


def _choice(ctx: Context, index: int) -> Dict[str, int]:
    rng = np.random.default_rng(ctx.cfg.seed * 7919 + index)
    return {k: int(rng.choice(list(v))) for k, v in ctx.choices.items()}


def check_matches_reference(ctx: Context, mode: str) -> str:
    if ctx.spec.reference is None:
        skip("spec has no handwritten reference")
    for r in ctx.requests:
        want = ctx.spec.reference(r)
        diff = difference(ctx.reference[r.request_id], want, ctx.spec.rtol, ctx.spec.atol, r.request_id)
        if diff:
            fail(f"runtime differs from the handwritten reference: {diff}")
    return f"{len(ctx.requests)} requests equal the handwritten reference"


# name -> (function, modes it applies to; None = all configured modes, "once" = run a single time)
CHECKS: Dict[str, Tuple[Callable[[Context, str], str], Optional[Sequence[str]]]] = {
    "matches_reference": (check_matches_reference, ("once",)),
    "batched_equals_isolated": (check_batched_equals_isolated, None),
    "order_invariance": (check_order_invariance, None),
    "staggered_arrivals": (check_staggered_arrivals, None),
    "mixed_limits_independent": (check_mixed_limits_independent, ("scheduler",)),
    "cancellation_cleanup": (check_cancellation_cleanup, None),
    "failure_cleanup": (check_failure_cleanup, None),
    "streamed_outputs_match": (check_streamed_outputs_match, None),
    "no_autograd_history": (check_no_autograd_history, None),
    "bounded_memory": (check_bounded_memory, None),
}


def validate(spec: ModelSpec, config: Optional[ValidationConfig] = None,
             only: Optional[Sequence[str]] = None) -> Report:
    """Run the checks against ``spec`` and return a :class:`Report` (never raises on failure)."""
    cfg = config or ValidationConfig()
    unknown = set(only or ()) - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; available: {sorted(CHECKS)}")
    report = Report(spec.name)
    try:
        ctx = Context(spec, cfg)
        _ = ctx.reference  # isolated runs double as a smoke test of the spec itself
    except Exception:
        report.results.append(CheckResult("setup", False, "could not build requests / isolated reference",
                                          0.0, traceback.format_exc()))
        return report
    for name, (fn, modes) in CHECKS.items():
        if only and name not in only:
            continue
        run_modes = ["once"] if modes == ("once",) else [m for m in cfg.modes if modes is None or m in modes]
        for mode in run_modes:
            label = name if mode == "once" else f"{name}[{mode}]"
            start = time.perf_counter()
            try:
                detail = fn(ctx, "scheduler" if mode == "once" else mode)
                result = CheckResult(label, True, detail)
            except CheckSkipped as note:
                result = CheckResult(label, True, str(note), skipped=True)
            except ValidationFailure as err:
                result = CheckResult(label, False, str(err))
            except Exception as err:  # a crash inside the runtime is also a failed check
                result = CheckResult(label, False, f"{type(err).__name__}: {err}", error=traceback.format_exc())
            result.seconds = time.perf_counter() - start
            report.results.append(result)
    return report


def assert_valid(spec: ModelSpec, config: Optional[ValidationConfig] = None, **kwargs) -> Report:
    report = validate(spec, config, **kwargs)
    report.raise_if_failed()
    return report
