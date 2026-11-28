"""Workload generators for the benchmark harness.

A :class:`Workload` is a list of timed arrivals. Times are seconds from the start
of the run (open-loop: they do not depend on how fast the system is). The same
``Request`` objects (same inputs, same ids) are replayed against every executor,
so all baselines do exactly the same work.

Generators (``spec.horizon_loop`` = outer loop, e.g. frames; ``spec.budget_loop``
= inner loop, e.g. denoise steps):

``equal``           identical limits, all arrive at t=0
``staggered``       identical limits, one arrival every ``gap`` seconds
``mixed_horizons``  outer-loop limit drawn from ``choices``
``mixed_budgets``   inner-loop limit drawn from ``choices``
``bursts``          ``burst_size`` requests at once, every ``gap`` seconds
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from needle.runtime import Request

from .spec import ModelSpec


@dataclass(frozen=True)
class Arrival:
    index: int
    time: float
    request: Request

    @property
    def loop_limits(self) -> Mapping[str, int]:
        return dict(self.request.settings.loop_limits)


@dataclass
class Workload:
    name: str
    arrivals: List[Arrival]
    params: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.arrivals)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "requests": len(self), "params": self.params,
                "last_arrival_s": max((a.time for a in self.arrivals), default=0.0)}


def _need(spec: ModelSpec, attr: str) -> str:
    name = getattr(spec, attr)
    if not name:
        raise ValueError(f"spec '{spec.name}' does not define {attr}, needed by this workload")
    return name


def _build(spec: ModelSpec, name: str, times: Sequence[float], limits: Sequence[Mapping[str, int]],
           params: Mapping[str, Any], start: int = 0) -> Workload:
    arrivals = [Arrival(start + i, float(t), spec.request(start + i, lim))
                for i, (t, lim) in enumerate(zip(times, limits))]
    return Workload(name, arrivals, dict(params))


def equal(spec: ModelSpec, n: int, limits: Optional[Mapping[str, int]] = None, start: int = 0) -> Workload:
    return _build(spec, "equal", [0.0] * n, [limits or {}] * n, {"n": n, "limits": dict(limits or {})}, start)


def staggered(spec: ModelSpec, n: int, gap: float, limits: Optional[Mapping[str, int]] = None,
              start: int = 0) -> Workload:
    return _build(spec, "staggered", [i * gap for i in range(n)], [limits or {}] * n,
                  {"n": n, "gap_s": gap, "limits": dict(limits or {})}, start)


def mixed_horizons(spec: ModelSpec, n: int, choices: Sequence[int], gap: float = 0.0, seed: int = 0,
                   start: int = 0) -> Workload:
    loop = _need(spec, "horizon_loop")
    rng = np.random.default_rng(seed)
    limits = [{loop: int(rng.choice(list(choices)))} for _ in range(n)]
    return _build(spec, "mixed_horizons", [i * gap for i in range(n)], limits,
                  {"n": n, "loop": loop, "choices": list(choices), "gap_s": gap, "seed": seed}, start)


def mixed_budgets(spec: ModelSpec, n: int, choices: Sequence[int], gap: float = 0.0, seed: int = 0,
                  start: int = 0) -> Workload:
    loop = _need(spec, "budget_loop")
    rng = np.random.default_rng(seed)
    limits = [{loop: int(rng.choice(list(choices)))} for _ in range(n)]
    return _build(spec, "mixed_budgets", [i * gap for i in range(n)], limits,
                  {"n": n, "loop": loop, "choices": list(choices), "gap_s": gap, "seed": seed}, start)


def bursts(spec: ModelSpec, n_bursts: int, burst_size: int, gap: float,
           limits: Optional[Mapping[str, int]] = None, start: int = 0) -> Workload:
    n = n_bursts * burst_size
    times = [(i // burst_size) * gap for i in range(n)]
    return _build(spec, "bursts", times, [limits or {}] * n,
                  {"n_bursts": n_bursts, "burst_size": burst_size, "gap_s": gap,
                   "limits": dict(limits or {})}, start)


def standard_suite(spec: ModelSpec, n: int = 16, gap: float = 0.002, seed: int = 0) -> List[Workload]:
    """equal / staggered / mixed horizons / mixed budgets / bursts, sized by ``n``."""
    d = spec.default_loop_limits
    suite = [equal(spec, n), staggered(spec, n, gap)]
    if spec.horizon_loop:
        base = d.get(spec.horizon_loop, 2)
        suite.append(mixed_horizons(spec, n, sorted({1, base, base * 2, base * 3}), gap=gap, seed=seed))
    if spec.budget_loop:
        base = d.get(spec.budget_loop, 2)
        suite.append(mixed_budgets(spec, n, sorted({1, base, base * 2, base * 3}), gap=gap, seed=seed))
    size = max(2, n // 4)
    suite.append(bursts(spec, max(1, n // size), size, gap * size * 2))
    return suite


def warmup_workload(spec: ModelSpec, n: int = 2) -> Workload:
    """A tiny workload on request indices no real workload uses (ids are unique)."""
    return equal(spec, n, start=900_000)
