"""Build a runnable engine (+ optional scheduler) for a spec.

Two *modes* are exercised by the harness:

``engine``     Stage 3 ``Engine.step()``: admission, state and lifecycle, but one
               request per forward (no batching).
``scheduler``  Stage 4 ``Scheduler``: batching, fairness, refill between rounds.
"""
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional

from needle.runtime import (
    Engine, EngineFull, EngineLimits, Request, RequestCancelled, RequestFailed,
    RequestStatus, Scheduler, SchedulerConfig,
)
from needle.runtime.engine import TERMINAL

from .spec import ModelSpec

MODES = ("engine", "scheduler")


@dataclass
class Stack:
    mode: str
    model: Any
    engine: Engine
    driver: Any  # the Engine itself, or a Scheduler

    def submit(self, request: Request) -> str:
        return self.engine.submit(request)

    def try_submit(self, request: Request) -> Optional[str]:
        try:
            return self.engine.submit(request)
        except EngineFull:
            return None

    def step(self) -> bool:
        return self.driver.step()

    def run_until_idle(self, max_rounds: int = 1_000_000) -> int:
        rounds = 0
        while self.step():
            rounds += 1
            if rounds >= max_rounds:
                raise RuntimeError(f"not idle after {max_rounds} rounds")
        return rounds

    @property
    def traces(self):
        return list(self.driver.traces) if isinstance(self.driver, Scheduler) else []

    def finished(self, ids: Iterable[str]) -> Dict[str, Any]:
        """Collect every terminal request in ``ids``: id -> value or the exception raised."""
        out = {}
        for rid in ids:
            try:
                status = self.engine.status(rid)
            except KeyError:
                continue
            if status in TERMINAL:
                try:
                    out[rid] = self.engine.result(rid)
                except (RequestFailed, RequestCancelled) as err:
                    out[rid] = err
        return out


def build_stack(
    spec: ModelSpec,
    mode: str = "scheduler",
    *,
    max_active: int = 8,
    max_pending: int = 100_000,
    max_retained: int = 100_000,
    max_attempts: int = 1,
    scheduler: Optional[SchedulerConfig] = None,
    clock: Optional[Callable[[], float]] = None,
    on_event=None,
    on_commit=None,
    model=None,
    store=None,
) -> Stack:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    model = model if model is not None else spec.model_factory()
    limits = EngineLimits(max_active=max_active, max_pending=max_pending,
                          max_retained=max_retained, max_attempts=max_attempts)
    engine = Engine(model, store=store, limits=limits, on_event=on_event, on_commit=on_commit)
    if mode == "engine":
        return Stack(mode, model, engine, engine)
    kwargs = {} if clock is None else {"clock": clock}
    return Stack(mode, model, engine, Scheduler(engine, scheduler, **kwargs))
