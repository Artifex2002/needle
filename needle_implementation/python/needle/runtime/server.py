"""Stage 5: local serving interface over the engine and scheduler.

    server = Server("configs/fusion_demo.yaml")       # or a mapping / DeploymentConfig
    rid = server.submit({"image": InputPart("image", img), "text": InputPart("text", "a cat")})
    server.result(rid)                                   # runs rounds until done (sync mode)

    with Server(cfg).running():                          # background scheduling thread
        a = server.submit(...); b = server.submit(...)   # new requests while others run
        server.events(a)                                 # request-tagged output events
        server.result(b, timeout=5)

The server only wires pieces together: registry -> model -> Engine (state,
lifecycle) -> Scheduler (batching). It contains no model-specific logic.
"""
import contextlib
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple, Union

from .config import DeploymentConfig, load_config
from .engine import TERMINAL, Engine, EngineFull, Event, RequestStatus
from .registry import REGISTRY, ModelRegistry, import_models
from .request import GenerationSettings, InputPart, Request
from .scheduler import Scheduler

FORWARDED = {"admitted", "delayed", "completed", "failed", "cancelled"}


@dataclass(frozen=True)
class OutputEvent:
    """A request-tagged event. ``kind`` is admitted|delayed|partial|completed|failed|cancelled.

    ``partial`` payloads come from ``Model.stream`` (e.g. one generated frame);
    ``failed`` carries the error. Final results are collected with ``result()``.
    """

    request_id: str
    seq: int
    kind: str
    payload: Any = None
    node: Optional[str] = None
    time: float = 0.0


class Server:
    def __init__(self, config: Union[str, Mapping[str, Any], DeploymentConfig],
                 registry: ModelRegistry = REGISTRY, clock=time.monotonic,
                 idle_wait: float = 0.05):
        self.config = config if isinstance(config, DeploymentConfig) else load_config(config)
        import_models(self.config.imports)
        self.model = registry.create(self.config.model)
        self.config.validate_placement(self.model.nodes)
        self.clock = clock
        self.idle_wait = idle_wait
        self.engine = Engine(self.model, limits=self.config.engine,
                             on_event=self._on_event, on_commit=self._on_commit)
        self.scheduler = Scheduler(self.engine, self.config.scheduler)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._events: Dict[str, Deque[OutputEvent]] = {}
        self._seq: Counter = Counter()
        self.dropped_events: Counter = Counter()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._error: Optional[BaseException] = None

    # --------------------------------------------------------------- intake
    def make_request(self, inputs: Union[Request, Mapping[str, Any]], *, outputs=(),
                     loop_limits: Optional[Mapping[str, int]] = None,
                     max_steps: Optional[int] = None, seed: Optional[int] = None,
                     extra: Optional[Mapping[str, Any]] = None,
                     request_id: str = "") -> Request:
        """Build a Request, filling generation defaults from the config."""
        if isinstance(inputs, Request):
            return inputs
        parts = {k: v if isinstance(v, InputPart) else InputPart("raw", v) for k, v in inputs.items()}
        gen = self.config.generation
        limits = {**gen.loop_limits, **(loop_limits or {})}
        settings = GenerationSettings(
            seed=seed,
            max_steps=max_steps if max_steps is not None else gen.max_steps,
            loop_limits=limits,
            extra=dict(extra or {}),
        )
        return Request(self.model.model_id, parts, outputs=tuple(outputs),
                       settings=settings, request_id=request_id)

    def submit(self, inputs, **kwargs) -> str:
        """Queue a request. Raises ``EngineFull`` under backpressure."""
        request = self.make_request(inputs, **kwargs)
        with self._cond:
            rid = self.engine.submit(request)
            self._cond.notify_all()
            return rid

    def try_submit(self, inputs, **kwargs) -> Optional[str]:
        try:
            return self.submit(inputs, **kwargs)
        except EngineFull:
            return None

    # -------------------------------------------------------------- queries
    def poll(self, request_id: str) -> RequestStatus:
        with self._lock:
            return self.engine.status(request_id)

    def events(self, request_id: str, clear: bool = True) -> List[OutputEvent]:
        """Buffered events for a request, oldest first (bounded per request)."""
        with self._lock:
            buf = self._events.get(request_id)
            if buf is None:
                return []
            out = list(buf)
            if clear:
                buf.clear()
            return out

    def result(self, request_id: str, timeout: Optional[float] = None):
        """Wait for a request to finish and return its result.

        In synchronous mode this drives scheduling rounds itself; with a
        background thread it waits. Raises ``RequestFailed`` /
        ``RequestCancelled``, or ``TimeoutError``. Collecting a result frees
        the request's retained slot and its event buffer.
        """
        deadline = None if timeout is None else self.clock() + timeout
        with self._cond:
            while self.engine.status(request_id) not in TERMINAL:
                self._raise_background_error()
                if deadline is not None and self.clock() >= deadline:
                    raise TimeoutError(f"request {request_id!r} not finished after {timeout}s")
                if self._running:
                    remaining = None if deadline is None else max(0.0, deadline - self.clock())
                    self._cond.wait(timeout=min(self.idle_wait, remaining) if remaining is not None else self.idle_wait)
                elif not self.scheduler.step():
                    raise RuntimeError(f"request {request_id!r} cannot make progress "
                                       f"({self.engine.status(request_id).value})")
            try:
                return self.engine.result(request_id)
            finally:
                self._events.pop(request_id, None)
                self._seq.pop(request_id, None)

    def cancel(self, request_id: str) -> bool:
        with self._cond:
            ok = self.engine.cancel(request_id)
            self._cond.notify_all()
            return ok

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {**self.engine.stats(), "scheduler": self.scheduler.summary(),
                    "dropped_events": sum(self.dropped_events.values())}

    # ------------------------------------------------------------ execution
    def pump(self, max_rounds: Optional[int] = None) -> int:
        """Synchronously run scheduling rounds until idle (or ``max_rounds``)."""
        rounds = 0
        while max_rounds is None or rounds < max_rounds:
            with self._cond:
                progressed = self.scheduler.step()
                self._cond.notify_all()
            if not progressed:
                break
            rounds += 1
        return rounds

    def start(self) -> None:
        """Run scheduling rounds on a background thread."""
        if self._running:
            return
        self._running = True
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="needle-server", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    @contextlib.contextmanager
    def running(self):
        self.start()
        try:
            yield self
        finally:
            self.stop()

    def _loop(self):
        try:
            while True:
                with self._cond:
                    if not self._running:
                        return
                    progressed = self.scheduler.step()
                    self._cond.notify_all()
                    if not progressed:
                        self._cond.wait(timeout=self.idle_wait)
        except BaseException as err:  # surface scheduler crashes to waiters
            with self._cond:
                self._error = err
                self._running = False
                self._cond.notify_all()

    def _raise_background_error(self):
        if self._error is not None:
            raise RuntimeError("background scheduler crashed") from self._error

    # ------------------------------------------------------------- events
    def _push(self, request_id: str, kind: str, payload=None, node=None):
        buf = self._events.get(request_id)
        if buf is None:
            buf = self._events[request_id] = deque(maxlen=self.config.serving.event_buffer)
        if len(buf) == buf.maxlen:
            self.dropped_events[request_id] += 1  # oldest event is dropped
        self._seq[request_id] += 1
        buf.append(OutputEvent(request_id, self._seq[request_id], kind, payload, node, self.clock()))
        self._cond.notify_all()

    def _on_event(self, event: Event):
        if event.kind in FORWARDED:
            self._push(event.request_id, event.kind,
                       event.detail if event.kind == "failed" else None)

    def _on_commit(self, request: Request, node: str, outputs):
        partial = self.model.stream(request, node, outputs)
        if partial is not None:
            self._push(request.request_id, "partial", partial, node)
