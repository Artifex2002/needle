"""What the harness needs to know about a model, and nothing more.

The validation and benchmark harnesses are model-agnostic: they take a
:class:`ModelSpec` and drive it through the generic runtime. Anything about the
model's meaning (what the loops are called, how to build a request, how to
compute the same answer by hand) lives here, so rerunning the harness on
DIAMOND means writing one new spec and no harness code.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from needle.runtime import Model, Request


@dataclass
class ModelSpec:
    """A model under test.

    ``model_factory``      builds a *fresh* model (weights must be deterministic:
                           two calls must give identical models).
    ``make_request``       ``(index, loop_limits) -> Request``. Must be a pure
                           function of its arguments: the same index gives the
                           same inputs (and the same request id) every time, so
                           every executor sees identical actions and noise.
    ``default_loop_limits`` per-request loop caps used when a check does not vary them.
    ``reference``          optional handwritten implementation ``Request -> result``
                           that does not use the runtime (the "handwritten Needle"
                           baseline). Its result must be comparable to the runtime's.
    ``horizon_loop`` /     names of the outer (frames / rollout) and inner
    ``budget_loop``        (denoise / refinement) loops; the workload generators
                           vary these.
    ``device``             Needle device name; GPU benchmarking requires matching measurement evidence.
    ``work_counts``        expected outputs/evaluation rows for a request.
    ``evaluation_nodes``   graph nodes whose rows count as evaluations (default: all).
    ``reference_with_stream`` ``(request, emit, evaluated) -> result``; emit each
                           output when produced and report actual evaluated rows.
    ``output_unit`` / ``evaluation_unit`` label semantic work units in reports.
    """

    name: str
    model_factory: Callable[[], Model]
    make_request: Callable[[int, Mapping[str, int]], Request]
    default_loop_limits: Mapping[str, int] = field(default_factory=dict)
    reference: Optional[Callable[[Request], Any]] = None
    horizon_loop: Optional[str] = None
    budget_loop: Optional[str] = None
    device: str = "cpu"
    rtol: float = 1e-5
    atol: float = 1e-6
    # Explicit benchmark semantics. Counts are per request, not inferred from
    # loop names. Reference streaming must emit while computing, not afterward.
    work_counts: Optional[Callable[[Request], Mapping[str, int]]] = None
    evaluation_nodes: Optional[Sequence[str]] = None
    reference_with_stream: Optional[Callable[[Request, Callable[[Any], None], Callable[[int], None]], Any]] = None
    output_unit: str = "outputs"
    evaluation_unit: str = "graph_node_rows"

    def request(self, index: int, loop_limits: Optional[Mapping[str, int]] = None) -> Request:
        limits = {**self.default_loop_limits, **(loop_limits or {})}
        return self.make_request(index, limits)
