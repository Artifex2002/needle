"""Model interface and its configuration.

A model *declares* its computation (graph, Walks, state) and adapts raw requests
to tensors. The runtime owns execution, batching and request lifetimes. Concrete
graph types arrive with Stage 2 and state handling with Stage 3; Stage 1 fixes
the shape of the contract so those stages plug in without touching models.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .bundle import TensorBundle
from .component import Component
from .request import Request


@dataclass(frozen=True)
class ModelConfig:
    """Pure description of a model deployment. Holds no weights or devices."""

    model_id: str
    checkpoint: Optional[str] = None
    device: str = "cpu"
    dtype: str = "float32"
    batch_limits: Mapping[str, int] = field(default_factory=dict)  # node -> max rows
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WalkStep:
    """One step of a request's walk plan: run ``walk``, rebinding outputs to inputs.

    ``bind`` maps an output name of an earlier step to an input name of this one.
    """

    walk: str
    bind: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class StateSpec:
    """Minimal state declaration; Stage 3 builds ownership/lifetime handling on it."""

    name: str
    owner: str  # node that owns the state
    shape: Tuple[int, ...]
    dtype: str = "float32"
    lifetime: str = "request"  # "request" | "step" | "shared"
    capacity: Optional[int] = None  # e.g. bounded history length
    intent: str = "read_write"  # "read" | "write" | "read_write"


class Model(ABC):
    """Adapter between a model's semantics and the generic runtime."""

    def __init__(self, config: ModelConfig):
        self.config = config

    @property
    def model_id(self) -> str:
        return self.config.model_id

    # -- structure ---------------------------------------------------------------
    @property
    @abstractmethod
    def nodes(self) -> Tuple[str, ...]:
        """Names of the graph nodes (components) this model uses."""

    @abstractmethod
    def declare_graph(self) -> Any:
        """Return the model's graph declaration (concrete type defined in Stage 2)."""

    def declare_state(self) -> List[StateSpec]:
        """Per-request / shared state this model needs. Default: none."""
        return []

    @abstractmethod
    def create_component(self, node: str, device: Any, dtype: str) -> Component:
        """Build ``node``'s component with weights on ``device``/``dtype``.

        Called once per node by the component store; the result is shared by all
        requests.
        """

    # -- per-request hooks -------------------------------------------------------
    def validate_request(self, request: Request) -> None:
        if request.model_id != self.model_id:
            raise ValueError(f"request targets '{request.model_id}', model is '{self.model_id}'")

    @abstractmethod
    def process_input(self, request: Request) -> TensorBundle:
        """Decode/normalize/tokenize raw input parts into the request's tensors."""

    @abstractmethod
    def select_walks(self, request: Request) -> List[WalkStep]:
        """Request-specific sequence of Walks, decided at ingest."""

    def loop_caps(self, request: Request) -> Dict[str, int]:
        """Per-request iteration caps for named loops. Default: those in settings."""
        return dict(request.settings.loop_limits)

    def postprocess(self, request: Request, outputs: TensorBundle) -> Any:
        """Turn the request's final tensors into the client-facing result."""
        return outputs
