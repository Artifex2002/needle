"""Generic request type: ID, target model, input parts, requested outputs, settings."""
import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

_counter = itertools.count()


@dataclass(frozen=True)
class GenerationSettings:
    """Model-agnostic generation controls.

    ``loop_limits`` maps a named graph loop to a per-request iteration cap
    (the runtime clamps each loop to ``min(graph max, cap)``). Anything
    model-specific goes in ``extra`` and is interpreted by the model adapter.
    """

    seed: Optional[int] = None
    max_steps: Optional[int] = None
    loop_limits: Mapping[str, int] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        for name, cap in self.loop_limits.items():
            if cap < 1:
                raise ValueError(f"loop limit for '{name}' must be >= 1, got {cap}")


@dataclass(frozen=True)
class InputPart:
    """One raw input as supplied by the client, before model preprocessing.

    ``payload`` is opaque to the runtime (text, ndarray, bytes, ...). Decoding,
    normalization and tokenization belong in model adapters, so the runtime
    never requires every model to understand every modality.
    """

    modality: str
    payload: Any
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Request:
    model_id: str
    inputs: Mapping[str, InputPart]
    outputs: Tuple[str, ...] = ()
    settings: GenerationSettings = field(default_factory=GenerationSettings)
    request_id: str = ""

    def __post_init__(self):
        if not self.model_id:
            raise ValueError("model_id is required")
        if not self.request_id:
            object.__setattr__(self, "request_id", f"req-{next(_counter)}")
        object.__setattr__(self, "inputs", dict(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        for name, part in self.inputs.items():
            if not isinstance(part, InputPart):
                raise TypeError(f"input '{name}' must be an InputPart, got {type(part).__name__}")

    def input(self, name: str) -> InputPart:
        try:
            return self.inputs[name]
        except KeyError:
            raise KeyError(
                f"request {self.request_id} has no input '{name}'; has {list(self.inputs)}"
            ) from None

    def modalities(self) -> Tuple[str, ...]:
        return tuple(sorted({p.modality for p in self.inputs.values()}))
