"""Deployment configuration: which model, where, with what limits.

A config is a plain mapping, usually loaded from YAML (or JSON)::

    model: fusion_demo            # registered model name
    imports: [stage5_demos]       # modules that register models
    checkpoint: null
    device: cpu                   # cpu | cuda
    dtype: float32
    placement: {}                 # node -> device; must all equal `device` for now
    batch_limits: {fuse: 8}       # node -> max rows per forward
    engine:    {max_active: 8, max_pending: 64, max_retained: 64, max_attempts: 1}
    scheduler: {max_batch_requests: null, policy: oldest}
    serving:   {event_buffer: 256}
    generation: {loop_limits: {refine: 3}, max_steps: null}
    extra: {}                     # passed to the model through ModelConfig.extra
"""
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from .engine import EngineLimits
from .model import ModelConfig
from .scheduler import SchedulerConfig

KNOWN_KEYS = {
    "model", "imports", "checkpoint", "device", "dtype", "placement", "batch_limits",
    "engine", "scheduler", "serving", "generation", "extra",
}
DEVICES = ("cpu", "cuda")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ServingConfig:
    event_buffer: int = 256          # per-request bounded output-event buffer

    def __post_init__(self):
        if self.event_buffer < 1:
            raise ConfigError("serving.event_buffer must be >= 1")


@dataclass(frozen=True)
class GenerationDefaults:
    loop_limits: Mapping[str, int] = field(default_factory=dict)
    max_steps: Optional[int] = None


@dataclass(frozen=True)
class DeploymentConfig:
    model: ModelConfig
    imports: Tuple[str, ...] = ()
    placement: Mapping[str, str] = field(default_factory=dict)
    engine: EngineLimits = field(default_factory=EngineLimits)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    generation: GenerationDefaults = field(default_factory=GenerationDefaults)

    def validate_placement(self, nodes) -> None:
        """Every node runs on the deployment device (single-device runtime)."""
        unknown = set(self.placement) - set(nodes)
        if unknown:
            raise ConfigError(f"placement names unknown nodes {sorted(unknown)}")
        off = {n: d for n, d in self.placement.items() if d != self.model.device}
        if off:
            raise ConfigError(
                f"nodes {off} are placed off the deployment device {self.model.device!r}; "
                "multi-device placement is not supported yet"
            )
        unknown_limits = set(self.model.batch_limits) - set(nodes)
        if unknown_limits:
            raise ConfigError(f"batch_limits name unknown nodes {sorted(unknown_limits)}")


def _section(raw: Mapping[str, Any], name: str, cls):
    values = dict(raw.get(name) or {})
    allowed = set(cls.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ConfigError(f"unknown {name} keys {sorted(unknown)}; allowed {sorted(allowed)}")
    try:
        return cls(**values)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"invalid {name} section: {err}") from err


def parse_config(raw: Mapping[str, Any]) -> DeploymentConfig:
    if not isinstance(raw, Mapping):
        raise ConfigError("config must be a mapping")
    unknown = set(raw) - KNOWN_KEYS
    if unknown:
        raise ConfigError(f"unknown config keys {sorted(unknown)}")
    if not raw.get("model"):
        raise ConfigError("config needs a `model` name")
    device = raw.get("device", "cpu")
    if device not in DEVICES:
        raise ConfigError(f"device must be one of {DEVICES}, got {device!r}")
    batch_limits = dict(raw.get("batch_limits") or {})
    for node, limit in batch_limits.items():
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ConfigError(f"batch_limits[{node!r}] must be a positive int")
    model = ModelConfig(
        model_id=raw["model"],
        checkpoint=raw.get("checkpoint"),
        device=device,
        dtype=raw.get("dtype", "float32"),
        batch_limits=batch_limits,
        extra=dict(raw.get("extra") or {}),
    )
    gen = dict(raw.get("generation") or {})
    unknown_gen = set(gen) - {"loop_limits", "max_steps"}
    if unknown_gen:
        raise ConfigError(f"unknown generation keys {sorted(unknown_gen)}")
    return DeploymentConfig(
        model=model,
        imports=tuple(raw.get("imports") or ()),
        placement=dict(raw.get("placement") or {}),
        engine=_section(raw, "engine", EngineLimits),
        scheduler=_section(raw, "scheduler", SchedulerConfig),
        serving=_section(raw, "serving", ServingConfig),
        generation=GenerationDefaults(dict(gen.get("loop_limits") or {}), gen.get("max_steps")),
    )


def load_config(path_or_mapping) -> DeploymentConfig:
    """Load from a ``.yaml`` / ``.yml`` / ``.json`` path, or parse a mapping."""
    if isinstance(path_or_mapping, Mapping):
        return parse_config(path_or_mapping)
    path = os.fspath(path_or_mapping)
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as err:  # pragma: no cover - depends on environment
            raise ConfigError("PyYAML is required for YAML configs; use JSON instead") from err
        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)
    return parse_config(raw)
