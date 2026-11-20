"""Model registry: name -> Model class, plus its default configuration.

Models register themselves (usually with the decorator) so a deployment config
can refer to them by name::

    @register_model("toy", defaults={"loop_limits": {"refine": 3}})
    class Toy(Model):
        ...

    model = create_model(ModelConfig("toy", device="cpu"))
"""
import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Type

from .model import Model, ModelConfig


@dataclass(frozen=True)
class RegisteredModel:
    name: str
    factory: Callable[[ModelConfig], Model]
    defaults: Mapping[str, Any] = field(default_factory=dict)  # generation defaults
    description: str = ""


class ModelRegistry:
    def __init__(self):
        self._models: Dict[str, RegisteredModel] = {}

    def register(self, name: str, factory: Callable[[ModelConfig], Model], *,
                 defaults: Optional[Mapping[str, Any]] = None, description: str = "",
                 replace: bool = False) -> None:
        if not name:
            raise ValueError("model name is required")
        existing = self._models.get(name)
        if existing is not None and not replace:
            same = getattr(existing.factory, "__qualname__", None) == getattr(factory, "__qualname__", object())
            if not same:  # same class re-imported (e.g. as __main__ and by name) is fine
                raise ValueError(f"model {name!r} is already registered")
        self._models[name] = RegisteredModel(name, factory, dict(defaults or {}), description)

    def __contains__(self, name: str) -> bool:
        return name in self._models

    def names(self):
        return tuple(sorted(self._models))

    def get(self, name: str) -> RegisteredModel:
        try:
            return self._models[name]
        except KeyError:
            raise KeyError(f"unknown model {name!r}; registered: {list(self.names())}") from None

    def create(self, config: ModelConfig) -> Model:
        model = self.get(config.model_id).factory(config)
        if not isinstance(model, Model):
            raise TypeError(f"factory for {config.model_id!r} returned {type(model).__name__}, not a Model")
        if model.model_id != config.model_id:
            raise ValueError(f"model reports id {model.model_id!r}, config says {config.model_id!r}")
        return model

    def unregister(self, name: str) -> None:
        self._models.pop(name, None)


REGISTRY = ModelRegistry()


def register_model(name: str, *, defaults: Optional[Mapping[str, Any]] = None,
                   description: str = "", registry: ModelRegistry = REGISTRY,
                   replace: bool = False):
    """Class decorator: register a ``Model`` subclass whose ``__init__`` takes a ``ModelConfig``."""
    def wrap(cls: Type[Model]) -> Type[Model]:
        registry.register(name, cls, defaults=defaults,
                          description=description or (cls.__doc__ or "").strip().split("\n")[0],
                          replace=replace)
        return cls
    return wrap


def create_model(config: ModelConfig, registry: ModelRegistry = REGISTRY) -> Model:
    return registry.create(config)


def import_models(modules) -> None:
    """Import modules so their ``@register_model`` decorators run (config ``imports:``)."""
    for name in modules:
        importlib.import_module(name)
