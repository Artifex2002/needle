"""Generic composite-model serving runtime on Needle (Stage 1: interfaces)."""
from .bundle import TensorBundle
from .component import Component, ComponentInputs
from .device import (
    concat_rows,
    freeze,
    inference_mode,
    is_inference,
    resolve_device,
    resolve_dtype,
    split_rows,
    to_tensor,
)
from .loading import ComponentStore
from .model import Model, ModelConfig, StateSpec, WalkStep
from .request import GenerationSettings, InputPart, Request

__all__ = [
    "TensorBundle",
    "Component",
    "ComponentInputs",
    "ComponentStore",
    "Model",
    "ModelConfig",
    "StateSpec",
    "WalkStep",
    "GenerationSettings",
    "InputPart",
    "Request",
    "concat_rows",
    "split_rows",
    "freeze",
    "inference_mode",
    "is_inference",
    "resolve_device",
    "resolve_dtype",
    "to_tensor",
]
