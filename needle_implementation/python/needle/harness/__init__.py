"""Track C tooling: validation and benchmark harnesses for the Needle runtime.

Both are model-agnostic and take a :class:`ModelSpec`. ``toy_spec`` is a small
DIAMOND-shaped model for developing the tooling before DIAMOND exists.
"""
from .compare import difference
from .spec import ModelSpec
from .stack import MODES, Stack, build_stack
from .toy import ToyRollout, toy_spec
from .validation import (
    CHECKS, Report, ValidationConfig, ValidationFailure, assert_valid, validate,
)

__all__ = [
    "CHECKS", "MODES", "ModelSpec", "Report", "Stack", "ToyRollout", "ValidationConfig",
    "ValidationFailure", "assert_valid", "build_stack", "difference", "toy_spec", "validate",
]
