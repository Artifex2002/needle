"""Named tensor bundles.

Tensors are kept strictly separate from scalar/control metadata so the runtime
can move/batch/free tensors without inspecting model-specific control values.
"""
from typing import Any, Dict, Iterator, Mapping, Optional

import needle as ndl

_SCALAR_TYPES = (bool, int, float, str, bytes, type(None))


def _is_plain_meta(value: Any) -> bool:
    if isinstance(value, _SCALAR_TYPES):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_plain_meta(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_plain_meta(v) for k, v in value.items())
    return False


class TensorBundle:
    """Immutable-by-convention mapping of names -> tensors, plus plain metadata."""

    __slots__ = ("_tensors", "_meta")

    def __init__(
        self,
        tensors: Optional[Mapping[str, "ndl.Tensor"]] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ):
        tensors = dict(tensors or {})
        meta = dict(meta or {})
        for name, t in tensors.items():
            if not isinstance(t, ndl.Tensor):
                raise TypeError(f"tensor '{name}' must be a needle Tensor, got {type(t).__name__}")
        for name, v in meta.items():
            if isinstance(v, ndl.Tensor) or not _is_plain_meta(v):
                raise TypeError(
                    f"meta '{name}' must be scalar/control data, got {type(v).__name__}; "
                    "put tensors in the tensor mapping"
                )
        overlap = set(tensors) & set(meta)
        if overlap:
            raise ValueError(f"names used as both tensor and meta: {sorted(overlap)}")
        self._tensors: Dict[str, "ndl.Tensor"] = tensors
        self._meta: Dict[str, Any] = meta

    @property
    def tensors(self) -> Mapping[str, "ndl.Tensor"]:
        return self._tensors

    @property
    def meta(self) -> Mapping[str, Any]:
        return self._meta

    def __getitem__(self, name: str) -> "ndl.Tensor":
        return self._tensors[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def names(self):
        return tuple(self._tensors)

    def get(self, name: str, default=None):
        return self._tensors.get(name, default)

    def with_tensors(self, **tensors: "ndl.Tensor") -> "TensorBundle":
        return TensorBundle({**self._tensors, **tensors}, self._meta)

    def with_meta(self, **meta: Any) -> "TensorBundle":
        return TensorBundle(self._tensors, {**self._meta, **meta})

    def select(self, names) -> "TensorBundle":
        missing = [n for n in names if n not in self._tensors]
        if missing:
            raise KeyError(f"bundle has no tensors {missing}; has {list(self._tensors)}")
        return TensorBundle({n: self._tensors[n] for n in names}, self._meta)

    def rename(self, mapping: Mapping[str, str]) -> "TensorBundle":
        return TensorBundle({mapping.get(k, k): v for k, v in self._tensors.items()}, self._meta)

    def __repr__(self) -> str:
        shapes = {k: tuple(v.shape) for k, v in self._tensors.items()}
        return f"TensorBundle(tensors={shapes}, meta={self._meta})"
