"""Device / dtype handling and inference-mode execution on the Needle backend.

The runtime only ever runs forward passes. Tensors it creates are built with
``requires_grad=False`` so Needle's ``make_from_op`` returns detached results and
no autograd history is retained across iterations of a long-running request.
"""
import contextlib
from typing import Any, Optional, Sequence

import numpy as np

import needle as ndl

DEFAULT_DTYPE = "float32"

_inference_depth = 0


def resolve_device(device: Any = None):
    """Accepts a Needle device, ``None``/"cpu", or "cuda"."""
    if device is None or device == "cpu":
        return ndl.cpu()
    if device == "cuda":
        cuda = getattr(ndl, "cuda", None)
        if cuda is None:
            raise RuntimeError("CUDA requested but the active Needle backend has no cuda()")
        return cuda()
    return device


def resolve_dtype(dtype: Any = None) -> str:
    return str(np.dtype(dtype or DEFAULT_DTYPE))


def to_tensor(value: Any, device: Any = None, dtype: Any = None) -> "ndl.Tensor":
    """Wrap ``value`` as an inference tensor (no autograd tracking)."""
    if isinstance(value, ndl.Tensor):
        if device is None and dtype is None:
            return value
        device = value.device if device is None else device
        dtype = value.dtype if dtype is None else dtype
        value = value.numpy()
    return ndl.Tensor(
        value,
        device=resolve_device(device),
        dtype=resolve_dtype(dtype),
        requires_grad=False,
    )


@contextlib.contextmanager
def inference_mode():
    """Mark a region as inference-only (re-entrant)."""
    global _inference_depth
    _inference_depth += 1
    try:
        yield
    finally:
        _inference_depth -= 1


def is_inference() -> bool:
    return _inference_depth > 0


def freeze(module: Any) -> Any:
    """Disable gradient tracking on every parameter of a Needle ``Module``."""
    for p in module.parameters():
        p.requires_grad = False
    return module


def concat_rows(tensors: Sequence["ndl.Tensor"]) -> "ndl.Tensor":
    """Concatenate along the batch (first) axis.

    Needle has no native concat op yet, so this bridges through numpy. Stage 4
    can swap in a native op without changing callers.
    """
    if len(tensors) == 1:
        return tensors[0]
    first = tensors[0]
    return to_tensor(
        np.concatenate([t.numpy() for t in tensors], axis=0),
        device=first.device,
        dtype=first.dtype,
    )


def split_rows(tensor: "ndl.Tensor", sizes: Sequence[int]) -> list:
    """Inverse of :func:`concat_rows`: split along the first axis by ``sizes``."""
    if len(sizes) == 1:
        return [tensor]
    if sum(sizes) != tensor.shape[0]:
        raise ValueError(f"row sizes {list(sizes)} do not sum to batch {tensor.shape[0]}")
    arr = tensor.numpy()
    out, start = [], 0
    for n in sizes:
        out.append(to_tensor(arr[start : start + n].copy(), tensor.device, tensor.dtype))
        start += n
    return out
