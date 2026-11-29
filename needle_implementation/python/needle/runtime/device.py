"""Device / dtype handling and inference-mode execution on the Needle backend.

The runtime only ever runs forward passes. Tensors it creates are built with
``requires_grad=False`` so Needle's ``make_from_op`` returns detached results and
no autograd history is retained across iterations of a long-running request.
"""
import contextlib
from typing import Any, Sequence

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
            return value.detach()
        device = value.device if device is None else device
        dtype = value.dtype if dtype is None else dtype
        if value.device == resolve_device(device) and str(value.dtype) == resolve_dtype(dtype):
            return value.detach()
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


def _const(data) -> "ndl.Tensor":
    """Wrap backend data as a detached inference tensor without copying."""
    return ndl.Tensor.make_const(data)


def copy_tensor(value):
    """An independent inference snapshot on the same device, without host I/O."""
    data = value.realize_cached_data()
    if isinstance(data, np.ndarray):
        return _const(data.copy())
    out = data.device.empty(data.shape)
    out[tuple(slice(None) for _ in data.shape)] = data
    return _const(out)


def _full_index(ndim: int, axis: int, sl: slice):
    idx = [slice(None)] * ndim
    idx[axis] = sl
    return tuple(idx)


def concat_rows(tensors: Sequence["ndl.Tensor"], axis: int = 0) -> "ndl.Tensor":
    """Concatenate along ``axis`` (default: the batch axis) on the tensors' device.

    On the NDArray backend this allocates the output on the device and copies
    each input into its slice, so batched forwards never round-trip through
    host NumPy. On the NumPy backend it is ``np.concatenate``.
    """
    if len(tensors) == 1:
        return tensors[0]
    first = tensors[0]
    data = [t.realize_cached_data() for t in tensors]
    if isinstance(data[0], np.ndarray):
        return _const(np.concatenate(data, axis=axis))
    rest = tuple(first.shape[:axis]) + tuple(first.shape[axis + 1:])
    for t in tensors[1:]:
        if tuple(t.shape[:axis]) + tuple(t.shape[axis + 1:]) != rest:
            raise ValueError(f"cannot concat shapes {[tuple(t.shape) for t in tensors]} on axis {axis}")
    total = sum(t.shape[axis] for t in tensors)
    shape = list(first.shape)
    shape[axis] = total
    out = data[0].device.empty(tuple(shape))
    start = 0
    for d in data:
        n = d.shape[axis]
        out[_full_index(len(shape), axis, slice(start, start + n))] = d
        start += n
    return _const(out)


def split_rows(tensor: "ndl.Tensor", sizes: Sequence[int], axis: int = 0) -> list:
    """Inverse of :func:`concat_rows`: split along ``axis`` by ``sizes``, on device."""
    if len(sizes) == 1:
        return [tensor]
    if sum(sizes) != tensor.shape[axis]:
        raise ValueError(f"row sizes {list(sizes)} do not sum to batch {tensor.shape[axis]}")
    data = tensor.realize_cached_data()
    out, start = [], 0
    for n in sizes:
        part = data[_full_index(len(tensor.shape), axis, slice(start, start + n))]
        out.append(_const(part.copy() if isinstance(part, np.ndarray) else part.compact()))
        start += n
    return out


def pad_rows(tensors: Sequence["ndl.Tensor"], axis: int = 1, value: float = 0.0):
    """Pad each tensor along ``axis`` to the longest one, then concat rows.

    Returns ``(batch, mask, lengths)`` where ``mask`` has shape
    ``(total_rows, max_len)`` with 1 for real positions and 0 for padding.
    """
    lengths = [int(t.shape[axis]) for t in tensors]
    max_len = max(lengths)
    padded, masks = [], []
    for t, n in zip(tensors, lengths):
        rows = int(t.shape[0])
        data = t.realize_cached_data()
        mask = np.zeros((rows, max_len), dtype="float32")
        mask[:, :n] = 1.0
        masks.append(mask)
        if n == max_len:
            padded.append(t)
            continue
        shape = list(t.shape)
        shape[axis] = max_len
        if isinstance(data, np.ndarray):
            buf = np.full(shape, value, dtype=data.dtype)
        else:
            buf = data.device.full(tuple(shape), value)
        buf[_full_index(len(shape), axis, slice(0, n))] = data
        padded.append(_const(buf))
    mask = to_tensor(np.concatenate(masks, axis=0), tensors[0].device, tensors[0].dtype)
    return concat_rows(padded), mask, lengths


def unpad(tensor: "ndl.Tensor", length: int, axis: int = 1) -> "ndl.Tensor":
    """Trim ``tensor`` back to ``length`` along ``axis`` (inverse of pad_rows)."""
    if tensor.shape[axis] == length:
        return tensor
    data = tensor.realize_cached_data()
    part = data[_full_index(len(tensor.shape), axis, slice(0, length))]
    return _const(part.copy() if isinstance(part, np.ndarray) else part.compact())
