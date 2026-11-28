"""Tolerant structural comparison of model results (numbers, arrays, tensors, containers)."""
from typing import Any, Optional

import numpy as np

import needle as ndl


def _plain(x: Any) -> Any:
    if isinstance(x, ndl.Tensor):
        return x.numpy()
    return x


def difference(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-6, path: str = "result") -> Optional[str]:
    """Return ``None`` if ``a`` and ``b`` match, else a message saying where they differ."""
    a, b = _plain(a), _plain(b)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ {sorted(map(str, a))} vs {sorted(map(str, b))}"
        for k in a:
            d = difference(a[k], b[k], rtol, atol, f"{path}[{k!r}]")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = difference(x, y, rtol, atol, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)) or a is None or b is None:
        return None if a == b else f"{path}: {a!r} vs {b!r}"
    try:
        x, y = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    except (TypeError, ValueError):
        return None if a == b else f"{path}: {a!r} vs {b!r}"
    if x.shape != y.shape:
        return f"{path}: shape {x.shape} vs {y.shape}"
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return f"{path}: non-finite numeric result"
    if not np.allclose(x, y, rtol=rtol, atol=atol):
        err = np.abs(x - y)
        return f"{path}: max abs diff {np.nanmax(err):.3g} (rtol={rtol}, atol={atol})"
    return None


def digest(value: Any, decimals: int = 5) -> str:
    """Stable short fingerprint of a result, for saved benchmark records."""
    import hashlib

    def norm(v):
        v = _plain(v)
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        try:
            return np.round(np.asarray(v, dtype="float64"), decimals).tolist()
        except (TypeError, ValueError):
            return repr(v)

    return hashlib.sha1(repr(norm(value)).encode()).hexdigest()[:12]
