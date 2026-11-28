"""Group normalization and conditioning, expressed in Needle tensor operations."""
import math

from needle import init, ops
from .nn_basic import Linear, Module, Parameter


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class GroupNorm(Module):
    """Normalize each sample/group over channels and all spatial dimensions.

    Inputs have shape (N, C, ...). Variance uses the population denominator.
    Statistics are per input in both training and evaluation; no running state.
    """

    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True,
                 device=None, dtype="float32"):
        super().__init__()
        self.num_groups = _positive_int(num_groups, "num_groups")
        self.num_channels = _positive_int(num_channels, "num_channels")
        if num_channels % num_groups:
            raise ValueError("num_channels must be divisible by num_groups")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.eps = eps
        self.weight = Parameter(init.ones(num_channels, device=device, dtype=dtype)) if affine else None
        self.bias = Parameter(init.zeros(num_channels, device=device, dtype=dtype)) if affine else None

    def forward(self, x):
        if len(x.shape) < 2 or x.shape[1] != self.num_channels or any(d < 1 for d in x.shape):
            raise ValueError("GroupNorm expects nonempty (N, num_channels, ...) input")
        count = math.prod(x.shape[1:]) // self.num_groups
        # Keep channel/spatial axes separate. A single native float32 sum over
        # C/group*H*W accumulates avoidable error at 64x64; bounded per-axis
        # reductions compute the same population statistics more accurately.
        grouped = x.reshape((x.shape[0], self.num_groups, self.num_channels//self.num_groups)
                            + tuple(x.shape[2:]))
        axes = tuple(range(2, len(grouped.shape)))
        stats_shape = (x.shape[0], self.num_groups)+(1,)*len(axes)
        mean = (grouped.sum(axes=axes) / count).reshape(stats_shape)
        centered = grouped - mean.broadcast_to(grouped.shape)
        variance = (centered * centered).sum(axes=axes) / count
        inverse_std = ((variance + self.eps) ** -0.5).reshape(stats_shape)
        normalized = (centered * inverse_std.broadcast_to(grouped.shape)).reshape(x.shape)
        if self.weight is None:
            return normalized
        affine_shape = (1, self.num_channels) + (1,) * (len(x.shape) - 2)
        weight = self.weight.reshape(affine_shape).broadcast_to(x.shape)
        bias = self.bias.reshape(affine_shape).broadcast_to(x.shape)
        return normalized * weight + bias


class AdaGroupNorm(Module):
    """GroupNorm without affine, followed by per-sample (1 + scale), shift.

    Conditioning has shape (N, cond_channels). The default group count follows
    DIAMOND's groups=max(1, channels//32); callers may select another group count.
    Projection output is laid out as all scale channels, then all shift channels.
    """

    def __init__(self, num_channels, cond_channels, num_groups=None, eps=1e-5,
                 device=None, dtype="float32"):
        super().__init__()
        self.num_channels = _positive_int(num_channels, "num_channels")
        self.cond_channels = _positive_int(cond_channels, "cond_channels")
        groups = max(1, num_channels // 32) if num_groups is None else num_groups
        self.norm = GroupNorm(groups, num_channels, eps=eps, affine=False,
                              device=device, dtype=dtype)
        self.linear = Linear(cond_channels, 2 * num_channels, device=device, dtype=dtype)

    def forward(self, x, cond):
        if len(x.shape) < 2:
            raise ValueError("AdaGroupNorm expects (N, C, ...) input")
        if cond.shape != (x.shape[0], self.cond_channels):
            raise ValueError("conditioning must have shape (N, cond_channels)")
        normalized = self.norm(x)
        projected = self.linear(cond).reshape((x.shape[0], 2, self.num_channels))
        scale, shift = ops.split(projected, axis=1)
        affine_shape = (x.shape[0], self.num_channels) + (1,) * (len(x.shape) - 2)
        scale = scale.reshape(affine_shape).broadcast_to(x.shape)
        shift = shift.reshape(affine_shape).broadcast_to(x.shape)
        return normalized * (1 + scale) + shift
