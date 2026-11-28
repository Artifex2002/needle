"""Image primitives built on Needle: integer nearest upsampling and quantization."""
import math
from numbers import Real

from ..autograd import Tensor, TensorOp
from ..backend_selection import array_api


def _scale_pair(scale_factor):
    if isinstance(scale_factor, int) and not isinstance(scale_factor, bool):
        scale_factor = (scale_factor, scale_factor)
    if (not isinstance(scale_factor, (tuple, list)) or len(scale_factor) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in scale_factor)):
        raise ValueError("scale_factor must be a positive integer or pair of positive integers")
    return tuple(scale_factor)


def upsample_nearest2d(a, scale_factor=2):
    """Repeat NCHW pixels by integer (height, width) scales, with summed gradients.

    Reshape/broadcast/reshape gives exact replication and routes backward through
    Needle's own broadcast reductions. It performs no host reads or indexing.
    """
    sh, sw = _scale_pair(scale_factor)
    if len(a.shape) != 4 or any(d < 1 for d in a.shape):
        raise ValueError("upsample_nearest2d expects nonempty NCHW input")
    n, c, h, w = a.shape
    expanded = a.reshape((n, c, h, 1, w, 1))
    return expanded.broadcast_to((n, c, h, sh, w, sw)).reshape((n, c, h * sh, w * sw))


class Clamp(TensorOp):
    def __init__(self, min_value, max_value):
        self.min_value, self.max_value = min_value, max_value

    def compute(self, a):
        # min(x, upper) = -max(-x, -upper), using existing backend primitives.
        return -array_api.maximum(-array_api.maximum(a, self.min_value), -self.max_value)

    def gradient(self, out_grad, node):
        data = node.inputs[0].realize_cached_data()
        mask = (data >= self.min_value) * (data <= self.max_value)
        return out_grad * Tensor.make_const(mask)


def clamp(a, min_value, max_value):
    """Clamp between scalar bounds; endpoint gradients use inclusive bounds."""
    if (any(isinstance(v, bool) or not isinstance(v, Real) or math.isnan(v)
            for v in (min_value, max_value)) or min_value > max_value):
        raise ValueError("clamp needs ordered real scalar bounds without NaNs")
    return Clamp(min_value, max_value)(a)


class Floor(TensorOp):
    def compute(self, a):
        return array_api.floor(a)

    def gradient(self, out_grad, node):
        return out_grad * 0


def floor(a):
    """Elementwise floor with zero derivative, including at integer inputs."""
    return Floor()(a)


def quantize_uint8(a):
    """DIAMOND's [-1,1] -> uint8 grid -> [-1,1] round trip, returned as floats.

    Codes are held exactly as floats on Needle's floating-point backend. Clamp
    makes them nonnegative, so floor implements the reference uint8 truncation
    without integer storage or a host conversion. Like the reference inference
    wrapper, this operation detaches and does not use a straight-through gradient.
    """
    if str(a.dtype) != "float32":
        raise ValueError("quantize_uint8 expects float32 normalized images")
    clipped = clamp(a.detach(), -1, 1)
    codes = floor(((clipped + 1) / 2) * 255)
    return ((codes / 255) * 2 - 1).detach()
