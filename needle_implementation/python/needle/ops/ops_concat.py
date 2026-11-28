"""Device-native concatenation with differentiable, size-preserving splits."""
from ..autograd import Tensor, TensorOp, TensorTupleOp
from .ops_mathematic import _compact, _empty, _is_np


def _axis(axis, rank):
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an integer")
    if not rank or not -rank <= axis < rank:
        raise ValueError("axis is outside the tensor rank")
    return axis % rank


class Concatenate(TensorOp):
    def __init__(self, axis):
        self.axis = axis

    def compute(self, *arrays):
        first = arrays[0]
        shape = list(first.shape)
        shape[self.axis] = 0
        for array in arrays:
            if (len(array.shape) != len(first.shape)
                    or any(d < 1 for d in array.shape)
                    or any(a != b for i, (a, b) in enumerate(zip(first.shape, array.shape))
                           if i != self.axis)):
                raise ValueError("concat needs nonempty shapes equal outside its axis")
            if array.dtype != first.dtype:
                raise ValueError("concat inputs must have the same dtype")
            if not _is_np(array) and array.device != first.device:
                raise ValueError("concat inputs must be on the same device")
            shape[self.axis] += array.shape[self.axis]
        result = _empty(tuple(shape), first)
        start = 0
        for array in arrays:
            end = start + array.shape[self.axis]
            index = [slice(None)] * len(shape)
            index[self.axis] = slice(start, end)
            result[tuple(index)] = array
            start = end
        return result

    def gradient(self, out_grad, node):
        sizes = tuple(t.shape[self.axis] for t in node.inputs)
        return tuple(split_sections(out_grad, sizes, self.axis))


def concatenate(tensors, axis=0):
    """Join nonempty tensors along an existing axis, retaining each input's grad.

    Negative axes are accepted. Scalar and zero-length inputs are unsupported,
    consistent with the NDArray backend's nonempty slicing contract.
    """
    tensors = tuple(tensors)
    if not tensors:
        raise ValueError("concatenate requires at least one tensor")
    if any(not isinstance(t, Tensor) for t in tensors):
        raise TypeError("concatenate inputs must be Needle tensors")
    axis = _axis(axis, len(tensors[0].shape))
    return Concatenate(axis)(*tensors)


class SplitSections(TensorTupleOp):
    def __init__(self, sizes, axis):
        self.sizes, self.axis = sizes, axis

    def compute(self, a):
        outputs, start = [], 0
        for size in self.sizes:
            index = [slice(None)] * len(a.shape)
            index[self.axis] = slice(start, start + size)
            part = a[tuple(index)]
            outputs.append(part.copy() if _is_np(part) else _compact(part))
            start += size
        return tuple(outputs)

    def gradient(self, out_grad, node):
        return concatenate(tuple(out_grad), self.axis)


def split_sections(a, sizes, axis=0):
    """Split without removing dimensions; inverse of concatenate, including grad."""
    sizes = tuple(sizes)
    axis = _axis(axis, len(a.shape))
    if (not sizes or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in sizes)
            or sum(sizes) != a.shape[axis]):
        raise ValueError("positive section sizes must sum to the split-axis length")
    return SplitSections(sizes, axis)(a)
