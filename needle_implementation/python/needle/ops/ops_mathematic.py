"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

# NOTE: we will import numpy as the array_api
# as the backend for our computations, this line will change in later homeworks

from ..backend_selection import array_api, BACKEND
from .ops_tuple import *


# --- backend helpers: ops work on NDArray (nd) and numpy.ndarray (np) ---------
def _is_np(a):
    return isinstance(a, (numpy.ndarray, numpy.generic))


def _compact(a):
    return a if _is_np(a) else a.compact()


def _permute(a, axes):
    return numpy.transpose(a, axes) if _is_np(a) else a.permute(axes)


def _empty(shape, like):
    return numpy.empty(shape, dtype=like.dtype) if _is_np(like) else array_api.empty(shape, device=like.device)


def _zeros(shape, like):
    return numpy.zeros(shape, dtype=like.dtype) if _is_np(like) else array_api.full(shape, 0.0, device=like.device)


def _flip(a, axes):
    return numpy.flip(a, axes).copy() if _is_np(a) else a.flip(axes)



class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** b if not isinstance(b, type(a)) else array_api.exp(array_api.log(a) * b)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        grad_a = out_grad * b * (a ** (b - 1))
        grad_b = out_grad * (a ** b) * log(a)
        return grad_a, grad_b
        ### END YOUR SOLUTION


def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a = node.inputs[0]
        return out_grad * self.scalar * (a ** (self.scalar - 1))
        ### END YOUR SOLUTION


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a / b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        grad_a = out_grad / b
        grad_b = -out_grad * a / (b ** 2)
        return grad_a, grad_b
        ### END YOUR SOLUTION


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a / self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad / self.scalar
        ### END YOUR SOLUTION


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        axes = list(range(len(a.shape)))
        if self.axes is None:
            axes[-1], axes[-2] = axes[-2], axes[-1]
        else:
            axes[self.axes[0]], axes[self.axes[1]] = axes[self.axes[1]], axes[self.axes[0]]
        return _permute(a, tuple(axes))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return transpose(out_grad, axes=self.axes)
        ### END YOUR SOLUTION


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.reshape(_compact(a), self.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return reshape(out_grad, node.inputs[0].shape)
        ### END YOUR SOLUTION


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return _compact(array_api.broadcast_to(a, self.shape))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a = node.inputs[0]
        # number of dimensions added by broadcasting
        ndim_added = len(self.shape) - len(a.shape)
        # leading new dims, plus dims where a had size 1
        axes = tuple(range(ndim_added))
        for i, dim in enumerate(a.shape):
            if dim == 1 and self.shape[ndim_added + i] != 1:
                axes += (ndim_added + i,)
        grad = summation(out_grad, axes=axes) if axes else out_grad
        return reshape(grad, a.shape)
        ### END YOUR SOLUTION


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        if self.axes is None:
            return a.sum(axis=None).reshape(())
        axes = (self.axes,) if isinstance(self.axes, int) else tuple(self.axes)
        axes = sorted({ax % a.ndim for ax in axes}, reverse=True)
        out = a
        for ax in axes:  # backend only reduces one axis at a time
            out = out.sum(axis=ax)
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a = node.inputs[0]
        if self.axes is None:
            return broadcast_to(reshape(out_grad, (1,) * len(a.shape)), a.shape)
        axes = (self.axes,) if isinstance(self.axes, int) else tuple(self.axes)
        shape = list(a.shape)
        for axis in axes:
            shape[axis % len(a.shape)] = 1
        return broadcast_to(reshape(out_grad, tuple(shape)), a.shape)
        ### END YOUR SOLUTION


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        if a.ndim == 2 and b.ndim == 2:
            return a @ b
        # batched matmul: broadcast batch dims, then multiply each matrix
        batch = tuple(numpy.broadcast_shapes(a.shape[:-2], b.shape[:-2]))
        a = _compact(array_api.broadcast_to(a, batch + a.shape[-2:]))
        b = _compact(array_api.broadcast_to(b, batch + b.shape[-2:]))
        m, n, p = a.shape[-2], a.shape[-1], b.shape[-1]
        nb = int(numpy.prod(batch))
        a3 = a.reshape((nb, m, n))
        b3 = b.reshape((nb, n, p))
        out = _empty((nb, m, p), a)
        for i in range(nb):
            out[i, :, :] = (_compact(a3[i, :, :]).reshape((m, n)) @ _compact(b3[i, :, :]).reshape((n, p))).reshape((1, m, p))
        return out.reshape(batch + (m, p))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        a_grad = matmul(out_grad, transpose(b))
        b_grad = matmul(transpose(a), out_grad)
        if a_grad.shape != a.shape:
            a_grad = summation(a_grad, axes=tuple(range(len(a_grad.shape) - len(a.shape))))
        if b_grad.shape != b.shape:
            b_grad = summation(b_grad, axes=tuple(range(len(b_grad.shape) - len(b.shape))))
        return a_grad, b_grad
        ### END YOUR SOLUTION


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return -a
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return -out_grad
        ### END YOUR SOLUTION


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.log(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad / node.inputs[0]
        ### END YOUR SOLUTION


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.exp(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * exp(node.inputs[0])
        ### END YOUR SOLUTION


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.maximum(a, 0)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a = node.inputs[0]
        mask = Tensor.make_const(a.realize_cached_data() > 0)
        return out_grad * mask
        ### END YOUR SOLUTION


def relu(a):
    return ReLU()(a)


class Tanh(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.tanh(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * (-(tanh(node.inputs[0]) ** 2) + 1)
        ### END YOUR SOLUTION


def tanh(a):
    return Tanh()(a)


class Stack(TensorOp):
    def __init__(self, axis: int):
        """
        Concatenates a sequence of arrays along a new dimension.
        Parameters:
        axis - dimension to concatenate along
        All arrays need to be of the same size.
        """
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        ### BEGIN YOUR SOLUTION
        n = len(args)
        shape = args[0].shape
        axis = self.axis
        new_shape = shape[:axis] + (n,) + shape[axis:]
        out = _empty(new_shape, args[0])
        idx = [slice(None)] * len(new_shape)
        for i, arr in enumerate(args):
            idx[axis] = slice(i, i + 1)
            out[tuple(idx)] = _compact(arr).reshape(shape[:axis] + (1,) + shape[axis:])
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return split(out_grad, self.axis)
        ### END YOUR SOLUTION


def stack(args, axis):
    return Stack(axis)(make_tuple(*args))


class Split(TensorTupleOp):
    def __init__(self, axis: int):
        """
        Splits a tensor along an axis into a tuple of tensors.
        (The "inverse" of Stack)
        Parameters:
        axis - dimension to split
        """
        self.axis = axis

    def compute(self, A):
        ### BEGIN YOUR SOLUTION
        axis = self.axis
        n = A.shape[axis]
        new_shape = A.shape[:axis] + A.shape[axis + 1:]
        idx = [slice(None)] * A.ndim
        outs = []
        for i in range(n):
            idx[axis] = slice(i, i + 1)
            outs.append(_compact(A[tuple(idx)]).reshape(new_shape))
        return tuple(outs)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return stack(out_grad, self.axis)
        ### END YOUR SOLUTION


def split(a, axis):
    return Split(axis)(a)


class Flip(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return _flip(a, self.axes)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return flip(out_grad, self.axes)
        ### END YOUR SOLUTION


def flip(a, axes):
    return Flip(axes)(a)


class Dilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        new_shape = list(a.shape)
        for ax in self.axes:
            if ax < a.ndim:
                new_shape[ax] *= self.dilation + 1
        out = _zeros(tuple(new_shape), a)
        idx = tuple(
            slice(None, None, self.dilation + 1) if ax in self.axes else slice(None)
            for ax in range(a.ndim)
        )
        out[idx] = a
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return undilate(out_grad, self.axes, self.dilation)
        ### END YOUR SOLUTION


def dilate(a, axes, dilation):
    return Dilate(axes, dilation)(a)


class UnDilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        idx = tuple(
            slice(None, None, self.dilation + 1) if ax in self.axes else slice(None)
            for ax in range(a.ndim)
        )
        return _compact(a[idx])
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return dilate(out_grad, self.axes, self.dilation)
        ### END YOUR SOLUTION


def undilate(a, axes, dilation):
    return UnDilate(axes, dilation)(a)


class Conv(TensorOp):
    def __init__(self, stride: Optional[int] = 1, padding: Optional[int] = 0):
        self.stride = stride
        self.padding = padding

    def compute(self, A, B):
        ### BEGIN YOUR SOLUTION
        # A: N,H,W,C_in   B: K,K,C_in,C_out  (im2col via strides)
        if _is_np(A):
            p, st = self.padding, self.stride
            A = numpy.pad(A, ((0, 0), (p, p), (p, p), (0, 0)))
            K = B.shape[0]
            win = numpy.lib.stride_tricks.sliding_window_view(A, (K, K), axis=(1, 2))[:, ::st, ::st]
            # win: N, H_out, W_out, C_in, K, K -> contract with B (K, K, C_in, C_out)
            return numpy.einsum("nhwcij,ijco->nhwo", win, B).astype(A.dtype)
        if self.padding > 0:
            A = A.pad(((0, 0), (self.padding, self.padding), (self.padding, self.padding), (0, 0)))
        N, H, W, C_in = A.shape
        K, _, _, C_out = B.shape
        Ns, Hs, Ws, Cs = A.compact().strides
        s = self.stride
        H_out = (H - K) // s + 1
        W_out = (W - K) // s + 1
        inner = K * K * C_in
        cols = A.compact().as_strided(
            (N, H_out, W_out, K, K, C_in), (Ns, Hs * s, Ws * s, Hs, Ws, Cs)
        ).compact().reshape((N * H_out * W_out, inner))
        out = cols @ B.compact().reshape((inner, C_out))
        return out.reshape((N, H_out, W_out, C_out))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        X, W = node.inputs
        K = W.shape[0]
        if self.stride > 1:
            from .ops_concat import split_sections

            out_grad = dilate(out_grad, (1, 2), self.stride - 1)
            # Dilate appends stride-1 zeros. Keep only the extent that belongs
            # to the input's padded convolution lattice; odd sizes need less
            # trailing padding than even sizes. The same crop fixes X/W grads.
            for axis in (1, 2):
                target = X.shape[axis] + 2 * self.padding - K + 1
                extra = out_grad.shape[axis] - target
                if extra > 0:
                    out_grad = split_sections(out_grad, (target, extra), axis)[0]
        # grad wrt X: full conv of out_grad with flipped, transposed kernel
        W_flip = transpose(flip(W, (0, 1)), (2, 3))
        X_grad = conv(out_grad, W_flip, padding=K - 1 - self.padding)
        # grad wrt W: treat C_in as batch
        X_t = transpose(X, (0, 3))                     # C_in,H,W,N
        g_t = transpose(transpose(out_grad, (0, 1)), (1, 2))  # H_out,W_out,N,C_out
        W_grad = conv(X_t, g_t, padding=self.padding)  # C_in,K,K,C_out
        W_grad = transpose(transpose(W_grad, (0, 1)), (1, 2))  # K,K,C_in,C_out
        return X_grad, W_grad
        ### END YOUR SOLUTION


def conv(a, b, stride=1, padding=1):
    return Conv(stride, padding)(a, b)


