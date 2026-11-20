import numpy
from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

from ..backend_selection import array_api, BACKEND 

def _norm_axes(axes, ndim):
    if axes is None:
        return tuple(range(ndim))
    if isinstance(axes, int):
        axes = (axes,)
    return tuple(sorted(a % ndim for a in axes))


def _keep_shape(shape, axes):
    return tuple(1 if i in axes else s for i, s in enumerate(shape))


class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        axis = Z.ndim - 1
        max_Z = Z.max(axis=axis, keepdims=True)
        stable_Z = Z - array_api.broadcast_to(max_Z, Z.shape)
        lse = array_api.log(array_api.exp(stable_Z).sum(axis=axis, keepdims=True)) + max_Z
        return Z - array_api.broadcast_to(lse, Z.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        summed_grad = summation(out_grad, axes=len(Z.shape) - 1)
        shape = list(summed_grad.shape) + [1]
        summed_grad = broadcast_to(reshape(summed_grad, tuple(shape)), Z.shape)
        return out_grad - exp(node) * summed_grad
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        axes = _norm_axes(self.axes, Z.ndim)
        keep = _keep_shape(Z.shape, axes)
        # max over all reduced axes (backend reduces one axis at a time)
        max_Z = Z
        for ax in axes:
            max_Z = max_Z.max(axis=ax, keepdims=True)
        exp_Z = array_api.exp(Z - array_api.broadcast_to(max_Z, Z.shape))
        sum_Z = exp_Z
        for ax in axes:
            sum_Z = sum_Z.sum(axis=ax, keepdims=True)
        out = array_api.log(sum_Z) + max_Z
        out_shape = tuple(s for i, s in enumerate(Z.shape) if i not in axes)
        out = out if isinstance(out, numpy.ndarray) else out.compact()
        return out.reshape(out_shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        keep = _keep_shape(Z.shape, _norm_axes(self.axes, len(Z.shape)))
        node_new = broadcast_to(reshape(node, keep), Z.shape)
        grad_new = broadcast_to(reshape(out_grad, keep), Z.shape)
        return grad_new * exp(Z - node_new)
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)
