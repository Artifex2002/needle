from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api


class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        axis = Z.ndim - 1

        max_Z = array_api.max(Z, axis=axis, keepdims=True)
        stable_Z = Z - max_Z

        log_sum_exp = array_api.log(
            array_api.sum(
                array_api.exp(stable_Z),
                axis=axis,
                keepdims=True
            )
        ) + max_Z

        return Z - log_sum_exp
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]

        summed_grad = summation(out_grad, axes=len(Z.shape) - 1)

        shape = list(summed_grad.shape)
        shape.append(1)

        summed_grad = reshape(summed_grad, tuple(shape))
        summed_grad = broadcast_to(summed_grad, Z.shape)

        return out_grad - exp(node) * summed_grad
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        max_Z = array_api.max(
            Z,
            axis=self.axes,
            keepdims=True
        )

        exp_Z = array_api.exp(Z - max_Z)

        return (
            array_api.log(
                array_api.sum(
                    exp_Z,
                    axis=self.axes
                )
            )
            + array_api.max(
                Z,
                axis=self.axes,
                keepdims=False
            )
        )
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]

        if self.axes:
            shape = [1] * len(Z.shape)
            j = 0

            for i in range(len(shape)):
                if i not in self.axes:
                    shape[i] = node.shape[j]
                    j += 1

            node_new = reshape(node, tuple(shape))
            grad_new = reshape(out_grad, tuple(shape))
        else:
            node_new = node
            grad_new = out_grad

        return grad_new * exp(Z - node_new)
        ### END YOUR SOLUTION



def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)