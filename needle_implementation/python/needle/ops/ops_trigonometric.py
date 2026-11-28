"""Differentiable trigonometry on the selected Needle array backend."""
from ..autograd import TensorOp
from ..backend_selection import array_api


class Sin(TensorOp):
    def compute(self, a):
        return array_api.sin(a)

    def gradient(self, out_grad, node):
        return out_grad * cos(node.inputs[0])


def sin(a):
    return Sin()(a)


class Cos(TensorOp):
    def compute(self, a):
        return array_api.cos(a)

    def gradient(self, out_grad, node):
        return -out_grad * sin(node.inputs[0])


def cos(a):
    return Cos()(a)
