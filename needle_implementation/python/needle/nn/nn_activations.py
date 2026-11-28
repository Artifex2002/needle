"""Activations built from Needle operations, including stable SiLU."""
from needle import ops
from .nn_basic import Module


class SiLU(Module):
    """x * sigmoid(x), with nonpositive exponential arguments to avoid overflow."""

    def forward(self, x):
        numerator = ops.exp(-ops.relu(-x))
        denominator = numerator + ops.exp(-ops.relu(x))
        return x * (numerator / denominator)
