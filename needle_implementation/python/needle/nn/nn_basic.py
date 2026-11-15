"""The module.
"""
from typing import Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np



class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""
    pass


def _unpack_params(value: object) -> list[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> list["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    def __init__(self) -> None:
        self.training = True

    def parameters(self) -> list[Tensor]:
        """Return the list of parameters in the module."""
        return _unpack_params(self.__dict__)

    def _children(self) -> list["Module"]:
        return _child_modules(self.__dict__)

    def eval(self) -> None:
        self.training = False
        for m in self._children():
            m.training = False

    def train(self) -> None:
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.kaiming_uniform(
          in_features,
          out_features,
          device = device,
          dtype = dtype,
        ))
        if bias :
          self.bias = Parameter(
            init.kaiming_uniform(
            out_features,
            1,
            device = device,
            dtype = dtype,

          ).reshape(out_features,))
        else:
          self.bias = None


        ### END YOUR SOLUTION

    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        out = X @ self.weight
        if self.bias is not None:
            out = out + self.bias.broadcast_to(
                X.shape[:-1] + (self.out_features,)
            )
        return out
        ### END YOUR SOLUTION


class Flatten(Module):
    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        batch_size = X.shape[0]

        flattened_dim = 1
        for dim in X.shape[1:]:
            flattened_dim *= dim

        return ops.reshape(X, (batch_size, flattened_dim))
        ### END YOUR SOLUTION


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return ops.relu(x)
        ### END YOUR SOLUTION

class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        for module in self.modules:
            x = module(x)
        return x
        ### END YOUR SOLUTION


class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        # logsumexp over the class dimension
        log_sum_exp = ops.logsumexp(logits, axes=(1,))

        # Convert class labels to one-hot vectors
        y_one_hot = init.one_hot(
            logits.shape[1],
            y,
            device=logits.device,
            dtype=logits.dtype,
        )

        # Select the logit corresponding to the true class
        correct_class_logits = ops.summation(logits * y_one_hot, axes=1)

        # Average loss over the batch
        loss = ops.summation(log_sum_exp - correct_class_logits) / logits.shape[0]

        return loss
        ### END YOUR SOLUTION


class BatchNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(
            init.ones(dim, device=device, dtype=dtype)
        )
        self.bias = Parameter(
            init.zeros(dim, device=device, dtype=dtype)
        )
        self.running_mean = init.zeros(
            dim, device=device, dtype=dtype
        )
        self.running_var = init.ones(
            dim, device=device, dtype=dtype
        )


        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        # Mean across batch dimension: (N, dim) -> (dim,)
      if self.training:
        # Batch mean
        mean = ops.summation(x, axes=0) / x.shape[0]
        mean = ops.reshape(mean, (1, self.dim))

        # Center input
        x_centered = x - mean

        # Batch variance
        var = ops.summation(
            x_centered * x_centered,
            axes=0
        ) / x.shape[0]
        var = ops.reshape(var, (1, self.dim))

        # Update running statistics
        self.running_mean = (
            (1 - self.momentum) * self.running_mean
            + self.momentum * ops.reshape(mean, (self.dim,))
        )

        self.running_var = (
            (1 - self.momentum) * self.running_var
            + self.momentum * ops.reshape(var, (self.dim,))
        )

      else:
          # Use running statistics during evaluation
          mean = ops.reshape(self.running_mean, (1, self.dim))
          var = ops.reshape(self.running_var, (1, self.dim))

          x_centered = x - mean

      # Normalize
      x_norm = x_centered / ((var + self.eps) ** 0.5)

      # Affine transformation
      weight = ops.reshape(self.weight, (1, self.dim))
      bias = ops.reshape(self.bias, (1, self.dim))

      return x_norm * weight + bias
        ### END YOUR SOLUTION



class LayerNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        # Normalize each sample across its features
        mean = ops.summation(x, axes=1) / x.shape[1]
        mean = ops.reshape(mean, (x.shape[0], 1))

        x_centered = x - mean

        var = ops.summation(x_centered * x_centered, axes=1) / x.shape[1]
        var = ops.reshape(var, (x.shape[0], 1))

        x_norm = x_centered / ((var + self.eps) ** 0.5)

        # Learnable scale and shift
        weight = ops.reshape(self.weight, (1, self.dim))
        bias = ops.reshape(self.bias, (1, self.dim))

        return x_norm * weight + bias
        ### END YOUR SOLUTION


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        if not self.training:
            return x

        mask = init.randb(
            *x.shape,
            p=1 - self.p,
            device=x.device,
            dtype=x.dtype,
        )

        return x * mask / (1 - self.p)
        ### END YOUR SOLUTION


class Residual(Module):
    def __init__(self, fn: Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return self.fn(x) + x
        ### END YOUR SOLUTION
