"""Optimization module"""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        ### BEGIN YOUR SOLUTION
        for p in self.params:
          if p.grad is None:
              continue

          grad = p.grad.data

          # Weight decay
          if self.weight_decay != 0:
              grad = grad + self.weight_decay * p.data

          # Initialize momentum buffer to zero
          if id(p) not in self.u:
              self.u[id(p)] = np.zeros_like(p.data)

          # u_{t+1} = beta*u_t + (1-beta)*grad
          self.u[id(p)] = (
              self.momentum * self.u[id(p)]
              + (1 - self.momentum) * grad
          )

          # theta_{t+1} = theta_t - lr*u_{t+1}
          p.data = p.data - self.lr * self.u[id(p)]
        ### END YOUR SOLUTION

    def clip_grad_norm(self, max_norm=0.25):
        """
        Clips gradient norm of parameters.
        Note: This does not need to be implemented for HW2 and can be skipped.
        """
        ### BEGIN YOUR SOLUTION
        grads = [p.grad for p in self.params if p.grad is not None]
        if not grads:
            return
        total_norm = np.sqrt(sum(float((g.numpy() ** 2).sum()) for g in grads))
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for p in self.params:
                if p.grad is not None:
                    p.grad = p.grad.data * clip_coef
        ### END YOUR SOLUTION


class Adam(Optimizer):
    def __init__(
        self,
        params,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}
        self.v = {}

    def step(self):
        ### BEGIN YOUR SOLUTION
        self.t += 1

        for p in self.params:
            if p.grad is None:
                continue

            # Directly access the underlying NumPy arrays.
            # Avoid p.data / Tensor operations because they create Tensors.
            grad = p.grad.cached_data
            data = p.cached_data

            # Weight decay
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * data

            # Initialize moment estimates
            if id(p) not in self.m:
                self.m[id(p)] = np.zeros_like(grad)
                self.v[id(p)] = np.zeros_like(grad)

            # First moment
            self.m[id(p)] = (
                self.beta1 * self.m[id(p)]
                + (1 - self.beta1) * grad
            )

            # Second moment
            self.v[id(p)] = (
                self.beta2 * self.v[id(p)]
                + (1 - self.beta2) * (grad ** 2)
            )

            # Bias correction
            m_hat = self.m[id(p)] / (1 - self.beta1 ** self.t)
            v_hat = self.v[id(p)] / (1 - self.beta2 ** self.t)

            # Adam update
            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            # Update raw parameter data directly.
            p.cached_data = data - update
        ### END YOUR SOLUTION
