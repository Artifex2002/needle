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
            # u_{t+1} = beta*u_t + (1-beta)*grad   (u_0 = 0)
            u = self.u.get(id(p))
            u = (1 - self.momentum) * grad if u is None else self.momentum * u + (1 - self.momentum) * grad
            self.u[id(p)] = u.data
            # theta_{t+1} = theta_t - lr*u_{t+1}
            p.data = ndl.Tensor(p.data - self.lr * u, dtype=p.dtype, requires_grad=False)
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
            grad = p.grad.data
            # Weight decay
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.data
            m = self.m.get(id(p))
            v = self.v.get(id(p))
            # First and second moments (initialised at zero)
            m = (1 - self.beta1) * grad if m is None else self.beta1 * m + (1 - self.beta1) * grad
            v = (1 - self.beta2) * grad ** 2 if v is None else self.beta2 * v + (1 - self.beta2) * grad ** 2
            self.m[id(p)] = m.data
            self.v[id(p)] = v.data
            # Bias correction
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            # Adam update
            p.data = ndl.Tensor(p.data - self.lr * m_hat / (v_hat ** 0.5 + self.eps), dtype=p.dtype, requires_grad=False)
        ### END YOUR SOLUTION
