"""adam.py - Adam optimizer with bias correction."""

from typing import Iterable

import numpy as np

from src.optimizers.base import Optimizer, ParamGrad


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015).

    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g^2
    m_hat = m / (1 - b1^t),  v_hat = v / (1 - b2^t)   (t starts at 1)
    w = w - lr * m_hat / (sqrt(v_hat) + eps)
    """

    name = "adam"

    def __init__(
        self,
        params: Iterable[ParamGrad],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        super().__init__(params, lr)
        for label, beta in (("beta1", beta1), ("beta2", beta2)):
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"{label} must lie in [0, 1), got {beta}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = [np.zeros_like(p) for p, _ in self.params]
        self.v = [np.zeros_like(p) for p, _ in self.params]

    def step(self) -> None:
        """Increment the shared step counter once, then update every parameter."""
        self.t += 1
        super().step()

    def _update(self, idx: int, param: np.ndarray, grad: np.ndarray) -> None:
        m, v = self.m[idx], self.v[idx]
        m *= self.beta1
        m += (1.0 - self.beta1) * grad
        v *= self.beta2
        v += (1.0 - self.beta2) * grad * grad
        m_hat = m / (1.0 - self.beta1 ** self.t)
        v_hat = v / (1.0 - self.beta2 ** self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def hyperparameters(self) -> dict:
        return {"lr": self.lr, "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps}

    def state_size(self) -> int:
        return sum(m.size for m in self.m) + sum(v.size for v in self.v)
