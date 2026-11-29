"""rmsprop.py - RMSprop optimizer."""

from typing import Iterable

import numpy as np

from src.optimizers.base import Optimizer, ParamGrad


class RMSprop(Optimizer):
    """RMSprop: s = rho * s + (1 - rho) * g^2, then w = w - lr * g / (sqrt(s) + eps)."""

    name = "rmsprop"

    def __init__(
        self,
        params: Iterable[ParamGrad],
        lr: float = 0.001,
        rho: float = 0.9,
        eps: float = 1e-8,
    ):
        super().__init__(params, lr)
        if not 0.0 <= rho < 1.0:
            raise ValueError(f"rho must lie in [0, 1), got {rho}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.rho = float(rho)
        self.eps = float(eps)
        self.mean_sq = [np.zeros_like(p) for p, _ in self.params]

    def _update(self, idx: int, param: np.ndarray, grad: np.ndarray) -> None:
        s = self.mean_sq[idx]
        s *= self.rho
        s += (1.0 - self.rho) * grad * grad
        param -= self.lr * grad / (np.sqrt(s) + self.eps)

    def hyperparameters(self) -> dict:
        return {"lr": self.lr, "rho": self.rho, "eps": self.eps}

    def state_size(self) -> int:
        return sum(s.size for s in self.mean_sq)
