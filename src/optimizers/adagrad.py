"""adagrad.py - Adaptive gradient (AdaGrad) optimizer."""

from typing import Iterable

import numpy as np

from src.optimizers.base import Optimizer, ParamGrad


class AdaGrad(Optimizer):
    """AdaGrad: G = G + g^2, then w = w - lr * g / (sqrt(G) + eps)."""

    name = "adagrad"

    def __init__(self, params: Iterable[ParamGrad], lr: float = 0.05, eps: float = 1e-8):
        super().__init__(params, lr)
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.eps = float(eps)
        self.sum_sq = [np.zeros_like(p) for p, _ in self.params]

    def _update(self, idx: int, param: np.ndarray, grad: np.ndarray) -> None:
        G = self.sum_sq[idx]
        G += grad * grad
        param -= self.lr * grad / (np.sqrt(G) + self.eps)

    def hyperparameters(self) -> dict:
        return {"lr": self.lr, "eps": self.eps}

    def state_size(self) -> int:
        return sum(G.size for G in self.sum_sq)
