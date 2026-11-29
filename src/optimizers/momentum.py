"""momentum.py - SGD with (heavy-ball) momentum."""

from typing import Iterable

import numpy as np

from src.optimizers.base import Optimizer, ParamGrad


class Momentum(Optimizer):
    """Momentum SGD: v = beta * v + g, then w = w - lr * v."""

    name = "momentum"

    def __init__(self, params: Iterable[ParamGrad], lr: float = 0.05, beta: float = 0.9):
        super().__init__(params, lr)
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must lie in [0, 1), got {beta}.")
        self.beta = float(beta)
        self.velocity = [np.zeros_like(p) for p, _ in self.params]

    def _update(self, idx: int, param: np.ndarray, grad: np.ndarray) -> None:
        v = self.velocity[idx]
        v *= self.beta
        v += grad
        param -= self.lr * v

    def hyperparameters(self) -> dict:
        return {"lr": self.lr, "beta": self.beta}

    def state_size(self) -> int:
        return sum(v.size for v in self.velocity)
