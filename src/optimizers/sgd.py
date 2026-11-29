"""sgd.py - Plain stochastic gradient descent."""

import numpy as np

from src.optimizers.base import Optimizer


class SGD(Optimizer):
    """Vanilla SGD: w = w - lr * g. No state."""

    name = "sgd"

    def _update(self, idx: int, param: np.ndarray, grad: np.ndarray) -> None:
        param -= self.lr * grad
