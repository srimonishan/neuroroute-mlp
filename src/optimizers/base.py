"""base.py - Shared base class for the from-scratch NumPy optimizers (Member 3)."""

from typing import Iterable, List, Tuple

import numpy as np

ParamGrad = Tuple[np.ndarray, np.ndarray]


class Optimizer:
    """Base optimizer holding (param, grad) references from ``model.parameters()``.

    Subclasses implement :meth:`_update` for a single parameter. Every update
    must modify ``param`` in place (``param -= ...``) so the model's own arrays
    see the change; rebinding the name would silently break training.
    """

    name = "optimizer"

    def __init__(self, params: Iterable[ParamGrad], lr: float):
        if lr <= 0.0:
            raise ValueError(f"Learning rate must be positive, got {lr}.")
        self.params: List[ParamGrad] = list(params)
        if not self.params:
            raise ValueError("Optimizer received an empty parameter list.")
        self.lr = float(lr)

    def step(self) -> None:
        """Apply one update to every parameter using its current gradient."""
        for idx, (param, grad) in enumerate(self.params):
            self._update(idx, param, grad)

    def _update(self, idx: int, param: np.ndarray, grad: np.ndarray) -> None:
        raise NotImplementedError

    def hyperparameters(self) -> dict:
        """Return the optimizer's hyperparameters for logging in config.json."""
        return {"lr": self.lr}

    def state_size(self) -> int:
        """Number of extra floats stored as optimizer state (excluding counters)."""
        return 0
