"""NeuroRoute from-scratch optimizers package (Member 3)."""

from typing import Iterable

from src.optimizers.adagrad import AdaGrad
from src.optimizers.adam import Adam
from src.optimizers.base import Optimizer, ParamGrad
from src.optimizers.momentum import Momentum
from src.optimizers.rmsprop import RMSprop
from src.optimizers.sgd import SGD

OPTIMIZERS = {
    "sgd": SGD,
    "momentum": Momentum,
    "adagrad": AdaGrad,
    "rmsprop": RMSprop,
    "adam": Adam,
}


def get_optimizer(name: str, params: Iterable[ParamGrad], lr: float) -> Optimizer:
    """Create a fresh optimizer (clean state) by name with default extra hyperparameters."""
    key = name.strip().lower()
    if key not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{name}'. Choose from: {', '.join(OPTIMIZERS)}")
    return OPTIMIZERS[key](params, lr=lr)


__all__ = [
    "AdaGrad",
    "Adam",
    "Momentum",
    "OPTIMIZERS",
    "Optimizer",
    "RMSprop",
    "SGD",
    "get_optimizer",
]
