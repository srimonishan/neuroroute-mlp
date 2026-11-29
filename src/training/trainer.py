"""trainer.py - Controlled mini-batch training loop (Member 3).

Rules enforced here:

* Batch order: a fresh ``np.random.default_rng(seed)`` is created inside
  :func:`train`, so every optimizer trained with the same seed sees exactly the
  same mini-batches in the same order. The generator is used for nothing else.
* Timing: ``epoch_time_s`` measures only the training loop of an epoch
  (shuffle + forward + loss + backward + optimizer step) with
  ``time.perf_counter``. Validation runs after the timer stops.
* Checkpoint: the weights from the epoch with the best validation accuracy are
  kept (earliest epoch wins ties) and restored into the model at the end.
* Test data is never passed to :func:`train`; it is evaluated once, by the
  caller, on the restored best checkpoint.
"""

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.models import MLP, SoftmaxCrossEntropyLoss, classification_accuracy
from src.optimizers import Optimizer


@dataclass
class EpochRecord:
    """Metrics recorded at the end of one epoch (one row of metrics.csv)."""

    epoch: int
    train_loss: float
    val_loss: float
    val_acc: float
    epoch_time_s: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    """Full training history plus the selected best-validation checkpoint."""

    history: List[EpochRecord]
    best_epoch: int
    best_val_acc: float
    best_weights: Dict[str, np.ndarray] = field(repr=False)


def iterate_minibatches(
    num_samples: int, batch_size: int, rng: np.random.Generator
) -> List[np.ndarray]:
    """Shuffle sample indices and split them into consecutive mini-batches.

    The final batch may be smaller than ``batch_size``; no samples are dropped.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    order = rng.permutation(num_samples)
    return [order[i:i + batch_size] for i in range(0, num_samples, batch_size)]


def evaluate(model: MLP, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Return (mean cross-entropy loss, top-1 accuracy) on a full dataset split.

    Uses its own loss object so it never overwrites the training loss cache.
    """
    was_training = model.training
    model.eval()
    try:
        logits = model.forward(X)
        loss = SoftmaxCrossEntropyLoss().forward(logits, y)
        acc = classification_accuracy(logits, y)
    finally:
        if was_training:
            model.train()
    return loss, acc


def train(
    model: MLP,
    optimizer: Optimizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
    on_epoch_end: Optional[Callable[[EpochRecord], None]] = None,
) -> TrainResult:
    """Train ``model`` with ``optimizer`` and keep the best-validation-accuracy weights.

    ``optimizer`` must have been built from ``model.parameters()`` and should be
    freshly created for each run so it starts with clean state.
    """
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Feature and label arrays must have matching lengths.")

    rng = np.random.default_rng(seed)
    history: List[EpochRecord] = []
    best_epoch, best_val_acc = 0, -1.0
    best_weights = model.get_weights()

    model.train()
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        batch_losses = []
        for batch_idx in iterate_minibatches(len(X_train), batch_size, rng):
            model.zero_grad()
            logits = model.forward(X_train[batch_idx])
            batch_losses.append(model.compute_loss(logits, y_train[batch_idx]))
            model.backward()
            optimizer.step()
        epoch_time = time.perf_counter() - start

        val_loss, val_acc = evaluate(model, X_val, y_val)
        record = EpochRecord(
            epoch=epoch,
            train_loss=float(np.mean(batch_losses)),
            val_loss=val_loss,
            val_acc=val_acc,
            epoch_time_s=epoch_time,
        )
        history.append(record)

        if val_acc > best_val_acc:  # strict: earliest epoch wins ties
            best_epoch, best_val_acc = epoch, val_acc
            best_weights = model.get_weights()

        if on_epoch_end is not None:
            on_epoch_end(record)

    model.set_weights(best_weights)
    return TrainResult(
        history=history,
        best_epoch=best_epoch,
        best_val_acc=best_val_acc,
        best_weights=best_weights,
    )
