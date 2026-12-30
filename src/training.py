"""Training and validation for single-label image classifiers."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING, NotRequired, TypedDict

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


if TYPE_CHECKING:
    from .experiment import ExperimentLogger


def save_checkpoint(path: Path, state: dict) -> None:
    """Publish a complete checkpoint without truncating the previous one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class EpochMetrics:
    """Mean loss per sample and fraction of correctly classified images."""

    loss: float
    accuracy: float


class TrainingHistory(TypedDict):
    """Completed epochs, with optional rates in optimizer group order."""

    train: list[EpochMetrics]
    validation: NotRequired[list[EpochMetrics]]
    learning_rates: NotRequired[list[tuple[float, ...]]]


def build_scheduler(
    optimizer: Optimizer,
    schedule: str | None,
    *,
    epochs: int,
    plateau_patience: int = 2,
    factor: float = 0.5,
    min_lr: float = 0.0,
) -> ReduceLROnPlateau | CosineAnnealingLR | None:
    """Create a fresh scheduler for one run, or leave the rate fixed."""
    if schedule is None:
        return None
    if not isfinite(min_lr) or min_lr < 0:
        raise ValueError("min_lr must be finite and nonnegative")
    if schedule == "plateau":
        if type(plateau_patience) is not int or plateau_patience < 0:
            raise ValueError("plateau_patience must be a nonnegative integer")
        if not 0 < factor < 1:
            raise ValueError("factor must be between zero and one, exclusive")
        return ReduceLROnPlateau(
            optimizer, mode="min", patience=plateau_patience,
            factor=factor, min_lr=min_lr,
        )
    if schedule == "cosine":
        if type(epochs) is not int or epochs < 1:
            raise ValueError("cosine scheduling requires a positive epoch count")
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    raise ValueError("schedule must be None, 'plateau', or 'cosine'")


def plot_learning_rates(
    history: TrainingHistory, *, ax: Axes | None = None, label: str = "LR"
) -> Axes:
    """Plot the rate used by each optimizer group, starting at epoch one."""
    rates = history.get("learning_rates")
    if not rates:
        raise ValueError("run fit with record_lr=True to plot learning rates")
    if ax is None:
        _, ax = plt.subplots()
    for index, values in enumerate(zip(*rates), start=1):
        name = label if len(rates[0]) == 1 else f"{label} group {index}"
        ax.plot(range(1, len(values) + 1), values, marker=".", label=name)
    ax.set(xlabel="Epoch", ylabel="Learning rate")
    ax.legend()
    return ax


class BestValidationCheckpoint:
    """Save weights when validation loss improves, keeping the earliest tie.

    Create one instance per run. Omit path to keep a snapshot in memory.
    Use plain Python metadata for loading with `weights_only=True`.
    """

    def __init__(
        self,
        model: nn.Module,
        path: str | Path | None = None,
        *,
        metadata: dict | None = None,
    ) -> None:
        self.model = model
        self.path = Path(path) if path is not None else None
        self._weights = None
        self.metadata = metadata
        self.best_epoch: int | None = None
        self.best_loss = float("inf")

    def __call__(
        self, epoch: int, train: EpochMetrics, validation: EpochMetrics | None
    ) -> None:
        """Save the current model and epoch metrics after a qualifying epoch."""
        if validation is None:
            raise ValueError("checkpoint selection requires validation metrics")
        if not isfinite(validation.loss) or validation.loss >= self.best_loss:
            return

        self._save(epoch, train, validation)
        self.best_epoch = epoch
        self.best_loss = validation.loss

    def restore(self) -> None:
        """Restore parameters and buffers from this run's earliest minimum."""
        if self.best_epoch is None:
            raise RuntimeError("no finite validation loss in this run")
        weights = self._weights
        if self.path is not None:
            saved = torch.load(self.path, map_location="cpu", weights_only=True)
            weights = saved["model_state_dict"]
        self.model.load_state_dict(weights)

    def _save(self, epoch: int, train: EpochMetrics, validation: EpochMetrics) -> None:
        """Snapshot weights in memory or atomically replace a checkpoint file."""
        if self.path is None:
            self._weights = deepcopy(self.model.state_dict())
            return
        save_checkpoint(self.path, {
            "model_state_dict": self.model.state_dict(),
            "epoch": epoch,
            "train_loss": train.loss,
            "train_accuracy": train.accuracy,
            "validation_loss": validation.loss,
            "validation_accuracy": validation.accuracy,
            "metadata": self.metadata,
        })

    def snapshot(self) -> dict | None:
        """Include the selected weights in an epoch recovery point."""
        if self.best_epoch is None:
            return None
        if self.path is not None:
            return torch.load(self.path, map_location="cpu", weights_only=True)
        return {
            "epoch": self.best_epoch, "validation_loss": self.best_loss,
            "model_state_dict": self._weights,
        }

    def load_snapshot(self, saved: dict) -> None:
        """Reinstate selection without loading best weights into the live model."""
        if self.path is None:
            self._weights = saved["model_state_dict"]
        else:
            save_checkpoint(self.path, saved)
        self.best_epoch = saved["epoch"]
        self.best_loss = saved["validation_loss"]


def _run_epoch(
    model: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: str | torch.device,
    optimizer: Optimizer | None = None,
    *,
    epoch: int = 1,
) -> EpochMetrics:
    """Run an epoch with gradient updates when an optimizer is supplied."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total_samples = 0

    with torch.set_grad_enabled(training):
        for batch, (images, labels) in enumerate(batches, start=1):
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_fn(logits, labels)
            value = loss.item()
            total_loss += value * labels.numel()
            if not isfinite(value) or not isfinite(total_loss):
                phase = "training" if training else "validation"
                raise FloatingPointError(
                    f"non-finite {phase} loss (batch={value}, total={total_loss}) "
                    f"at epoch {epoch}, batch {batch}"
                )
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += labels.numel()

    if total_samples == 0:
        raise ValueError("an epoch requires at least one sample")
    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
    )


def fit(
    model: nn.Module,
    train_batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    optimizer: Optimizer,
    *,
    epochs: int = 1,
    device: str | torch.device = "cpu",
    validation_batches: Iterable[tuple[Tensor, Tensor]] | None = None,
    on_epoch_end: (
        Callable[[int, EpochMetrics, EpochMetrics | None], None] | None
    ) = None,
    patience: int | None = None,
    min_delta: float = 0.0,
    scheduler: ReduceLROnPlateau | CosineAnnealingLR | None = None,
    record_lr: bool = False,
    restore_best: bool = False,
    best_checkpoint: BestValidationCheckpoint | None = None,
    experiment: "ExperimentLogger | None" = None,
) -> TrainingHistory:
    """Train and return one metric record per epoch for each provided split.

    Use re-iterable batches such as DataLoaders. Each batch contains images
    (N, C, H, W) and integer class indices (N,). The loss function should
    return a scalar batch mean. Move the model and any loss-module buffers to
    the selected device before creating the optimizer. If supplied,
    on_epoch_end receives the one-based epoch and its metric records.
    Non-finite losses raise FloatingPointError before the affected update
    or any end-of-epoch processing.

    Set patience to stop after that many consecutive validation epochs
    without a finite loss decrease strictly greater than min_delta from
    the last significant improvement. Schedulers step after each epoch.
    record_lr logs the rates used before each epoch. restore_best restores
    model weights and buffers at the lowest finite loss, independent of
    min_delta. Pass a fresh BestValidationCheckpoint as on_epoch_end to
    persist the snapshot. Optimizer and scheduler states remain at run end.

    Pass experiment to persist CSV history after each epoch. With resumable
    logging enabled, epochs is the total budget, including restored epochs.
    Use best_checkpoint for selection alongside a custom callback.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")

    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("patience must be a positive integer or None")
    if not isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    if scheduler is not None:
        if not isinstance(scheduler, (ReduceLROnPlateau, CosineAnnealingLR)):
            raise TypeError("expected ReduceLROnPlateau or CosineAnnealingLR")
        if scheduler.optimizer is not optimizer:
            raise ValueError("scheduler must use the training optimizer")
        if isinstance(scheduler, ReduceLROnPlateau) and scheduler.mode != "min":
            raise ValueError("validation loss requires a plateau scheduler in min mode")

    if validation_batches is None and (
        patience is not None
        or isinstance(scheduler, ReduceLROnPlateau)
        or restore_best
        or best_checkpoint is not None
        or isinstance(on_epoch_end, BestValidationCheckpoint)
    ):
        raise ValueError("this configuration requires validation batches")

    checkpoint = best_checkpoint
    if isinstance(on_epoch_end, BestValidationCheckpoint):
        if checkpoint is not None:
            raise ValueError("supply only one best checkpoint")
        checkpoint = on_epoch_end
        on_epoch_end = None
    if restore_best and checkpoint is None:
        checkpoint = BestValidationCheckpoint(model)
    if checkpoint is not None and (restore_best or experiment is not None):
        if checkpoint.model is not model or checkpoint.best_epoch is not None:
            raise ValueError("use a fresh checkpoint for this model")

    history: TrainingHistory = {"train": []}
    if validation_batches is not None:
        history["validation"] = []
    if record_lr:
        history["learning_rates"] = []

    reference_loss = float("inf")
    stale_epochs = 0
    snapshot = None
    if experiment is not None:
        snapshot = experiment.begin_fit(
            model, optimizer, scheduler, checkpoint, train_batches, validation_batches,
            patience=patience, min_delta=min_delta, record_lr=record_lr,
            restore_best=restore_best, loss=type(loss_fn).__qualname__,
        )
        if experiment.resuming:
            history, reference_loss, stale_epochs, seconds = snapshot.load(epochs)
            experiment.previous_seconds = seconds
            experiment.persist_history(history)

    start = perf_counter()
    for epoch in range(len(history["train"]) + 1, epochs + 1):
        if patience is not None and stale_epochs >= patience:
            break
        if record_lr:
            rates = tuple(float(group["lr"]) for group in optimizer.param_groups)
            history["learning_rates"].append(rates)
        train_metrics = _run_epoch(
            model, train_batches, loss_fn, device, optimizer, epoch=epoch
        )
        history["train"].append(train_metrics)
        validation_metrics = None
        if validation_batches is not None:
            validation_metrics = _run_epoch(
                model, validation_batches, loss_fn, device, epoch=epoch
            )
            history["validation"].append(validation_metrics)
        if checkpoint is not None:
            checkpoint(epoch, train_metrics, validation_metrics)
        if on_epoch_end is not None:
            on_epoch_end(epoch, train_metrics, validation_metrics)
        if isinstance(scheduler, CosineAnnealingLR):
            scheduler.step()
        elif scheduler is not None and validation_metrics is not None:
            scheduler.step(validation_metrics.loss)

        if patience is not None and validation_metrics is not None:
            loss = validation_metrics.loss
            if isfinite(loss) and loss < reference_loss - min_delta:
                reference_loss = loss
                stale_epochs = 0
            else:
                stale_epochs += 1

        if snapshot is not None:
            snapshot.save(
                history, reference_loss, stale_epochs,
                experiment.previous_seconds + (perf_counter() - start),
            )
        if experiment is not None:
            experiment.persist_history(history)

    if restore_best:
        checkpoint.restore()
    return history
