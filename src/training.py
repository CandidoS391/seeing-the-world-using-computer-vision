"""Training and validation for single-label image classifiers."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


@dataclass(frozen=True)
class EpochMetrics:
    """Mean loss per sample and fraction of correctly classified images."""

    loss: float
    accuracy: float


class BestValidationCheckpoint:
    """Save weights when validation loss improves, keeping the earliest tie.

    Create one instance per run. Optional metadata should use plain Python
    values so the checkpoint can be loaded with `weights_only=True`.
    """

    def __init__(
        self, model: nn.Module, path: str | Path, *, metadata: dict | None = None
    ) -> None:
        self.model = model
        self.path = Path(path)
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

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "epoch": epoch,
                    "train_loss": train.loss,
                    "train_accuracy": train.accuracy,
                    "validation_loss": validation.loss,
                    "validation_accuracy": validation.accuracy,
                    "metadata": self.metadata,
                },
                temporary_path,
            )
            temporary_path.replace(self.path)
        finally:
            temporary_path.unlink(missing_ok=True)
        self.best_epoch = epoch
        self.best_loss = validation.loss


def _run_epoch(
    model: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: str | torch.device,
    optimizer: Optimizer | None = None,
) -> EpochMetrics:
    """Run an epoch with gradient updates when an optimizer is supplied."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total_samples = 0

    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.numel()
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
) -> dict[str, list[EpochMetrics]]:
    """Train and return one metric record per epoch for each provided split.

    Use re-iterable batches such as DataLoaders. Each batch contains images
    (N, C, H, W) and integer class indices (N,). The loss function should
    return a scalar batch mean. Move the model and any loss-module buffers to
    the selected device before creating the optimizer. If supplied,
    on_epoch_end receives the one-based epoch and its metric records.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")

    history: dict[str, list[EpochMetrics]] = {"train": []}
    if validation_batches is not None:
        history["validation"] = []

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, train_batches, loss_fn, device, optimizer)
        history["train"].append(train_metrics)
        validation_metrics = None
        if validation_batches is not None:
            validation_metrics = _run_epoch(model, validation_batches, loss_fn, device)
            history["validation"].append(validation_metrics)
        if on_epoch_end is not None:
            on_epoch_end(epoch, train_metrics, validation_metrics)
    return history
