"""Training and validation for single-label image classifiers."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


@dataclass(frozen=True)
class EpochMetrics:
    """Mean loss per sample and fraction of correctly classified images."""

    loss: float
    accuracy: float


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
) -> dict[str, list[EpochMetrics]]:
    """Train and return one metric record per epoch for each provided split.

    Use re-iterable batches such as DataLoaders. Each batch contains images
    (N, C, H, W) and integer class indices (N,). The loss function should
    return a scalar batch mean. Move the model and any loss-module buffers to
    the selected device before creating the optimizer.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")

    history: dict[str, list[EpochMetrics]] = {"train": []}
    if validation_batches is not None:
        history["validation"] = []

    for _ in range(epochs):
        history["train"].append(
            _run_epoch(model, train_batches, loss_fn, device, optimizer)
        )
        if validation_batches is not None:
            history["validation"].append(
                _run_epoch(model, validation_batches, loss_fn, device)
            )
    return history
