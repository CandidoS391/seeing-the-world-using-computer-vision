"""Multiclass metrics for single-label classification."""

from collections.abc import Iterable, Sequence

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import Tensor, nn


def classification_metrics(
    targets: Sequence[int],
    predictions: Sequence[int],
    *,
    labels: Sequence[int] | None = None,
) -> dict:
    """Report accuracy, macro precision/recall/F1 and a confusion matrix.

    The matrix uses true-label rows and predicted-label columns. Supply labels
    to fix the axis order and include missing classes, which receive zero for
    undefined scores. Otherwise use the sorted union of observed classes.
    """
    if len(targets) == 0 or len(targets) != len(predictions):
        raise ValueError("targets and predictions need equal nonzero lengths")
    observed = set(targets) | set(predictions)
    class_labels = sorted(observed) if labels is None else list(labels)
    if len(set(class_labels)) != len(class_labels) or not observed.issubset(
        class_labels
    ):
        raise ValueError("labels must be unique and cover all observed classes")

    precision, recall, f1, _ = precision_recall_fscore_support(
        targets,
        predictions,
        labels=class_labels,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "labels": class_labels,
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=class_labels
        ),
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    device: str | torch.device = "cpu",
    labels: Sequence[int] | None = None,
) -> dict:
    """Evaluate a classifier already on device and restore its prior mode.

    Batches contain images (N, C, H, W) and integer class indices (N,).
    The model must return logits (N, num_classes).
    """
    targets, predictions = [], []
    was_training = model.training
    model.eval()
    try:
        for images, batch_labels in batches:
            logits = model(images.to(device))
            targets.extend(batch_labels.tolist())
            predictions.extend(logits.argmax(dim=1).tolist())
    finally:
        model.train(was_training)

    return classification_metrics(targets, predictions, labels=labels)
