"""Multiclass metrics for single-label classification."""

from collections.abc import Iterable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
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
    """Report overall and per-class accuracy, macro and per-class scores.

    Class accuracy is the fraction correct among true examples of that
    class, equal to recall for single-label classification.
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

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=class_labels,
        average=None,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": {
            label: {
                "support": int(support[i]),
                "accuracy": float(recall[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(class_labels)
        },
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
    collect_errors: bool = False,
) -> dict:
    """Evaluate a classifier already on device and restore its prior mode.

    Batches contain images (N, C, H, W) and integer class indices (N,).
    The model must return logits (N, num_classes). With collect_errors=True,
    retain the first misclassified image per true class on CPU as a mapping
    from true label to (image, predicted label).
    """
    targets, predictions = [], []
    errors = {}
    was_training = model.training
    model.eval()
    try:
        for images, batch_labels in batches:
            logits = model(images.to(device))
            actual = batch_labels.tolist()
            predicted = logits.argmax(dim=1).tolist()
            targets.extend(actual)
            predictions.extend(predicted)
            if collect_errors:
                for i, (target, guess) in enumerate(zip(actual, predicted)):
                    if target != guess and target not in errors:
                        errors[target] = (images[i].to("cpu", copy=True), guess)
    finally:
        model.train(was_training)

    result = classification_metrics(targets, predictions, labels=labels)
    if collect_errors:
        result["misclassified"] = errors
    return result


def count_trainable_parameters(model: nn.Module) -> int:
    """Count scalar elements in parameters that require gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _display_names(result: dict, class_names: Sequence[str] | None) -> dict:
    """Match names to the label order used for the confusion matrix."""
    labels = result["labels"]
    if class_names is None:
        return {label: str(label) for label in labels}
    if len(class_names) != len(labels):
        raise ValueError("provide one class name per label in report order")
    return dict(zip(labels, class_names))


def plot_confusion_matrix(
    result: dict, *, class_names: Sequence[str] | None = None
) -> Figure:
    """Plot counts with true rows and predicted columns in report label order."""
    names = _display_names(result, class_names)
    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    display = ConfusionMatrixDisplay(
        result["confusion_matrix"], display_labels=list(names.values())
    )
    display.plot(ax=axis, cmap="Blues", values_format="d", xticks_rotation=45)
    return figure


def plot_misclassified_images(
    result: dict,
    *,
    class_names: Sequence[str] | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    max_images: int = 10,
) -> Figure:
    """Show errors from evaluate(collect_errors=True) in report label order.

    Images must be grayscale or RGB (C, H, W) floats on [0, 1] before
    normalization. Provide the training mean and std to undo normalization.
    """
    if "misclassified" not in result:
        raise ValueError("run evaluate with collect_errors=True")
    if max_images < 1:
        raise ValueError("max_images must be positive")
    if (mean is None) != (std is None):
        raise ValueError("supply both mean and std")
    names = _display_names(result, class_names)
    errors = result["misclassified"]
    targets = [label for label in names if label in errors][:max_images]
    if not targets:
        figure, axis = plt.subplots(figsize=(4, 1))
        axis.set_axis_off()
        axis.text(0.5, 0.5, "No misclassified images", ha="center", va="center")
        return figure

    for target in targets:
        image, _ = errors[target]
        if image.ndim != 3 or image.shape[0] not in (1, 3):
            raise ValueError("expected grayscale or RGB images in (C, H, W) order")
        if mean is not None and std is not None:
            if len(mean) != image.shape[0] or len(std) != image.shape[0]:
                raise ValueError("supply one mean and std per channel")

    columns = min(4, len(targets))
    rows = (len(targets) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(3 * columns, 3 * rows),
        squeeze=False, layout="constrained",
    )
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, target in zip(axes.flat, targets):
        image, guess = errors[target]
        if mean is not None and std is not None:
            image = image * image.new_tensor(std)[:, None, None]
            image = image + image.new_tensor(mean)[:, None, None]
        pixels = image.clamp(0, 1).permute(1, 2, 0).squeeze(-1).numpy()
        if pixels.ndim == 2:
            axis.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            axis.imshow(pixels, interpolation="nearest")
        axis.set_title(f"True: {names[target]}\nPredicted: {names[guess]}")
    return figure
