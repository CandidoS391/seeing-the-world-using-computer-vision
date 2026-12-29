"""Load the official CIFAR-10 partitions through Torchvision."""

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10

from .preprocessing import build_transforms

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
RGB_STATS_BATCH_SIZE = 512


@dataclass(frozen=True)
class CIFAR10Splits:
    """Transformed training and validation subsets with training-only RGB stats."""

    train: Subset
    validation: Subset
    mean: tuple[float, ...]
    std: tuple[float, ...]
    classes: tuple[str, ...]


def with_training_augmentation(
    splits: CIFAR10Splits,
    augmentation: Sequence[Callable[[Image.Image], Image.Image]],
) -> CIFAR10Splits:
    """Replace only the training transform, sharing pixels, indices and validation."""
    dataset = copy(splits.train.dataset)
    dataset.transform, _ = build_transforms(
        (32, 32), mean=splits.mean, std=splits.std, augmentation=augmentation
    )
    return replace(splits, train=Subset(dataset, splits.train.indices))


def load_cifar10(
    *,
    train: bool = True,
    root: str | Path = DEFAULT_DATA_ROOT,
    transform: Callable[[Image.Image], Image.Image | Tensor] | None = None,
    download: bool = True,
) -> CIFAR10:
    """Load the official training partition, or the test partition if train=False.

    Torchvision checks file integrity and reuses a valid cache. With download
    enabled, it retrieves and extracts the official archive when needed. Set
    download=False for an offline cache. Root is the directory containing (or
    receiving) the extracted cifar-10-batches-py folder.

    Each item contains a 32-by-32 RGB PIL image (or its transformed value) and
    an integer class index. Use the training partition for exploratory analysis.
    """
    return CIFAR10(
        root=Path(root).expanduser(),
        train=train,
        transform=transform,
        download=download,
    )


def _limit_per_class(
    indices: np.ndarray, targets: np.ndarray, class_count: int, limit: int | None
) -> np.ndarray:
    """Take the requested number per class from shuffled split indices."""
    if limit is None:
        return indices
    if limit < 1:
        raise ValueError("samples per class must be positive")
    split_targets = targets[indices]
    groups = [indices[split_targets == label] for label in range(class_count)]
    if any(len(group) < limit for group in groups):
        raise ValueError("samples per class exceeds the smallest class in the split")
    return np.concatenate([group[:limit] for group in groups])


def _training_rgb_statistics(
    images: np.ndarray, indices: np.ndarray
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Calculate population moments from selected uint8 NHWC images on [0, 1]."""
    totals = np.zeros(3, dtype=np.float64)
    squared_totals = np.zeros_like(totals)
    for start in range(0, len(indices), RGB_STATS_BATCH_SIZE):
        batch = images[indices[start : start + RGB_STATS_BATCH_SIZE]]
        totals += batch.sum(axis=(0, 1, 2), dtype=np.float64)
        squared_totals += np.square(batch, dtype=np.float64).sum(axis=(0, 1, 2))
    pixels_per_channel = len(indices) * images.shape[1] * images.shape[2]
    mean = totals / pixels_per_channel
    variance = squared_totals / pixels_per_channel - mean**2
    std = np.sqrt(np.maximum(variance, 0))
    # Center any constant channel without dividing by zero.
    std[std == 0] = 255
    return tuple((mean / 255).tolist()), tuple((std / 255).tolist())


def prepare_cifar10_splits(
    *,
    validation_fraction: float = 0.1,
    seed: int = 42,
    root: str | Path = DEFAULT_DATA_ROOT,
    download: bool = True,
    augmentation: Sequence[Callable[[Image.Image], Image.Image]] = (),
    train_samples_per_class: int | None = None,
    validation_samples_per_class: int | None = None,
) -> CIFAR10Splits:
    """Build seeded, stratified subsets of the official training partition.

    Optional per-class limits apply after splitting and are intended for quick
    runs. Fit RGB normalization on the selected training images before
    augmentation. Both subsets yield float tensors shaped (3, 32, 32) and
    integer class indices. Validation uses the deterministic evaluation transform.
    """
    dataset = load_cifar10(train=True, root=root, download=download)
    targets = np.asarray(dataset.targets)
    train_indices, validation_indices = train_test_split(
        np.arange(len(targets)),
        test_size=validation_fraction,
        random_state=seed,
        stratify=targets,
    )
    train_indices = _limit_per_class(
        train_indices, targets, len(dataset.classes), train_samples_per_class
    )
    validation_indices = _limit_per_class(
        validation_indices, targets, len(dataset.classes),
        validation_samples_per_class,
    )
    mean, std = _training_rgb_statistics(dataset.data, train_indices)
    train_transform, validation_transform = build_transforms(
        (32, 32), mean=mean, std=std, augmentation=augmentation
    )

    # Both views reuse the loaded pixels while owning their transform settings.
    train_dataset = copy(dataset)
    train_dataset.transform = train_transform
    validation_dataset = copy(dataset)
    validation_dataset.transform = validation_transform
    return CIFAR10Splits(
        train=Subset(train_dataset, train_indices.tolist()),
        validation=Subset(validation_dataset, validation_indices.tolist()),
        mean=mean,
        std=std,
        classes=tuple(dataset.classes),
    )
