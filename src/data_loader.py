"""Load the official CIFAR-10 partitions through Torchvision."""

from collections.abc import Callable
from pathlib import Path

from PIL import Image
from torch import Tensor
from torchvision.datasets import CIFAR10

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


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
