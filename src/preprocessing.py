"""Build training and evaluation transforms for PIL images."""

from collections.abc import Callable, Sequence

from PIL import Image
from torchvision import transforms


def build_transforms(
    size: tuple[int, int],
    *,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    augmentation: Sequence[Callable[[Image.Image], Image.Image]] = (),
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return training and evaluation transforms yielding (C, H, W) tensors.

    Size is (height, width). Supply both mean and std, with one value per
    channel, to normalize the tensor. Standard 8-bit PIL images become floats
    in [0, 1] before normalization. Use RGB or grayscale (L) images for a
    consistent channel count.

    Training applies the supplied PIL-to-PIL augmentations before resizing.
    Both pipelines preserve the input image mode and use the same resize and
    normalization settings.
    """
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("size must contain a positive height and width")
    if (mean is None) != (std is None):
        raise ValueError("mean and std must be supplied together")

    steps = [transforms.Resize(size), transforms.ToTensor()]
    if mean is not None and std is not None:
        if len(mean) == 0 or len(mean) != len(std):
            raise ValueError("mean and std must have equal nonzero length")
        if any(not value > 0 for value in std):
            raise ValueError("std values must be positive")
        steps.append(transforms.Normalize(mean, std))
    training = transforms.Compose([*augmentation, *steps])
    evaluation = transforms.Compose(steps)
    return training, evaluation
