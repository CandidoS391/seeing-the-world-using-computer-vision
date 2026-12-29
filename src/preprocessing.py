"""Build training and evaluation transforms for PIL images."""

from collections.abc import Callable, Sequence

from PIL import Image
from torchvision import transforms


def build_cifar10_augmentation(
    policy: str, *, num_ops: int = 2, magnitude: int = 9
) -> tuple[Callable[[Image.Image], Image.Image], ...]:
    """Return one training policy for 32×32 RGB PIL images.

    RandAugment uses num_ops operations and magnitude bin 0 through 30.
    AutoAugment and RandAugment run independently of crop and flip.
    """
    if policy == "none":
        return ()
    if policy == "crop_flip":
        return (transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip())
    if policy == "autoaugment":
        return (transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),)
    if policy == "randaugment":
        if type(num_ops) is not int or num_ops < 1:
            raise ValueError("num_ops must be a positive integer")
        if type(magnitude) is not int or not 0 <= magnitude <= 30:
            raise ValueError("magnitude must be an integer from 0 to 30")
        return (transforms.RandAugment(num_ops=num_ops, magnitude=magnitude),)
    raise ValueError(f"unknown CIFAR-10 augmentation policy: {policy}")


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
