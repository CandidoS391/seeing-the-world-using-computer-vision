import pytest
import torch
from PIL import Image
from torchvision.transforms import RandomHorizontalFlip

from src.preprocessing import build_transforms


def test_resize_and_rgb_channel_order():
    _, evaluate = build_transforms((4, 7))
    tensor = evaluate(Image.new("RGB", (3, 2), (255, 128, 0)))

    assert tensor.shape == (3, 4, 7)
    assert tensor.dtype == torch.float32
    expected = torch.tensor([1, 128 / 255, 0])
    torch.testing.assert_close(tensor[:, 0, 0], expected)


def test_grayscale_normalization():
    train, evaluate = build_transforms((4, 5), mean=(0.5,), std=(0.25,))
    image = Image.new("L", (2, 2), 255)

    expected = torch.full((1, 4, 5), 2.0)
    torch.testing.assert_close(train(image), expected)
    torch.testing.assert_close(evaluate(image), expected)


def test_augmentation_only_applies_in_training():
    image = Image.new("L", (2, 1))
    image.putdata([0, 255])
    train, evaluate = build_transforms(
        (1, 2), augmentation=(RandomHorizontalFlip(p=1),)
    )

    torch.testing.assert_close(train(image), evaluate(image).flip(-1))
    torch.testing.assert_close(evaluate(image), torch.tensor([[[0.0, 1.0]]]))


@pytest.mark.parametrize(
    "normalization", [{"mean": (0.0,)}, {"mean": (0,), "std": (0,)}]
)
def test_invalid_normalization(normalization):
    with pytest.raises(ValueError):
        build_transforms((4, 4), **normalization)
