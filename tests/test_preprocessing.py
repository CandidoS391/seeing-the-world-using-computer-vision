import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import RandomHorizontalFlip

from src.preprocessing import build_cifar10_augmentation, build_transforms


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


def test_cifar10_policy_composition():
    assert build_cifar10_augmentation("none") == ()
    crop, flip = build_cifar10_augmentation("crop_flip")
    assert isinstance(crop, transforms.RandomCrop)
    assert crop.size == (32, 32) and crop.padding == 4
    assert isinstance(flip, RandomHorizontalFlip) and flip.p == 0.5
    auto, = build_cifar10_augmentation("autoaugment")
    assert auto.policy == transforms.AutoAugmentPolicy.CIFAR10
    rand, = build_cifar10_augmentation("randaugment", num_ops=3, magnitude=12)
    assert isinstance(rand, transforms.RandAugment)
    assert rand.num_ops == 3 and rand.magnitude == 12


@pytest.mark.parametrize("policy", ["none", "crop_flip", "autoaugment", "randaugment"])
def test_seeded_training_policy_and_clean_validation(policy):
    image = Image.frombytes("RGB", (32, 32), bytes(range(256)) * 12)
    train, validation = build_transforms(
        (32, 32), mean=(0.5,) * 3, std=(0.25,) * 3,
        augmentation=build_cifar10_augmentation(policy),
    )
    expected = (transforms.ToTensor()(image) - 0.5) / 0.25
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        samples = torch.stack([train(image) for _ in range(8)])
        torch.manual_seed(42)
        torch.testing.assert_close(samples, torch.stack([train(image) for _ in range(8)]))
    assert samples.shape == (8, 3, 32, 32)
    assert torch.isfinite(samples).all()
    assert torch.equal(samples, expected.expand_as(samples)) == (policy == "none")
    torch.testing.assert_close(validation(image), expected)


@pytest.mark.parametrize("kwargs", [
    {"num_ops": 0}, {"num_ops": 1.5}, {"magnitude": -1}, {"magnitude": 31},
])
def test_invalid_randaugment_parameters(kwargs):
    with pytest.raises(ValueError):
        build_cifar10_augmentation("randaugment", **kwargs)


def test_invalid_policy_name():
    with pytest.raises(ValueError, match="unknown"):
        build_cifar10_augmentation("typo")
