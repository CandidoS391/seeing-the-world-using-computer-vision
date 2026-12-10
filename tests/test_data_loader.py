import hashlib
import pickle

import numpy as np
import pytest
from PIL import Image
from torchvision.datasets import CIFAR10

from src.data_loader import load_cifar10
from src.preprocessing import build_transforms


@pytest.fixture
def cifar_cache(tmp_path, monkeypatch):
    """Create a tiny CIFAR-format cache with real Torchvision integrity checks."""
    batches = tmp_path / CIFAR10.base_folder
    batches.mkdir()

    def write_batch(name, payload):
        content = pickle.dumps(payload)
        (batches / name).write_bytes(content)
        return hashlib.md5(content).hexdigest()

    train_pixels = np.zeros((1, 3072), dtype=np.uint8)
    train_pixels[:, :1024] = 255
    train_hash = write_batch("data_batch_1", {"data": train_pixels, "labels": [0]})
    test_hash = write_batch("test_batch", {"data": train_pixels, "labels": [1]})
    meta_hash = write_batch("batches.meta", {"label_names": ["first", "second"]})

    monkeypatch.setattr(CIFAR10, "train_list", [("data_batch_1", train_hash)])
    monkeypatch.setattr(CIFAR10, "test_list", [("test_batch", test_hash)])
    monkeypatch.setattr(CIFAR10, "meta", {**CIFAR10.meta, "md5": meta_hash})

    def unexpected_download(*args, **kwargs):
        pytest.fail("A valid cache or download=False must not retrieve an archive")

    monkeypatch.setattr(
        "torchvision.datasets.cifar.download_and_extract_archive",
        unexpected_download,
    )
    return tmp_path


def test_load_cifar10_reuses_cache_and_keeps_partitions_separate(cifar_cache):
    training = load_cifar10(root=cifar_cache)
    testing = load_cifar10(train=False, root=cifar_cache, download=False)

    assert len(training) == len(testing) == 1
    image, label = training[0]
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (32, 32)
    assert image.getpixel((0, 0)) == (255, 0, 0)
    assert label == 0
    assert testing[0][1] == 1


def test_load_cifar10_applies_existing_transform(cifar_cache):
    _, transform = build_transforms((12, 20))
    dataset = load_cifar10(root=cifar_cache, transform=transform, download=False)
    image, _ = dataset[0]

    assert image.shape == (3, 12, 20)
    assert image[:, 0, 0].tolist() == [1, 0, 0]


def test_load_cifar10_rejects_corrupt_offline_cache(cifar_cache):
    (cifar_cache / CIFAR10.base_folder / "data_batch_1").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="corrupted"):
        load_cifar10(root=cifar_cache, download=False)
