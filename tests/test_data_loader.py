import hashlib
import pickle

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.datasets import CIFAR10
from torchvision.transforms import RandomHorizontalFlip

from src.data_loader import (
    load_cifar10, prepare_cifar10_splits, with_training_augmentation,
)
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


@pytest.fixture
def split_dataset(monkeypatch):
    """Supply a training-only CIFAR-like dataset with asymmetric images."""
    dataset = CIFAR10.__new__(CIFAR10)
    dataset.data = np.arange(30, dtype=np.uint8)[:, None, None, None] + np.zeros(
        (30, 32, 32, 3), dtype=np.uint8
    )
    dataset.data[:, :, :16, :] += np.array([10, 20, 30], dtype=np.uint8)
    dataset.targets = np.repeat(np.arange(3), 10).tolist()
    dataset.classes = ["zero", "one", "two"]
    dataset.transform = dataset.target_transform = None

    def load(*, train, root, download):
        assert train is True
        return dataset

    monkeypatch.setattr("src.data_loader.load_cifar10", load)
    return dataset


def test_cifar10_split_is_seeded_disjoint_and_stratified(split_dataset):
    first = prepare_cifar10_splits(validation_fraction=0.3, seed=8)
    repeated = prepare_cifar10_splits(validation_fraction=0.3, seed=8)
    changed = prepare_cifar10_splits(validation_fraction=0.3, seed=9)
    train, validation = set(first.train.indices), set(first.validation.indices)

    assert first.train.indices == repeated.train.indices
    assert first.validation.indices == repeated.validation.indices
    assert first.validation.indices != changed.validation.indices
    assert train.isdisjoint(validation)
    assert train | validation == set(range(len(split_dataset.targets)))
    targets = np.asarray(split_dataset.targets)
    np.testing.assert_array_equal(np.bincount(targets[list(train)]), [7, 7, 7])
    np.testing.assert_array_equal(np.bincount(targets[list(validation)]), [3, 3, 3])


def test_cifar10_stats_use_only_selected_training_images(split_dataset):
    splits = prepare_cifar10_splits(
        validation_fraction=0.3, train_samples_per_class=2,
        validation_samples_per_class=1,
        augmentation=(RandomHorizontalFlip(p=1),),
    )
    targets = np.asarray(split_dataset.targets)
    np.testing.assert_array_equal(
        np.bincount(targets[splits.train.indices]), [2, 2, 2]
    )
    np.testing.assert_array_equal(
        np.bincount(targets[splits.validation.indices]), [1, 1, 1]
    )
    training_pixels = split_dataset.data[splits.train.indices] / 255.0
    np.testing.assert_allclose(splits.mean, training_pixels.mean(axis=(0, 1, 2)))
    np.testing.assert_allclose(splits.std, training_pixels.std(axis=(0, 1, 2)))

    valid_index = splits.validation.indices[0]
    train_index = splits.train.indices[0]
    validation_image, _ = splits.validation[0]
    expected = (split_dataset.data[valid_index] / 255.0 - splits.mean) / splits.std
    torch.testing.assert_close(
        validation_image, torch.tensor(expected, dtype=torch.float32).permute(2, 0, 1)
    )
    train_image, _ = splits.train[0]
    unaugmented, _ = splits.validation.dataset[train_index]
    torch.testing.assert_close(train_image, unaugmented.flip(-1))
    assert splits.train.dataset.data is splits.validation.dataset.data
    assert split_dataset.transform is None


def test_cifar10_split_rejects_unavailable_class_budget(split_dataset):
    with pytest.raises(ValueError, match="smallest class"):
        prepare_cifar10_splits(
            validation_fraction=0.3, validation_samples_per_class=4
        )


def test_training_view_preserves_indices_normalization_and_validation(split_dataset):
    base = prepare_cifar10_splits(validation_fraction=0.3)
    original, label = base.train[0]
    flipped = with_training_augmentation(base, (RandomHorizontalFlip(p=1),))
    assert flipped.train.dataset.data is base.train.dataset.data
    assert flipped.train.indices == base.train.indices
    assert flipped.validation is base.validation
    assert (flipped.mean, flipped.std) == (base.mean, base.std)
    assert flipped.train[0][1] == label
    torch.testing.assert_close(flipped.train[0][0], original.flip(-1))
    torch.testing.assert_close(base.train[0][0], original)


def test_independent_seed_streams_and_ordered_split_hashes(split_dataset):
    from src.experiment import cifar10_metadata, resolve_seeds

    legacy = resolve_seeds({"seed": 8})
    assert legacy == {"split_seed": 8, "model_seed": 8, "training_seed": 8}
    config = resolve_seeds({"seed": 8, "model_seed": 0, "training_seed": 4})
    assert config == {"split_seed": 8, "model_seed": 0, "training_seed": 4}
    splits = prepare_cifar10_splits(validation_fraction=0.3, seed=config["split_seed"])
    first = cifar10_metadata(splits, seed=8)
    changed = cifar10_metadata(splits, 8, training_seed=config["training_seed"])
    assert changed["train_loader_seed"] == 4
    assert changed["validation_loader_seed"] == 5
    assert changed["split_seed"] == 8
    assert first["split_hashes"] == changed["split_hashes"]
    assert len(first["split_hashes"]["train"]) == 64
    splits.train.indices.reverse()
    reordered = cifar10_metadata(splits, 8)["split_hashes"]
    assert reordered["train"] != first["split_hashes"]["train"]
    assert reordered["validation"] == first["split_hashes"]["validation"]
