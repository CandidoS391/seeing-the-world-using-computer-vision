"""Numerical and lifecycle checks for class-specific Grad-CAM."""

import pytest
import torch
from torch import nn

from src.interpretability import (
    checkpoint_validation, grad_cam, load_grad_cam_checkpoint, overlay_heatmap,
)
from src.model import BaselineCNN, ImprovedCNN, ResidualCNN


@pytest.fixture
def linear_cam():
    """Identity 1×1 features with known logit gradients after global pooling."""
    model = nn.Sequential(
        nn.Conv2d(2, 2, 1, bias=False), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(2, 2, bias=False),
    )
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
        model[3].weight.copy_(torch.tensor([[2., -1.], [0., 1.]]))
    return model


def test_class_gradients_weight_features_and_relu_before_normalizing(linear_cam):
    # Logit 0 gradients are (2/4, -1/4), logit 1 gradients are (0, 1/4).
    image = torch.tensor([[[1., 0.], [2., 3.]], [[0., 2.], [1., 0.]]])
    images = image.repeat(2, 1, 1, 1).requires_grad_()
    expected = torch.tensor([[[1/3, 0.], [0.5, 1.]], [[0., 1.], [0.5, 0.]]])
    maps = grad_cam(linear_cam, images, target_layer="0", target_classes=[0, 1])
    torch.testing.assert_close(maps, expected)
    assert not maps.requires_grad and images.grad is None
    torch.testing.assert_close(
        grad_cam(linear_cam, images), expected[0].expand_as(maps)
    )
    torch.testing.assert_close(
        grad_cam(linear_cam, images, target_layer=linear_cam[0], target_classes=1),
        expected[1].expand_as(maps),
    )


@pytest.mark.parametrize("constant", [0., 1.])
def test_constant_map_is_zero_without_affecting_other_images(linear_cam, constant):
    images = torch.full((2, 2, 4, 6), constant)
    images[1, 1, 0, 0] = 2.
    maps = grad_cam(linear_cam, images, target_classes=torch.tensor([1, 1]))
    assert torch.isfinite(maps).all()
    assert maps[0].count_nonzero() == 0
    assert maps[1].min() == 0 and maps[1].max() == 1


@pytest.mark.parametrize("architecture,layer", [
    (BaselineCNN, "features.3"),
    (ImprovedCNN, "features.2.3"),
    (ResidualCNN, "features.5.residual.3"),
])
def test_cnn_default_layer_and_cleanup(architecture, layer):
    model = architecture(3, 10).train()
    model.features[0].eval()
    modes = [module.training for module in model.modules()]
    param = next(model.parameters())
    param.grad = torch.ones_like(param)
    target = model.get_submodule(layer)
    images = torch.randn(2, 3, 31, 27)
    with torch.no_grad():
        maps = grad_cam(model, images)
    assert maps.shape == (2, 31, 27)
    assert ((maps >= 0) & (maps <= 1)).all()
    torch.testing.assert_close(maps, grad_cam(model, images, target_layer=target))
    assert [module.training for module in model.modules()] == modes
    torch.testing.assert_close(param.grad, torch.ones_like(param))
    assert all(p.grad is None for p in list(model.parameters())[1:])
    assert not target._forward_hooks and not target._backward_hooks
    assert all(m.num_batches_tracked == 0 for m in model.modules()
               if isinstance(m, nn.BatchNorm2d))


def test_frozen_model_and_inference_input(linear_cam):
    linear_cam.requires_grad_(False)
    with torch.inference_mode():
        images = torch.rand(1, 2, 8, 8)
        maps = grad_cam(linear_cam, images, target_classes=1)
    assert maps.max() == 1


@pytest.mark.parametrize("classes", [-1, 2, [1, 0], 0.5])
def test_bad_class_removes_only_own_hook(linear_cam, classes):
    external = linear_cam[0].register_forward_hook(lambda *args: None)
    try:
        with pytest.raises(ValueError, match="class"):
            grad_cam(linear_cam, torch.rand(1, 2, 3, 3), target_classes=classes)
        assert list(linear_cam[0]._forward_hooks) == [external.id]
        assert linear_cam.training
    finally:
        external.remove()


def test_cleanup_when_forward_fails(linear_cam):
    with pytest.raises(RuntimeError):
        grad_cam(linear_cam, torch.rand(1, 3, 4, 4))
    assert not linear_cam[0]._forward_hooks
    assert linear_cam.training


@pytest.mark.parametrize("layer", ["missing", "3", nn.Conv2d(2, 2, 1)])
def test_invalid_target_layer(linear_cam, layer):
    with pytest.raises(ValueError, match="convolution"):
        grad_cam(linear_cam, torch.rand(1, 2, 3, 3), target_layer=layer)


def test_overlay_preserves_unhighlighted_rgb():
    image = torch.rand(3, 4, 5)
    heatmap = torch.zeros(4, 5)
    heatmap[1, 2] = 1.
    overlay = overlay_heatmap(image, heatmap)
    assert overlay.shape == image.shape
    assert ((overlay >= 0) & (overlay <= 1)).all()
    torch.testing.assert_close(overlay[:, heatmap == 0], image[:, heatmap == 0])
    assert not torch.equal(image[:, 1, 2], overlay[:, 1, 2])
    torch.testing.assert_close(overlay_heatmap(image, heatmap, alpha=0), image)
    with pytest.raises(ValueError):
        overlay_heatmap(image, heatmap.T)


@pytest.mark.parametrize("architecture", [BaselineCNN, ImprovedCNN, ResidualCNN])
def test_load_selection_with_saved_options_and_statistics(tmp_path, architecture):
    options = {} if architecture is BaselineCNN else {"dropout": 0.45}
    model = architecture(3, 2, **options).eval()
    metadata = {"classes": ("a", "b"), "rgb_mean": (0.1, 0.2, 0.3),
                "rgb_std": (0.2, 0.2, 0.2), "config": {"seed": 5}}
    if options:  # Legacy baseline checkpoints omit both fields.
        metadata.update(architecture=architecture.__name__, model_options=options)
    path = tmp_path / "best.pt"
    torch.save({"metadata": metadata, "model_state_dict": model.state_dict(),
                "epoch": 3}, path)
    loaded, info = load_grad_cam_checkpoint(path)
    assert isinstance(loaded, architecture) and not loaded.training
    assert info["epoch"] == 3 and info["rgb_mean"] == metadata["rgb_mean"]
    if options:
        assert loaded.dropout.p == 0.45
    images = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(loaded(images), model(images))


def test_recovery_uses_latest_epoch_and_rejects_missing_stats(tmp_path):
    model = ImprovedCNN(3, 2, dropout=0.1)
    dataset = {"classes": ["a", "b"], "rgb_mean": [0.5] * 3, "rgb_std": [0.1] * 3}
    record = {"architecture": "ImprovedCNN", "dataset": dataset,
              "hyperparameters": {"model_options": {"dropout": 0.1}}}
    state = {"signature": {"config": record}, "completed_epochs": 5,
             "model_state_dict": model.state_dict(), "best": {"epoch": 2}}
    path = tmp_path / "latest.pt"
    torch.save(state, path)
    loaded, info = load_grad_cam_checkpoint(path)
    assert info["epoch"] == 5 and loaded.dropout.p == 0.1
    del dataset["rgb_std"]
    torch.save(state, path)
    with pytest.raises(ValueError, match="normalization"):
        load_grad_cam_checkpoint(path)


def test_validation_reuses_config_and_rejects_mismatch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    training = SimpleNamespace(
        classes=("first", "second"), mean=(0.1, 0.2, 0.3), std=(0.2, 0.3, 0.4),
        validation=SimpleNamespace(dataset=SimpleNamespace()),
    )

    def prepare(**kwargs):
        assert kwargs == dict(
            seed=9, root=tmp_path, download=False, validation_fraction=0.2,
            train_samples_per_class=8, validation_samples_per_class=2,
        )
        return training

    monkeypatch.setattr("src.interpretability.prepare_cifar10_splits", prepare)
    info = {
        "config": {"seed": 9, "validation_fraction": 0.2,
                   "train_limit": 8, "validation_limit": 2},
        "classes": list(training.classes),
        "rgb_mean": training.mean,
        "rgb_std": training.std,
    }
    validation = checkpoint_validation(info, root=tmp_path)
    info["config"].update(seed=23, split_seed=9, training_seed=17)
    checkpoint_validation(info, root=tmp_path)
    pixels = validation.dataset.transform(Image.new("RGB", (32, 32), color="red"))
    torch.testing.assert_close(pixels[:, 0, 0], torch.tensor([4.5, -2/3, -0.75]))
    with pytest.raises(ValueError, match="statistics"):
        checkpoint_validation({**info, "rgb_std": (1., 1., 1.)}, root=tmp_path)
    with pytest.raises(ValueError, match="class orders"):
        checkpoint_validation({**info, "classes": ["second", "first"]}, root=tmp_path)


def test_cleanup_on_gradient_failure(linear_cam, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("gradient failed")

    monkeypatch.setattr(torch.autograd, "grad", fail)
    with pytest.raises(RuntimeError, match="gradient failed"):
        grad_cam(linear_cam, torch.rand(1, 2, 3, 3))
    assert not linear_cam[0]._forward_hooks
    assert linear_cam.training
