import pytest
import torch
from torch import nn

from src.model import BaselineCNN, ImprovedCNN, ResidualBlock, ResidualCNN


@pytest.mark.parametrize(
    ("channels", "classes", "height", "width"),
    [(3, 5, 12, 16), (1, 3, 4, 9)],
)
def test_forward_shape(channels, classes, height, width):
    model = BaselineCNN(channels, classes)
    with torch.inference_mode():
        logits = model(torch.zeros(2, channels, height, width))
    assert logits.shape == (2, classes)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    ("channels", "classes", "height", "width"),
    [(3, 10, 32, 32), (1, 4, 8, 13), (3, 2, 17, 21)],
)
def test_improved_cnn_shapes_and_eval_mode(channels, classes, height, width):
    model = ImprovedCNN(channels, classes).eval()
    images = torch.randn(2, channels, height, width)
    with torch.inference_mode():
        assert model.features(images).shape == (2, 64, 1, 1)
        logits = model(images)
        assert logits.shape == (2, classes)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(model(images), logits)


def test_improved_cnn_blocks_and_dropout():
    model = ImprovedCNN(3, 10, dropout=0.4)
    layers = list(model.modules())
    assert sum(isinstance(layer, nn.Conv2d) for layer in layers) == 6
    assert sum(isinstance(layer, nn.BatchNorm2d) for layer in layers) == 6
    assert sum(isinstance(layer, nn.MaxPool2d) for layer in layers) == 3
    assert isinstance(model.features[-1], nn.AdaptiveAvgPool2d)
    assert isinstance(model.dropout, nn.Dropout)
    assert model.dropout.p == 0.4
    with pytest.raises(ValueError):
        ImprovedCNN(3, 10, dropout=1.1)


def test_improved_cnn_updates_batch_statistics_and_backpropagates():
    model = ImprovedCNN(3, 10).train()
    batch_norm = model.features[0][1]
    logits = model(torch.randn(4, 3, 16, 16))
    nn.CrossEntropyLoss()(logits, torch.arange(4)).backward()
    assert batch_norm.num_batches_tracked.item() == 1
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    model.eval()
    with torch.inference_mode():
        model(torch.randn(1, 3, 8, 8))
    assert batch_norm.num_batches_tracked.item() == 1


def test_identity_shortcut_preserves_positive_inputs_and_gradients():
    block = ResidualBlock(4, 4).eval()
    assert isinstance(block.shortcut, nn.Identity)
    # Isolate the shortcut by zeroing the last normalization scale.
    nn.init.zeros_(block.residual[-1].weight)
    inputs = torch.linspace(-1, 1, 80).reshape(1, 4, 4, 5).requires_grad_()
    outputs = block(inputs)
    torch.testing.assert_close(outputs, inputs.relu())
    outputs.sum().backward()
    torch.testing.assert_close(inputs.grad, (inputs > 0).float())


@pytest.mark.parametrize("channels,stride", [(8, 1), (4, 2), (8, 2)])
def test_projection_shortcut_aligns_and_adds_features(channels, stride):
    block = ResidualBlock(4, channels, stride).eval()
    projection = block.shortcut[0]
    assert isinstance(projection, nn.Conv2d)
    assert projection.kernel_size == (1, 1)
    assert projection.stride == (stride, stride)
    inputs = torch.randn(2, 4, 9, 13)
    outputs = block(inputs)
    assert outputs.shape == (2, channels, 8 // stride + 1, 12 // stride + 1)
    expected = (block.residual(inputs) + block.shortcut(inputs)).relu()
    torch.testing.assert_close(outputs, expected)
    outputs.square().mean().backward()
    for weight in (projection.weight, block.residual[0].weight):
        assert torch.isfinite(weight.grad).all()
        assert torch.count_nonzero(weight.grad) > 0


@pytest.mark.parametrize("channels,classes", [(3, 10), (1, 4)])
def test_residual_cnn_feature_shapes_and_backpropagation(channels, classes):
    model = ResidualCNN(channels, classes, dropout=0.0)
    images = torch.randn(2, channels, 32, 32, requires_grad=True)
    with torch.no_grad():
        model.eval()
        features = images
        shapes = []
        for layer in model.features:
            features = layer(features)
            if isinstance(layer, ResidualBlock):
                shapes.append(tuple(features.shape[1:]))
        assert shapes == [(16, 32, 32), (32, 16, 16), (64, 8, 8)]
        assert features.shape == (2, 64, 1, 1)

    model.train()
    logits = model(images)
    assert logits.shape == (2, classes)
    nn.CrossEntropyLoss()(logits, torch.arange(2)).backward()
    assert torch.isfinite(images.grad).all()
    assert torch.count_nonzero(images.grad) > 0
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
