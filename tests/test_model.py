import pytest
import torch
from torch import nn

from src.model import BaselineCNN, ImprovedCNN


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
