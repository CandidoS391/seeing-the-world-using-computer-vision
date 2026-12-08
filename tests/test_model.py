import pytest
import torch

from src.model import BaselineCNN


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
