import numpy as np
import pytest
import torch
from torch import nn

from src.evaluation import classification_metrics, evaluate


def test_multiclass_metrics_with_explicit_order_and_missing_class():
    metrics = classification_metrics(
        [0, 0, 1, 2], [0, 1, 1, 0], labels=[2, 0, 1, 3]
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.25
    assert metrics["recall"] == 0.375
    assert metrics["f1"] == pytest.approx(7 / 24)
    assert metrics["labels"] == [2, 0, 1, 3]
    np.testing.assert_array_equal(
        metrics["confusion_matrix"],
        [[0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
    )


@pytest.mark.parametrize("labels", [[0], [0, 1, 1]])
def test_invalid_labels(labels):
    with pytest.raises(ValueError, match="labels must be unique"):
        classification_metrics([0], [1], labels=labels)


def test_evaluate_uses_inference_mode_and_restores_training_mode():
    class IdentityClassifier(nn.Module):
        def forward(self, images):
            assert not self.training
            assert not torch.is_grad_enabled()
            return images.flatten(1)

    model = IdentityClassifier()
    images = torch.eye(3).reshape(3, 3, 1, 1)
    metrics = evaluate(model, [(images, torch.arange(3))])

    assert metrics["accuracy"] == 1.0
    assert model.training
