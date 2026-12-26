import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from torch import nn

from src.evaluation import (
    classification_metrics,
    count_trainable_parameters,
    evaluate,
    plot_confusion_matrix,
    plot_misclassified_images,
)


def test_multiclass_metrics_with_explicit_order_and_missing_class():
    metrics = classification_metrics(
        [0, 0, 1, 2], [0, 1, 1, 0], labels=[2, 0, 1, 3]
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.25
    assert metrics["recall"] == 0.375
    assert metrics["f1"] == pytest.approx(7 / 24)
    assert metrics["labels"] == [2, 0, 1, 3]
    assert list(metrics["per_class"]) == metrics["labels"]
    assert metrics["per_class"][1] == pytest.approx({
        "support": 1, "accuracy": 1, "precision": 0.5, "recall": 1, "f1": 2 / 3
    })
    assert metrics["per_class"][0]["accuracy"] == 0.5
    assert metrics["per_class"][2]["precision"] == 0
    assert all(value == 0 for value in metrics["per_class"][3].values())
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
    assert "misclassified" not in metrics
    assert model.training


@pytest.mark.parametrize("targets, predictions", [([], []), ([1], [1, 2])])
def test_invalid_input_lengths(targets, predictions):
    with pytest.raises(ValueError, match="equal nonzero lengths"):
        classification_metrics(targets, predictions)


def test_imbalanced_scores_and_predicted_only_class():
    result = classification_metrics([4, 4, 4, 5], [4, 4, 6, 4])
    assert result["accuracy"] == 0.5
    assert result["recall"] == pytest.approx(2 / 9)
    assert result["per_class"][4]["accuracy"] == pytest.approx(2 / 3)
    assert result["per_class"][6]["support"] == 0
    assert result["per_class"][6]["recall"] == 0


def test_evaluate_collects_first_error_per_class_across_batches():
    images = torch.eye(3).reshape(3, 3, 1, 1)
    batches = [(images, torch.tensor([0, 0, 0])), (images[:1], torch.tensor([2]))]
    model = nn.Flatten().eval()
    result = evaluate(model, batches, collect_errors=True)
    assert not model.training
    assert result["accuracy"] == 0.25
    errors = result["misclassified"]
    assert set(errors) == {0, 2}
    assert errors[0][1] == 1 and errors[2][1] == 0
    images.zero_()
    torch.testing.assert_close(errors[0][0].flatten(), torch.tensor([0., 1., 0.]))


def test_confusion_matrix_plot_preserves_order_and_orientation():
    result = classification_metrics([5, 5, 2], [2, 2, 2], labels=[5, 2])
    figure = plot_confusion_matrix(result, class_names=["five", "two"])
    try:
        axis = figure.axes[0]
        np.testing.assert_array_equal(axis.images[0].get_array(), [[0, 2], [0, 1]])
        assert [tick.get_text() for tick in axis.get_xticklabels()] == ["five", "two"]
        assert axis.get_ylabel() == "True label"
        figure.canvas.draw()
    finally:
        plt.close(figure)


def test_gallery_reverses_rgb_normalization_and_limits_images():
    pixels = torch.tensor([0.25, 0.5, 0.75]).view(3, 1, 1).expand(3, 2, 2)
    normalized = (pixels - 0.5) / 0.25
    result = classification_metrics([4, 2], [2, 4], labels=[4, 2])
    result["misclassified"] = {2: (normalized, 4), 4: (normalized, 2)}
    figure = plot_misclassified_images(
        result, class_names=["bird", "cat"], mean=[0.5] * 3, std=[0.25] * 3,
        max_images=1,
    )
    try:
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        assert axis.get_title() == "True: bird\nPredicted: cat"
        np.testing.assert_allclose(axis.images[0].get_array(), pixels.permute(1, 2, 0))
        torch.testing.assert_close(normalized, (pixels - 0.5) / 0.25)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("label", [0, 1])
def test_grayscale_gallery_and_perfect_predictions(label):
    batches = [(torch.ones(1, 1, 2, 2), torch.tensor([label]))]
    result = evaluate(nn.Flatten(), batches, labels=range(4), collect_errors=True)
    figure = plot_misclassified_images(result)
    try:
        axis = figure.axes[0]
        if label == 0:
            assert axis.texts[0].get_text() == "No misclassified images"
        else:
            assert axis.images[0].get_array().shape == (2, 2)
    finally:
        plt.close(figure)


def test_invalid_plot_arguments():
    result = classification_metrics([0], [1])
    with pytest.raises(ValueError, match="collect_errors"):
        plot_misclassified_images(result)
    with pytest.raises(ValueError, match="one class name"):
        plot_confusion_matrix(result, class_names=["cat"])
    result["misclassified"] = {}
    with pytest.raises(ValueError, match="positive"):
        plot_misclassified_images(result, max_images=0)
    with pytest.raises(ValueError, match="mean and std"):
        plot_misclassified_images(result, mean=[0.5])
    result["misclassified"] = {0: (torch.zeros(3, 2, 2), 1)}
    with pytest.raises(ValueError, match="per channel"):
        plot_misclassified_images(result, mean=[0.5], std=[0.5])


def test_parameter_count_excludes_frozen_parameters_and_buffers():
    model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    assert count_trainable_parameters(model) == 12
    model[0].weight.requires_grad_(False)
    assert count_trainable_parameters(model) == 6
    model.requires_grad_(False)
    assert count_trainable_parameters(model) == 0
