import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import BestValidationCheckpoint, EpochMetrics, fit


def test_fit_updates_weights_and_validates_without_gradients():
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3))
    starting_weights = model[1].weight.detach().clone()
    loader = DataLoader(
        TensorDataset(torch.ones(3, 1, 2, 2), torch.tensor([0, 1, 2])),
        batch_size=2,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    modes = []
    callbacks = []
    criterion = nn.CrossEntropyLoss()

    def loss_fn(logits, labels):
        modes.append((model.training, torch.is_grad_enabled()))
        return criterion(logits, labels)

    history = fit(
        model, loader, loss_fn, optimizer, epochs=2, validation_batches=loader,
        on_epoch_end=lambda *metrics: callbacks.append(metrics),
    )

    assert modes == ([(True, True)] * 2 + [(False, False)] * 2) * 2
    assert not torch.equal(starting_weights, model[1].weight)
    assert len(history["train"]) == len(history["validation"]) == 2
    assert callbacks == [
        (epoch, train, validation)
        for epoch, (train, validation) in enumerate(
            zip(history["train"], history["validation"]), start=1
        )
    ]
    assert history["validation"][-1].accuracy == pytest.approx(1 / 3)
    with torch.no_grad():
        images, labels = loader.dataset.tensors
        expected_loss = criterion(model(images), labels).item()
    assert history["validation"][-1].loss == pytest.approx(expected_loss)


def test_fit_rejects_empty_batches():
    model = nn.Linear(1, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="at least one sample"):
        fit(model, [], nn.CrossEntropyLoss(), optimizer)


def test_checkpoint_keeps_weights_from_earliest_minimum_validation_loss(tmp_path):
    model = nn.Linear(1, 2)
    path = tmp_path / "checkpoints" / "best.pt"
    checkpoint = BestValidationCheckpoint(model, path, metadata={"seed": 42})

    for epoch, loss in enumerate([1.0, 0.5, 0.5, 0.7, float("nan")], start=1):
        with torch.no_grad():
            model.weight.fill_(epoch)
        checkpoint(epoch, EpochMetrics(0.1, 1.0), EpochMetrics(loss, epoch / 5))

    result = torch.load(path, map_location="cpu", weights_only=True)
    assert result["epoch"] == checkpoint.best_epoch == 2
    assert result["validation_loss"] == checkpoint.best_loss == 0.5
    assert result["validation_accuracy"] == 0.4
    assert result["metadata"] == {"seed": 42}
    torch.testing.assert_close(
        result["model_state_dict"]["weight"], torch.full_like(model.weight, 2)
    )


def test_checkpoint_requires_validation_metrics(tmp_path):
    path = tmp_path / "best.pt"
    checkpoint = BestValidationCheckpoint(nn.Linear(1, 2), path)
    with pytest.raises(ValueError, match="requires validation"):
        checkpoint(1, EpochMetrics(0.1, 1.0), None)
    assert not path.exists()
