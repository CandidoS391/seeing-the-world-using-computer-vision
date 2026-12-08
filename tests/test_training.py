import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import fit


def test_fit_updates_weights_and_validates_without_gradients():
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3))
    starting_weights = model[1].weight.detach().clone()
    loader = DataLoader(
        TensorDataset(torch.ones(3, 1, 2, 2), torch.tensor([0, 1, 2])),
        batch_size=2,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    modes = []
    criterion = nn.CrossEntropyLoss()

    def loss_fn(logits, labels):
        modes.append((model.training, torch.is_grad_enabled()))
        return criterion(logits, labels)

    history = fit(
        model, loader, loss_fn, optimizer, epochs=2, validation_batches=loader
    )

    assert modes == ([(True, True)] * 2 + [(False, False)] * 2) * 2
    assert not torch.equal(starting_weights, model[1].weight)
    assert len(history["train"]) == len(history["validation"]) == 2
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
