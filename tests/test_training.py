import matplotlib.pyplot as plt
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import (
    BestValidationCheckpoint,
    EpochMetrics,
    build_scheduler,
    fit,
    plot_learning_rates,
)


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


@pytest.fixture
def training_setup():
    """Use one deterministic optimizer update per epoch."""
    model = nn.Linear(1, 2)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    batches = [(torch.ones(2, 1), torch.zeros(2, dtype=torch.long))]
    return model, optimizer, batches


def scripted_loss(losses):
    """Use real training gradients and one controlled validation loss per epoch."""
    values = iter(losses)

    def loss(logits, labels):
        if torch.is_grad_enabled():
            return nn.functional.cross_entropy(logits, labels)
        return logits.new_tensor(next(values))

    return loss


def test_default_fit_preserves_history_and_fixed_rate(training_setup):
    model, optimizer, batches = training_setup
    history = fit(model, batches, nn.CrossEntropyLoss(), optimizer, epochs=3)
    assert set(history) == {"train"}
    assert len(history["train"]) == 3
    assert optimizer.param_groups[0]["lr"] == 0.2
    with pytest.raises(ValueError, match="record_lr"):
        plot_learning_rates(history)


def test_early_stopping_resets_on_significant_cumulative_gain(training_setup):
    model, optimizer, batches = training_setup
    callbacks = []
    # An exact delta does not reset patience. A cumulative drop of 0.375 does.
    losses = [2.0, 1.75, 1.625, 1.625, 1.75, 0.5]
    history = fit(
        model, batches, scripted_loss(losses), optimizer, epochs=len(losses),
        validation_batches=batches, patience=2, min_delta=0.25, record_lr=True,
        on_epoch_end=lambda epoch, *_: callbacks.append(epoch),
    )
    assert callbacks == [1, 2, 3, 4, 5]
    assert len(history["train"]) == len(history["validation"]) == 5
    assert history["learning_rates"] == [(0.2,)] * 5


@pytest.mark.parametrize("save_to_disk", [False, True])
def test_stop_restores_small_improvement_even_on_last_epoch(
    training_setup, tmp_path, save_to_disk
):
    model, optimizer, batches = training_setup
    path = tmp_path / "best.pt" if save_to_disk else None
    checkpoint = BestValidationCheckpoint(model, path)
    history = fit(
        model, batches, scripted_loss([1.0, 0.875, 0.75, 0.5]), optimizer,
        epochs=4, validation_batches=batches, patience=2, min_delta=0.5,
        on_epoch_end=checkpoint, restore_best=True,
    )
    assert len(history["train"]) == 3
    assert checkpoint.best_epoch == 3
    assert checkpoint.best_loss == 0.75
    if save_to_disk:
        saved = torch.load(path, weights_only=True)
        assert saved["epoch"] == 3
    else:
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("patience", [None, 1])
def test_optional_restore_with_custom_callback(training_setup, patience, restore):
    model, optimizer, batches = training_setup
    weights = []
    history = fit(
        model, batches, scripted_loss([0.5, 0.5, 1.0]), optimizer,
        epochs=3, validation_batches=batches, patience=patience,
        restore_best=restore,
        on_epoch_end=lambda *_: weights.append(model.weight.detach().clone()),
    )
    assert len(history["train"]) == len(weights) == (3 if patience is None else 2)
    assert not torch.equal(weights[0], weights[-1])
    torch.testing.assert_close(model.weight, weights[0] if restore else weights[-1])


@pytest.mark.parametrize("save_to_disk", [False, True])
def test_checkpoint_restores_batch_norm_buffers_and_parameters(tmp_path, save_to_disk):
    model = nn.BatchNorm1d(2)
    path = tmp_path / "best.pt" if save_to_disk else None
    checkpoint = BestValidationCheckpoint(model, path)
    metrics = EpochMetrics(1.0, 0.0)
    checkpoint(1, metrics, metrics)
    model(torch.ones(3, 2))
    nn.init.zeros_(model.weight)
    checkpoint(2, metrics, metrics)
    checkpoint.restore()
    torch.testing.assert_close(model.weight, torch.ones(2))
    torch.testing.assert_close(model.running_mean, torch.zeros(2))
    assert model.num_batches_tracked.item() == 0


def test_no_finite_loss_cannot_restore_an_old_file(training_setup, tmp_path):
    model, optimizer, batches = training_setup
    path = tmp_path / "old.pt"
    path.write_bytes(b"previous run")
    checkpoint = BestValidationCheckpoint(model, path)
    with pytest.raises(FloatingPointError, match="non-finite validation"):
        fit(
            model, batches, scripted_loss([float("nan"), float("inf")]),
            optimizer, epochs=2, validation_batches=batches,
            on_epoch_end=checkpoint, restore_best=True,
        )
    with pytest.raises(RuntimeError, match="no finite validation"):
        checkpoint.restore()
    assert path.read_bytes() == b"previous run"


def test_plateau_uses_validation_loss_and_records_rates_before_steps(training_setup):
    model, optimizer, batches = training_setup
    scheduler = build_scheduler(
        optimizer, "plateau", epochs=6, plateau_patience=0, factor=0.5, min_lr=0.08
    )
    history = fit(
        model, batches, scripted_loss([2, 1, 1, 2, 3, 4]), optimizer,
        epochs=6, validation_batches=batches, scheduler=scheduler,
        record_lr=True, patience=3,
    )
    assert history["learning_rates"] == [(0.2,), (0.2,), (0.2,), (0.1,), (0.08,)]
    assert scheduler.last_epoch == 5
    assert scheduler.best == 1.0


def test_cosine_without_validation_plots_each_parameter_group(training_setup):
    model, _, batches = training_setup
    optimizer = torch.optim.SGD([
        {"params": [model.weight], "lr": 0.2},
        {"params": [model.bias], "lr": 0.1},
    ])
    scheduler = build_scheduler(optimizer, "cosine", epochs=2)
    history = fit(
        model, batches, nn.CrossEntropyLoss(), optimizer, epochs=2,
        scheduler=scheduler, record_lr=True,
    )
    assert history["learning_rates"] == [(0.2, 0.1), (0.1, 0.05)]
    assert scheduler.get_last_lr() == [0, 0]
    ax = plot_learning_rates(history, label="model")
    try:
        labels = [line.get_label() for line in ax.lines]
        assert labels == ["model group 1", "model group 2"]
        assert list(ax.lines[0].get_xdata()) == [1, 2]
        assert list(ax.lines[1].get_ydata()) == [0.1, 0.05]
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("option", ["patience", "restore_best", "plateau"])
def test_validation_required_before_weight_updates(training_setup, option):
    model, optimizer, batches = training_setup
    options = {
        "patience": {"patience": 1},
        "restore_best": {"restore_best": True},
        "plateau": {"scheduler": build_scheduler(optimizer, "plateau", epochs=1)},
    }
    with pytest.raises(ValueError, match="requires validation"):
        fit(model, batches, nn.CrossEntropyLoss(), optimizer, **options[option])
    assert torch.count_nonzero(model.weight) == 0


@pytest.mark.parametrize("options", [
    {"patience": 0}, {"patience": -1}, {"patience": 1.5},
    {"min_delta": -0.1}, {"min_delta": float("nan")}, {"min_delta": float("inf")},
])
def test_invalid_stopping_configuration(training_setup, options):
    model, optimizer, batches = training_setup
    with pytest.raises(ValueError, match="patience|min_delta"):
        fit(model, batches, nn.CrossEntropyLoss(), optimizer,
            validation_batches=batches, **options)


def test_scheduler_configuration(training_setup):
    model, optimizer, batches = training_setup
    assert build_scheduler(optimizer, None, epochs=1) is None
    with pytest.raises(ValueError, match="schedule"):
        build_scheduler(optimizer, "unknown", epochs=1)
    other = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="training optimizer"):
        fit(model, batches, nn.CrossEntropyLoss(), optimizer,
            scheduler=build_scheduler(other, "cosine", epochs=1))
    with pytest.raises(ValueError, match="min mode"):
        fit(model, batches, nn.CrossEntropyLoss(), optimizer,
            scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max"))


@pytest.mark.parametrize(
    "schedule,settings",
    [
        ("plateau", {"plateau_patience": -1}),
        ("plateau", {"factor": 1.0}),
        ("cosine", {"epochs": 0}),
        ("cosine", {"min_lr": -0.01}),
    ],
)
def test_invalid_scheduler_settings(training_setup, schedule, settings):
    _, optimizer, _ = training_setup
    with pytest.raises(ValueError):
        build_scheduler(optimizer, schedule, **{"epochs": 2, **settings})


def test_fit_restores_disk_checkpoint_with_unrecorded_schedule(training_setup, tmp_path):
    model, optimizer, batches = training_setup
    checkpoint = BestValidationCheckpoint(model, tmp_path / "best.pt")
    scheduler = build_scheduler(optimizer, "cosine", epochs=2)
    history = fit(
        model, batches, scripted_loss([0.5, 1.0]), optimizer,
        epochs=2, validation_batches=batches, scheduler=scheduler,
        on_epoch_end=checkpoint, restore_best=True,
    )
    assert set(history) == {"train", "validation"}
    assert scheduler.last_epoch == 2
    assert checkpoint.best_epoch == 1
    saved = torch.load(checkpoint.path, weights_only=True)
    torch.testing.assert_close(model.weight, saved["model_state_dict"]["weight"])
    with pytest.raises(ValueError, match="fresh checkpoint"):
        fit(
            model, batches, nn.CrossEntropyLoss(), optimizer,
            validation_batches=batches, on_epoch_end=checkpoint, restore_best=True,
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("phase", ["training", "validation"])
def test_nonfinite_loss_fails_before_invalid_update(training_setup, phase, bad):
    model, optimizer, batches = training_setup
    scheduler = build_scheduler(optimizer, "cosine", epochs=2)
    before = model.weight.detach().clone()
    callbacks = []

    def criterion(logits, labels):
        current = "training" if torch.is_grad_enabled() else "validation"
        if current == phase:
            return logits.sum() + bad
        return nn.functional.cross_entropy(logits, labels)

    with pytest.raises(FloatingPointError, match=f"{phase} loss .*epoch 1, batch 1"):
        fit(
            model, batches, criterion, optimizer, epochs=2,
            validation_batches=batches, scheduler=scheduler,
            on_epoch_end=lambda *args: callbacks.append(args),
        )
    assert scheduler.last_epoch == 0
    assert not callbacks
    if phase == "training":
        assert torch.equal(model.weight, before)
        assert model.weight.grad is None
