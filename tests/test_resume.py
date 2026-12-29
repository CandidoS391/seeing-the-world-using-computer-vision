"""Exercise interrupted and uninterrupted runs with fresh CPU training objects."""

import csv
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.experiment import ExperimentLogger
from src.training import BestValidationCheckpoint, build_scheduler, fit


class RandomInputs(Dataset):
    """Use all three global RNG streams, as well as the loader's shuffling."""

    def __len__(self):
        return 12

    def __getitem__(self, index):
        features = torch.tensor([index / 12, random.random(), np.random.rand()])
        return features + torch.rand(3), index % 2


def make_run(
    root, resume_id=None, *, schedule="plateau", disk=True, resumable=True,
    seed=42, reverse=False,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(3, 6), nn.BatchNorm1d(6), nn.Dropout(0.4), nn.Linear(6, 2)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = build_scheduler(optimizer, schedule, epochs=6, plateau_patience=0)
    run = ExperimentLogger(
        root, model=model, optimizer=optimizer, scheduler=scheduler,
        config={"seed": seed, "epochs": 6, "patience": 3, "min_delta": 1.0},
        dataset={"name": "random"}, resumable=resumable, resume_id=resume_id,
        checkpoint_dir=root / "weights",
    )
    checkpoint = BestValidationCheckpoint(
        model, run.checkpoint_path if disk else None, metadata={"run_id": run.run_id}
    )
    indices = list(range(12))
    if reverse:
        indices.reverse()
    train = DataLoader(
        Subset(RandomInputs(), indices), batch_size=4, shuffle=True,
        generator=torch.Generator().manual_seed(8),
    )
    validation = DataLoader(
        RandomInputs(), batch_size=4, generator=torch.Generator().manual_seed(9),
    )

    def loss(logits, targets):
        if torch.is_grad_enabled():
            return nn.functional.cross_entropy(logits, targets)
        # Force a validation tie so that best and latest diverge, patience
        # spans the interruption, and plateau reductions happen after epoch 1.
        return logits.new_tensor(0.75)

    return dict(
        experiment=run, model=model, optimizer=optimizer, scheduler=scheduler,
        train_batches=train, validation_batches=validation, loss_fn=loss,
        epochs=6, best_checkpoint=checkpoint, restore_best=True,
        patience=3, min_delta=1.0, record_lr=True,
    )


def read_epochs(run):
    with (run.directory / "history.csv").open(newline="") as stream:
        return [int(row["epoch"]) for row in csv.DictReader(stream)]


def interrupt(options):
    def fail_during_next_epoch(epoch, *_):
        if epoch == 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        fit(**options, on_epoch_end=fail_during_next_epoch)
    run = options["experiment"]
    assert read_epochs(run) == [1, 2]
    assert not (run.directory / "summary.json").exists()
    return run


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def assert_identical(actual, expected):
    """Compare nested scheduler strings, tensors and RNG states exactly."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_identical(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_identical(a, b)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    "schedule,disk", [("plateau", True), ("cosine", False), (None, True)]
)
def test_interrupt_and_resume_exactly_matches_uninterrupted_cpu(tmp_path, schedule, disk):
    original = make_run(tmp_path, schedule=schedule, disk=disk)
    expected_history = fit(**original)
    expected = load(original["experiment"].latest_path)
    interrupted = interrupt(make_run(tmp_path, schedule=schedule, disk=disk))
    latest = load(interrupted.latest_path)
    assert latest["completed_epochs"] == 2
    assert latest["early_stopping"]["stale_epochs"] == 1
    assert latest["best"]["epoch"] == 1
    assert interrupted.checkpoint_path.exists() == disk
    # Simulate a crash between publishing a checkpoint and its companion files.
    (interrupted.directory / "history.csv").write_text("stale\n")
    if disk:
        interrupted.checkpoint_path.write_bytes(b"stale")
    resumed = make_run(tmp_path, interrupted.run_id, schedule=schedule, disk=disk)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    epochs = []
    history = fit(**resumed, on_epoch_end=lambda epoch, *_: epochs.append(epoch))
    run = resumed["experiment"]
    assert run.previous_seconds == latest["training_seconds"] > 0
    assert run.directory == interrupted.directory
    assert epochs == [3, 4]
    assert read_epochs(run) == [1, 2, 3, 4]
    assert history == expected_history
    assert resumed["best_checkpoint"].best_epoch == 1
    actual = load(run.latest_path)
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
                "early_stopping", "rng", "history"):
        assert_identical(actual[key], expected[key])
    torch.testing.assert_close(
        resumed["model"].state_dict(), expected["best"]["model_state_dict"],
        rtol=0, atol=0,
    )
    assert actual["model_state_dict"]["1.num_batches_tracked"].item() == 12
    assert resumed["model"][1].num_batches_tracked.item() == 3
    if disk:
        assert load(run.checkpoint_path)["epoch"] == 1


def test_history_without_resumable_state_and_finalized_protection(tmp_path):
    options = make_run(tmp_path, resumable=False)
    run = interrupt(options)
    assert not run.latest_path.exists()
    with pytest.raises(FileNotFoundError):
        make_run(tmp_path, run.run_id)
    options = make_run(tmp_path)
    history = fit(**options)
    run = options["experiment"]
    # Interrupt after the terminal epoch but before final evaluation.
    resumed = make_run(tmp_path, run.run_id)
    visits = []
    assert fit(**resumed, on_epoch_end=lambda *args: visits.append(args)) == history
    assert not visits
    resumed["experiment"].finish(
        history, {}, training_seconds=1, checkpoint=resumed["best_checkpoint"],
        restored_best=True,
    )
    with pytest.raises(FileExistsError, match="finalized"):
        make_run(tmp_path, run.run_id)


def test_reject_incompatible_or_unrelated_runs_before_updating_files(tmp_path):
    run = interrupt(make_run(tmp_path))
    with pytest.raises(ValueError, match="invalid resume_id"):
        make_run(tmp_path, "../other")
    with pytest.raises(ValueError, match="configuration"):
        make_run(tmp_path, run.run_id, seed=10)
    with pytest.raises(ValueError, match="configuration"):
        make_run(tmp_path, run.run_id, schedule="cosine")
    before = run.checkpoint_path.read_bytes()
    for change in ({"reverse": True}, {"disk": False}):
        with pytest.raises(ValueError, match="incompatible"):
            fit(**make_run(tmp_path, run.run_id, **change))
    other = interrupt(make_run(tmp_path))
    run.latest_path.write_bytes(other.latest_path.read_bytes())
    with pytest.raises(ValueError, match="incompatible"):
        fit(**make_run(tmp_path, run.run_id))
    assert run.checkpoint_path.read_bytes() == before
    assert read_epochs(run) == [1, 2]


@pytest.mark.parametrize("bad_key", ["history", "model", "optimizer", "rng", "version"])
def test_invalid_latest_rejected_before_loading_weights(tmp_path, bad_key):
    run = interrupt(make_run(tmp_path))
    state = load(run.latest_path)
    if bad_key == "history":
        state["history"]["train"].pop()
    elif bad_key == "model":
        state["model_state_dict"]["0.weight"] = torch.zeros(1)
    elif bad_key == "optimizer":
        state["optimizer_state_dict"]["state"][0]["exp_avg"] = torch.zeros(1)
    elif bad_key == "rng":
        del state["rng"]["torch"]
    else:
        state["version"] = 100
    torch.save(state, run.latest_path)
    resumed = make_run(tmp_path, run.run_id)
    before = resumed["model"][0].weight.detach().clone()
    with pytest.raises(ValueError, match="incompatible"):
        fit(**resumed)
    assert torch.equal(resumed["model"][0].weight, before)
    assert read_epochs(run) == [1, 2]


def test_failed_latest_write_preserves_previous_epoch(tmp_path, monkeypatch):
    options = make_run(tmp_path)
    run = options["experiment"]
    original = torch.save

    def simulate_disk_failure(state, path):
        if state.get("completed_epochs") == 2:
            path.write_bytes(b"partial")
            raise OSError("disk full")
        original(state, path)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", simulate_disk_failure)
        with pytest.raises(OSError, match="disk full"):
            fit(**options)
    assert load(run.latest_path)["completed_epochs"] == 1
    assert read_epochs(run) == [1]
    assert {p.name for p in run.latest_path.parent.iterdir()} == {"best.pt", "latest.pt"}
    fit(**make_run(tmp_path, run.run_id))
    assert read_epochs(run) == [1, 2, 3, 4]


def test_resume_without_validation_or_scheduler(tmp_path):
    def train(epochs, run_id=None):
        model = nn.Linear(3, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        run = ExperimentLogger(
            tmp_path, model=model, optimizer=optimizer, config={}, dataset={},
            resumable=True, resume_id=run_id,
        )
        history = fit(
            model, [(torch.ones(2, 3), torch.arange(2))], nn.CrossEntropyLoss(),
            optimizer, experiment=run, epochs=epochs,
        )
        return run, history

    run, first = train(1)
    resumed, history = train(2, run.run_id)
    assert set(history) == {"train"}
    assert first["train"] == history["train"][:1]
    assert read_epochs(resumed) == [1, 2]
    assert not resumed.checkpoint_path.exists()
