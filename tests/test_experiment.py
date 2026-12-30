import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import platform

import numpy as np
import pytest
import torch
from torch import nn

from src.evaluation import evaluate
from src.experiment import ExperimentLogger
from src.training import BestValidationCheckpoint, EpochMetrics, build_scheduler, fit


@pytest.fixture
def options(tmp_path):
    model = nn.Linear(2, 2)
    model.bias.requires_grad_(False)
    return {
        "output_dir": tmp_path / "custom" / "logs",
        "model": model,
        "optimizer": torch.optim.Adam(model.parameters(), lr=0.02),
        "config": {"seed": 42, "patience": 3, "min_delta": 0.01},
        "dataset": {"name": "synthetic", "classes": ("a", "b")},
    }


def read_json(run, filename):
    return json.loads((run.directory / filename).read_text(encoding="utf-8"))


def read_history(run):
    with (run.directory / "history.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_config_snapshots_initial_settings_and_environment(options):
    optimizer = options["optimizer"]
    scheduler = build_scheduler(
        optimizer, "plateau", epochs=4, plateau_patience=1, factor=0.3
    )
    run = ExperimentLogger(**options, scheduler=scheduler)
    optimizer.param_groups[0]["lr"] = 0.001
    options["config"]["seed"] = 7
    record = read_json(run, "config.json")

    assert record["run_id"] == run.directory.name == run.run_id
    assert datetime.fromisoformat(record["started_at"]).utcoffset() == timedelta(0)
    assert record["architecture"] == "Linear"
    assert record["trainable_parameters"] == 4
    assert record["hyperparameters"]["seed"] == 42
    assert record["dataset"]["classes"] == ["a", "b"]
    assert record["early_stopping"] == {"patience": 3, "min_delta": 0.01}
    assert record["optimizer"]["name"] == "Adam"
    group = record["optimizer"]["param_groups"][0]
    assert "params" not in group
    assert group["lr"] == 0.02
    assert record["scheduler"]["name"] == "ReduceLROnPlateau"
    assert record["scheduler"]["factor"] == 0.3
    assert record["scheduler"]["patience"] == 1
    assert record["environment"]["device"] == "cpu"
    assert record["environment"]["python"] == platform.python_version()
    assert record["environment"]["pytorch"] == torch.__version__


def test_fit_evaluate_and_export_round_trip(options, tmp_path):
    model, optimizer = options["model"], options["optimizer"]
    scheduler = build_scheduler(optimizer, "cosine", epochs=2)
    run = ExperimentLogger(
        **options, scheduler=scheduler, checkpoint_dir=tmp_path / "weights"
    )
    checkpoint = BestValidationCheckpoint(model, run.checkpoint_path)
    batches = [(torch.eye(2), torch.arange(2))]
    history = fit(
        model, batches, nn.CrossEntropyLoss(), optimizer, epochs=2,
        validation_batches=batches, scheduler=scheduler, record_lr=True,
        on_epoch_end=checkpoint, restore_best=True,
    )
    scores = evaluate(model, batches, labels=[0, 1], collect_errors=True)
    run.finish(
        history, scores, training_seconds=1.25, checkpoint=checkpoint,
        restored_best=True,
    )
    config = read_json(run, "config.json")
    assert config["scheduler"]["T_max"] == 2
    rows = read_history(run)
    assert [int(row["epoch"]) for row in rows] == [1, 2]
    assert [float(row["lr_group_1"]) for row in rows] == [0.02, 0.01]
    for i, row in enumerate(rows):
        for split in ("train", "validation"):
            assert float(row[f"{split}_accuracy"]) == history[split][i].accuracy
            assert float(row[f"{split}_loss"]) == history[split][i].loss

    summary = read_json(run, "summary.json")
    assert summary["run_id"] == run.run_id
    assert datetime.fromisoformat(summary["finished_at"]).utcoffset() == timedelta(0)
    assert summary["training_seconds"] == 1.25
    assert summary["completed_epochs"] == 2
    assert summary["selected_epoch"] == checkpoint.best_epoch
    assert summary["validation_loss"] == checkpoint.best_loss
    assert Path(summary["selected_checkpoint"]["path"]) == run.checkpoint_path
    assert run.checkpoint_path.parent == tmp_path / "weights" / run.run_id
    assert run.checkpoint_path.is_file()
    assert summary["evaluation_split"] == "validation"
    assert summary["metrics"]["confusion_matrix"] == scores["confusion_matrix"].tolist()
    assert summary["metrics"]["per_class"]["0"] == scores["per_class"][0]
    assert "misclassified" not in summary["metrics"]
    assert "misclassified" in scores


@pytest.mark.parametrize("restore", [False, True])
def test_best_and_evaluated_epochs_are_distinct(options, restore):
    run = ExperimentLogger(**options)
    checkpoint = BestValidationCheckpoint(options["model"])
    records = [EpochMetrics(0.25, 0.9), EpochMetrics(0.5, 0.8)]
    checkpoint(1, records[0], records[0])
    if restore:
        checkpoint.restore()
    run.finish(
        {"train": records, "validation": records},
        {"accuracy": np.float32(0.5)}, training_seconds=0,
        checkpoint=checkpoint, restored_best=restore,
    )
    summary = read_json(run, "summary.json")
    assert summary["best_checkpoint"]["path"] is None
    assert summary["best_checkpoint"]["epoch"] == 1
    assert summary["selected_epoch"] == (1 if restore else 2)
    assert summary["validation_loss"] == (0.25 if restore else 0.5)
    assert (summary["selected_checkpoint"] is not None) == restore
    assert "lr_group_1" not in read_history(run)[0]


def test_identical_runs_and_repeat_export_never_overwrite(options):
    first = ExperimentLogger(**options)
    second = ExperimentLogger(**options)
    assert first.directory != second.directory
    assert first.checkpoint_path != second.checkpoint_path
    assert read_json(second, "config.json")["scheduler"] is None
    history = {"train": [EpochMetrics(0.5, 1.0)], "learning_rates": [(0.1, 0.2)]}
    first.finish(history, {"accuracy": 1.0}, training_seconds=1)
    with pytest.raises(FileExistsError):
        first.finish({"train": [EpochMetrics(3, 0)]}, {}, training_seconds=2)
    assert read_json(first, "summary.json")["metrics"]["accuracy"] == 1.0
    assert read_history(first) == [{
        "epoch": "1", "train_loss": "0.5", "train_accuracy": "1.0",
        "lr_group_1": "0.1", "lr_group_2": "0.2",
    }]


@pytest.mark.parametrize("history", [
    {"train": []},
    {"train": [EpochMetrics(1, 0)], "validation": []},
    {"train": [EpochMetrics(1, 0)], "learning_rates": []},
    {"train": [EpochMetrics(1, 0)] * 2, "learning_rates": [(0.1,), (0.1, 0.2)]},
])
def test_malformed_history_leaves_no_completed_record(options, history):
    run = ExperimentLogger(**options)
    with pytest.raises(ValueError):
        run.finish(history, {}, training_seconds=1)
    assert {p.name for p in run.directory.iterdir()} == {"config.json"}


def test_invalid_summary_can_be_corrected_before_export(options):
    run = ExperimentLogger(**options)
    history = {"train": [EpochMetrics(1, 0)]}
    with pytest.raises(ValueError, match="checkpoint"):
        run.finish(history, {}, training_seconds=1, restored_best=True)
    with pytest.raises(ValueError, match="training_seconds"):
        run.finish(history, {}, training_seconds=-1)
    with pytest.raises(ValueError):
        run.finish(history, {"accuracy": float("nan")}, training_seconds=1)
    run.finish(history, {"accuracy": 1.0}, training_seconds=1)
    assert read_json(run, "summary.json")["selected_checkpoint"] is None


@pytest.mark.parametrize("status", ["clean", "dirty"])
def test_provenance_reports_versions_and_git_status(options, monkeypatch, tmp_path, status):
    import subprocess

    (tmp_path / ".git").mkdir()
    monkeypatch.setattr("src.experiment.__file__", str(tmp_path / "src/experiment.py"))

    def fake_git(args, **kwargs):
        assert kwargs["cwd"] == tmp_path
        output = b"?? untracked.txt\n" if status == "dirty" else b""
        if "rev-parse" in args:
            output = b"a" * 40
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", fake_git)
    run = ExperimentLogger(**options)
    info = read_json(run, "config.json")["provenance"]
    assert info["git"] == {"commit": "a" * 40, "working_tree": status}
    assert info["dependencies"]["numpy"] == np.__version__
    assert info["dependencies"]["torchvision"]
    assert "untracked.txt" not in str(info)


def test_provenance_without_git_or_optional_package(options, monkeypatch):
    from src import experiment

    def missing_git(*args, **kwargs):
        raise FileNotFoundError

    def missing_package(name):
        raise experiment.PackageNotFoundError(name)

    monkeypatch.setattr(experiment.subprocess, "run", missing_git)
    monkeypatch.setattr(experiment, "version", missing_package)
    run = ExperimentLogger(**options)
    info = read_json(run, "config.json")["provenance"]
    assert info["git"] == {"commit": None, "working_tree": "unknown"}
    assert info["dependencies"]["ipykernel"] is None


def test_publication_failure_is_retryable_and_leaves_no_partial_summary(
    options, monkeypatch
):
    run = ExperimentLogger(**options)
    history = {"train": [EpochMetrics(0.5, 1.0)]}

    def interrupt(staged, destination):
        assert not destination.exists()
        assert json.loads(staged.read_text())["run_id"] == run.run_id
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr("src.experiment.os.link", interrupt)
        with pytest.raises(InterruptedError):
            run.finish(history, {}, training_seconds=1)
    assert {p.name for p in run.directory.iterdir()} == {"config.json", "history.csv"}
    run.finish(history, {}, training_seconds=1)
    assert read_json(run, "summary.json")["completed_epochs"] == 1
