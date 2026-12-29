"""Local experiment records for the CNN training notebooks."""

import csv
from datetime import datetime, timezone
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import platform
import re
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from .data_loader import CIFAR10Splits
from .evaluation import count_trainable_parameters
from .resume import TrainingSnapshot
from .training import BestValidationCheckpoint, TrainingHistory


def cifar10_metadata(splits: CIFAR10Splits, seed: int) -> dict:
    """Describe the actual training and validation subsets without copying pixels."""
    return {
        "name": "CIFAR-10",
        "partition": "train",
        "split": "stratified",
        "split_seed": seed,
        "train_loader_seed": seed,
        "validation_loader_seed": seed + 1,
        "train_size": len(splits.train),
        "validation_size": len(splits.validation),
        "classes": splits.classes,
        "rgb_mean": splits.mean,
        "rgb_std": splits.std,
        "train_transform": repr(splits.train.dataset.transform),
        "validation_transform": repr(splits.validation.dataset.transform),
    }


def _json_value(value):
    """Convert paths and numeric values returned by the evaluation utilities."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"unsupported experiment value: {type(value).__name__}")


def _encode(record: dict) -> str:
    """Serialize before opening a file so invalid input leaves no partial JSON."""
    return json.dumps(record, default=_json_value, allow_nan=False, indent=2) + "\n"


def _scheduler_settings(scheduler) -> dict | None:
    """Capture schedule parameters without optimizer state or runtime counters."""
    if scheduler is None:
        return None
    if isinstance(scheduler, ReduceLROnPlateau):
        keys = (
            "mode", "factor", "patience", "threshold", "threshold_mode",
            "cooldown", "min_lrs", "eps",
        )
    elif isinstance(scheduler, CosineAnnealingLR):
        keys = ("T_max", "eta_min")
    else:
        raise TypeError("expected ReduceLROnPlateau or CosineAnnealingLR")
    return {
        "name": type(scheduler).__name__,
        **{key: getattr(scheduler, key) for key in keys},
    }


def _history_csv(history: TrainingHistory) -> str:
    """Write completed epochs with one rate column per recorded optimizer group."""
    train = history["train"]
    validation = history.get("validation")
    rates = history.get("learning_rates")
    if not train or any(len(values) != len(train) for values in history.values()):
        raise ValueError("history must contain matching, nonempty epoch sequences")
    groups = len(rates[0]) if rates else 0
    if rates and any(len(row) != groups for row in rates):
        raise ValueError("learning rate group count changed across epochs")

    columns = ["epoch", "train_loss", "train_accuracy"]
    if validation is not None:
        columns.extend(["validation_loss", "validation_accuracy"])
    columns.extend(f"lr_group_{i + 1}" for i in range(groups))
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    for i, metrics in enumerate(train):
        row = [i + 1, metrics.loss, metrics.accuracy]
        if validation is not None:
            row.extend([validation[i].loss, validation[i].accuracy])
        if rates:
            row.extend(rates[i])
        writer.writerow(row)
    return stream.getvalue()


class ExperimentLogger:
    """Create one directory per fit and snapshot initial settings before training.

    Supply the same config used by fit, including seed, patience and min_delta.
    By default, use checkpoint_path for the optional best weights in this run.
    A separate checkpoint_dir also gets a unique subdirectory. Set resumable
    for epoch recovery and supply resume_id to reopen an unfinished run.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        model: nn.Module,
        optimizer: Optimizer,
        config: dict,
        dataset: dict,
        scheduler: ReduceLROnPlateau | CosineAnnealingLR | None = None,
        checkpoint_dir: str | Path | None = None,
        resumable: bool = False,
        resume_id: str | None = None,
    ) -> None:
        started = datetime.now(timezone.utc)
        self.resuming = resume_id is not None
        self.resumable = resumable or self.resuming
        self.previous_seconds = 0.0
        self._fit_started = False
        self._history_saved = False
        self._components = (model, optimizer, scheduler)
        if resume_id is not None and not re.fullmatch(
            r"cnn-run-\d{8}T\d{6}Z-[0-9a-f]{32}", resume_id
        ):
            raise ValueError("invalid resume_id")
        self.run_id = resume_id or f"cnn-run-{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
        self.directory = Path(output_dir).expanduser() / self.run_id
        weights_dir = self.directory
        if checkpoint_dir is not None:
            weights_dir = Path(checkpoint_dir).expanduser() / self.run_id
        self.checkpoint_path = weights_dir / "best.pt"
        self.latest_path = weights_dir / "latest.pt"
        config_path = self.directory / "config.json"
        if self.resuming:
            if (self.directory / "summary.json").exists():
                raise FileExistsError("cannot resume a finalized experiment")
            if not self.latest_path.is_file():
                raise FileNotFoundError(self.latest_path)
            original = json.loads(config_path.read_text(encoding="utf-8"))
            started = datetime.fromisoformat(original["started_at"])

        device = next(model.parameters()).device
        groups = [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ]
        self.architecture = type(model).__name__
        self.trainable_parameters = count_trainable_parameters(model)
        record = {
            "run_id": self.run_id,
            "started_at": started.isoformat(),
            "resumable": self.resumable,
            "architecture": self.architecture,
            "model_structure": repr(model),
            "trainable_parameters": self.trainable_parameters,
            "hyperparameters": config,
            "dataset": dataset,
            "optimizer": {"name": type(optimizer).__name__, "param_groups": groups},
            "scheduler": _scheduler_settings(scheduler),
            "early_stopping": {
                "patience": config.get("patience"),
                "min_delta": config.get("min_delta", 0.0),
            },
            "environment": {
                "python": platform.python_version(),
                "pytorch": torch.__version__,
                "device": str(device),
                "device_name": (
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda" else platform.machine()
                ),
            },
        }
        encoded = _encode(record)
        self._config = json.loads(encoded)
        if self.resuming:
            if original != self._config:
                raise ValueError("incompatible experiment configuration")
            return
        self.directory.mkdir(parents=True, exist_ok=False)
        if weights_dir != self.directory:
            weights_dir.mkdir(parents=True, exist_ok=False)
        with (self.directory / "config.json").open("x", encoding="utf-8") as stream:
            stream.write(encoded)

    def begin_fit(
        self, model, optimizer, scheduler, checkpoint, train, validation, **settings
    ) -> TrainingSnapshot | None:
        """Bind one fit to this run and its configured training components."""
        if self._fit_started or (self.directory / "summary.json").exists():
            raise FileExistsError("use a fresh logger for each fit")
        if self._components != (model, optimizer, scheduler):
            raise ValueError("fit must use the configured model, optimizer and scheduler")
        if checkpoint is not None and checkpoint.path not in (None, self.checkpoint_path):
            raise ValueError("use this experiment's checkpoint_path")
        self._fit_started = True
        if not self.resumable:
            return None
        return TrainingSnapshot(
            self.latest_path, self._config, model, optimizer, scheduler,
            checkpoint, train, validation, settings,
        )

    def persist_history(self, history: TrainingHistory) -> None:
        """Atomically replace this active run's CSV with the complete epoch sequence."""
        if not self._fit_started or (self.directory / "summary.json").exists():
            raise RuntimeError("history updates require an active fit")
        content = _history_csv(history)
        with NamedTemporaryFile(dir=self.directory, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            path.write_bytes(content.encode("utf-8"))
            path.replace(self.directory / "history.csv")
        finally:
            path.unlink(missing_ok=True)
        self._history_saved = True

    def finish(
        self,
        history: TrainingHistory,
        metrics: dict,
        *,
        training_seconds: float,
        checkpoint: BestValidationCheckpoint | None = None,
        restored_best: bool = False,
        evaluation_split: str = "validation",
    ) -> None:
        """Export fit history and evaluate() results once, excluding image samples.

        Pass restored_best=True only after restoring the tracked checkpoint.
        Otherwise the scores describe the final epoch, even if a better file exists.
        """
        if not isfinite(training_seconds) or training_seconds < 0:
            raise ValueError("training_seconds must be finite and nonnegative")
        completed = len(history["train"])
        best = None
        if checkpoint is not None and checkpoint.best_epoch is not None:
            if not 1 <= checkpoint.best_epoch <= completed:
                raise ValueError("checkpoint epoch is outside this history")
            best = {
                "epoch": checkpoint.best_epoch,
                "validation_loss": checkpoint.best_loss,
                "path": checkpoint.path,
            }
        if restored_best and best is None:
            raise ValueError("restoration requires a selected checkpoint")
        selected = best["epoch"] if restored_best else completed
        summary = {
            "run_id": self.run_id,
            "architecture": self.architecture,
            "trainable_parameters": self.trainable_parameters,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "training_seconds": training_seconds,
            "completed_epochs": completed,
            "selected_epoch": selected,
            "best_checkpoint": best,
            "selected_checkpoint": best if restored_best else None,
            "evaluation_split": evaluation_split,
            "metrics": {k: v for k, v in metrics.items() if k != "misclassified"},
        }
        if history.get("validation") and len(history["validation"]) == completed:
            loss = history["validation"][selected - 1].loss
            summary["validation_loss"] = loss if isfinite(loss) else None
        encoded = _encode(summary)
        path = self.directory / "history.csv"
        content = _history_csv(history).encode("utf-8")
        if self._history_saved:
            if path.read_bytes() != content:
                raise ValueError("history differs from the completed epochs")
        else:
            with path.open("xb") as stream:
                stream.write(content)
        with (self.directory / "summary.json").open("x", encoding="utf-8") as stream:
            stream.write(encoded)
