"""Local experiment records for the CNN training notebooks."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
import json
from math import isfinite
import os
from pathlib import Path
import platform
import re
import subprocess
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


def resolve_seeds(config: dict) -> dict:
    """Expand the legacy shared seed, allowing each stream to override it."""
    return {
        key: config[key] if key in config else config["seed"]
        for key in ("split_seed", "model_seed", "training_seed")
    }


def tensor_split_hash(dataset: torch.utils.data.TensorDataset) -> str:
    """Hash a small materialized split's ordered tensors, including the labels."""
    digest = sha256()
    for tensor in dataset.tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{array.dtype}:{array.shape}:".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _provenance() -> dict:
    """Collect source and package information even outside a Git checkout."""
    root = Path(__file__).resolve().parents[1]
    git = {"commit": None, "working_tree": "unknown"}
    def query(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=root, check=True,
            capture_output=True, timeout=5,
        ).stdout.strip()

    if (root / ".git").exists():
        try:
            git["commit"] = query("rev-parse", "--verify", "HEAD").decode("ascii")
            status = query("status", "--porcelain", "--untracked-files=normal")
            git["working_tree"] = "dirty" if status else "clean"
        except (OSError, subprocess.SubprocessError):
            pass

    dependencies = {}
    for package in (
        "torch", "torchvision", "numpy", "pandas", "matplotlib",
        "scikit-learn", "Pillow", "pytest", "ipykernel",
    ):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    return {"git": git, "dependencies": dependencies}


def cifar10_metadata(
    splits: CIFAR10Splits, seed: int, *, training_seed: int | None = None
) -> dict:
    """Record ordered subsets. The legacy seed argument is the split seed."""
    if training_seed is None:
        training_seed = seed
    subsets = {"train": splits.train, "validation": splits.validation}
    return {
        "name": "CIFAR-10",
        "partition": "train",
        "split": "stratified",
        "split_seed": seed,
        "train_loader_seed": training_seed,
        "validation_loader_seed": training_seed + 1,
        "split_hashes": {
            name: sha256(np.asarray(subset.indices, dtype="<i8").tobytes()).hexdigest()
            for name, subset in subsets.items()
        },
        "train_size": len(splits.train),
        "validation_size": len(splits.validation),
        "classes": splits.classes,
        "rgb_mean": splits.mean,
        "rgb_std": splits.std,
        "train_transform": repr(splits.train.dataset.transform),
        "validation_transform": repr(splits.validation.dataset.transform),
    }


def _compatible_config(original: dict, current: dict) -> bool:
    """Compare training inputs without requiring fields absent in older runs."""
    def comparable(record):
        fields = record.copy()
        fields.pop("provenance", None)
        config = fields["hyperparameters"].copy()
        if "seed" in config:
            config.update(resolve_seeds(config))
            del config["seed"]
        fields["hyperparameters"] = config
        if "split_hashes" not in original["dataset"]:
            fields["dataset"] = fields["dataset"].copy()
            fields["dataset"].pop("split_hashes", None)
        return fields

    return comparable(original) == comparable(current)


def _is_finalized(path: Path, run_id: str) -> bool:
    """Recognize a complete summary, allowing recovery from legacy partial writes."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(record, dict) or record.get("run_id", run_id) != run_id:
        raise ValueError("unexpected experiment summary")
    return {"run_id", "finished_at", "completed_epochs", "metrics"} <= record.keys()


def _publish_summary(path: Path, encoded: str) -> None:
    """Publish a complete file atomically without replacing an existing summary."""
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(temporary.name)
    try:
        with temporary:
            temporary.write(encoded.encode("utf-8"))
            temporary.flush()
            os.fsync(temporary.fileno())
        # A hard link exposes the complete file at once, with exclusive creation.
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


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
        self._summary = self.directory / "summary.json"
        weights_dir = self.directory
        if checkpoint_dir is not None:
            weights_dir = Path(checkpoint_dir).expanduser() / self.run_id
        self.checkpoint_path = weights_dir / "best.pt"
        self.latest_path = weights_dir / "latest.pt"
        config_path = self.directory / "config.json"
        if self.resuming:
            if _is_finalized(self._summary, self.run_id):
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
        if not self.resuming:
            record["provenance"] = _provenance()
        encoded = _encode(record)
        self._config = json.loads(encoded)
        if self.resuming:
            if not _compatible_config(original, self._config):
                raise ValueError("incompatible experiment configuration")
            # Keep the exact signature embedded in latest.pt, including old schemas.
            self._config = original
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
        if self._fit_started or _is_finalized(self._summary, self.run_id):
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
        if not self._fit_started or _is_finalized(self._summary, self.run_id):
            raise RuntimeError("history updates require an active fit")
        if self.resuming and not self._history_saved and self._summary.exists():
            # Only quarantine an incomplete legacy file after latest.pt validates.
            archive = self.directory / f"summary.incomplete-{uuid4().hex}.json"
            self._summary.rename(archive)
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
        if self._summary.exists():
            raise FileExistsError(self._summary)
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
            self._history_saved = True
        _publish_summary(self._summary, encoded)
