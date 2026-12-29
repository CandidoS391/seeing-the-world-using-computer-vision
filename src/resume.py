"""Epoch-boundary training snapshots for local CNN experiments."""

from dataclasses import asdict
from math import isfinite
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Subset

from .training import EpochMetrics, TrainingHistory, save_checkpoint


def _loader_settings(loader) -> dict | None:
    """Identify the batch layout and exact subset order used by the notebooks."""
    if loader is None:
        return None
    if getattr(loader, "persistent_workers", False):
        raise ValueError("resumption requires non-persistent data loader workers")
    dataset = getattr(loader, "dataset", None)
    return {
        "batch_size": getattr(loader, "batch_size", None),
        "workers": getattr(loader, "num_workers", None),
        "drop_last": getattr(loader, "drop_last", None),
        "sampler": type(getattr(loader, "sampler", None)).__name__,
        "size": len(dataset) if dataset is not None else None,
        "indices": (
            list(map(int, dataset.indices)) if isinstance(dataset, Subset) else None
        ),
    }


def _rng_state(generators: dict, cuda: bool) -> dict:
    """Keep NumPy's MT19937 keys as plain data for weights-only loading."""
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if cuda else [],
        "generators": {name: gen.get_state() for name, gen in generators.items()},
    }


def _restore_rng(state: dict, generators: dict) -> None:
    """Restore streams last, after model construction and state loading."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])


def _validate_weights(weights: dict, expected: dict) -> None:
    """Check names, tensor shapes and dtypes before touching the live model."""
    if weights.keys() != expected.keys() or any(
        weights[k].shape != tensor.shape or weights[k].dtype != tensor.dtype
        for k, tensor in expected.items()
    ):
        raise ValueError("incompatible model weights")


def _validate_optimizer(saved: dict, optimizer) -> None:
    """Check group order and per-parameter buffers used by Adam and SGD."""
    groups = saved["param_groups"]
    current = optimizer.state_dict()["param_groups"]
    if [g["params"] for g in groups] != [g["params"] for g in current]:
        raise ValueError("incompatible optimizer parameter groups")
    for group, live in zip(groups, optimizer.param_groups):
        if group.keys() != live.keys():
            raise ValueError("incompatible optimizer settings")
        for index, parameter in zip(group["params"], live["params"]):
            buffers = saved["state"].get(index, {})
            for name in ("momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in buffers and buffers[name].shape != parameter.shape:
                    raise ValueError("incompatible optimizer buffer")


class TrainingSnapshot:
    """Keep latest.pt independent of best-model selection and final evaluation."""

    def __init__(
        self, path: Path, config: dict, model, optimizer, scheduler,
        checkpoint, train, validation, settings: dict,
    ) -> None:
        self.path = path
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.checkpoint = checkpoint
        self.cuda = next(model.parameters()).is_cuda
        self.generators = {}
        for split, loader in (("train", train), ("validation", validation)):
            sampler = getattr(loader, "sampler", None)
            for key, source in (("loader", loader), ("sampler", sampler)):
                generator = getattr(source, "generator", None)
                if generator is not None:
                    self.generators[f"{split}_{key}"] = generator

        # Optimizer states are matched by position, even for equal-shaped layers.
        names = {id(p): name for name, p in model.named_parameters()}
        self.signature = {
            "config": config,
            "settings": settings,
            "train": _loader_settings(train),
            "validation": _loader_settings(validation),
            "selection": checkpoint is not None,
            "disk_best": checkpoint is not None and checkpoint.path is not None,
            "parameter_groups": [
                [names[id(p)] for p in group["params"]]
                for group in optimizer.param_groups
            ],
            "trainable": [n for n, p in model.named_parameters() if p.requires_grad],
        }

    def save(
        self, history: TrainingHistory, reference_loss: float, stale_epochs: int,
        seconds: float,
    ) -> None:
        """Commit post-scheduler state before publishing the corresponding CSV."""
        records = {
            key: values if key == "learning_rates" else [asdict(m) for m in values]
            for key, values in history.items()
        }
        save_checkpoint(self.path, {
            "version": 1,
            "signature": self.signature,
            "completed_epochs": len(history["train"]),
            "history": records,
            "training_seconds": seconds,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "early_stopping": {
                "reference_loss": reference_loss, "stale_epochs": stale_epochs,
            },
            "best": self.checkpoint.snapshot() if self.checkpoint is not None else None,
            "rng": _rng_state(self.generators, self.cuda),
        })

    def _validate(self, state: dict, epochs: int) -> None:
        """Reject incompatible runs before loading parameters or writing outputs."""
        if state.get("version") != 1 or state.get("signature") != self.signature:
            raise ValueError("incompatible training checkpoint or run settings")
        count = state["completed_epochs"]
        records = state["history"]
        keys = {"train"}
        if self.signature["validation"] is not None:
            keys.add("validation")
        if self.signature["settings"]["record_lr"]:
            keys.add("learning_rates")
        if (
            type(count) is not int or not 1 <= count <= epochs or records.keys() != keys
            or any(len(rows) != count for rows in records.values())
            or any(len(row) != len(self.optimizer.param_groups)
                   for row in records.get("learning_rates", []))
        ):
            raise ValueError("incompatible checkpoint history or epoch budget")
        expected = self.model.state_dict()
        _validate_weights(state["model_state_dict"], expected)
        _validate_optimizer(state["optimizer_state_dict"], self.optimizer)
        schedule = state["scheduler_state_dict"]
        if (schedule is None) != (self.scheduler is None):
            raise ValueError("incompatible scheduler state")
        if schedule is not None:
            if schedule.keys() != self.scheduler.state_dict().keys():
                raise ValueError("incompatible scheduler state")
        best = state["best"]
        if best is not None and self.checkpoint is None:
            raise ValueError("unexpected best checkpoint")
        if self.checkpoint is not None:
            losses = [(m["loss"], i) for i, m in enumerate(records["validation"], 1)
                      if isfinite(m["loss"])]
            selected = (best["validation_loss"], best["epoch"]) if best else None
            if selected != min(losses, default=None):
                raise ValueError("inconsistent best checkpoint")
            if best:
                _validate_weights(best["model_state_dict"], expected)
        rng = state["rng"]
        if rng["generators"].keys() != self.generators.keys() or len(rng["cuda"]) != (
            torch.cuda.device_count() if self.cuda else 0
        ):
            raise ValueError("incompatible random number generators")
        stopping = state["early_stopping"]
        reference = stopping["reference_loss"]
        if (
            not 0 <= stopping["stale_epochs"] <= count
            or not (isfinite(reference) or reference == float("inf"))
            or not isfinite(state["training_seconds"]) or state["training_seconds"] < 0
        ):
            raise ValueError("invalid training progress")
        # Probe disposable streams so malformed states fail before restoration.
        random.Random().setstate(rng["python"])
        np.random.RandomState(0).set_state(rng["numpy"])
        torch.Generator().set_state(rng["torch"])
        for name, generator in self.generators.items():
            torch.Generator(device=generator.device).set_state(rng["generators"][name])

    def load(self, epochs: int) -> tuple[TrainingHistory, float, int, float]:
        """Restore the last committed epoch without consuming a loader iterator."""
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        try:
            self._validate(state, epochs)
            history = {
                key: (rows if key == "learning_rates" else
                      [EpochMetrics(**m) for m in rows])
                for key, rows in state["history"].items()
            }
        except (KeyError, TypeError, AttributeError, RuntimeError) as error:
            raise ValueError("incompatible or incomplete training checkpoint") from error
        self.model.load_state_dict(state["model_state_dict"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        _restore_rng(state["rng"], self.generators)
        if state["best"] is not None:
            self.checkpoint.load_snapshot(state["best"])
        stopping = state["early_stopping"]
        return (
            history, stopping["reference_loss"], stopping["stale_epochs"],
            state["training_seconds"],
        )
