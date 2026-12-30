"""Class-specific Grad-CAM visualizations for the project's CNNs."""

from collections.abc import Sequence
from math import isfinite
from pathlib import Path

import torch
from matplotlib import colormaps
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Subset

from .data_loader import prepare_cifar10_splits
from .model import BaselineCNN, ImprovedCNN, ResidualCNN
from .preprocessing import build_transforms


_ARCHITECTURES = {
    "BaselineCNN": BaselineCNN,
    "ImprovedCNN": ImprovedCNN,
    "ResidualCNN": ResidualCNN,
}


def load_grad_cam_checkpoint(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict]:
    """Load a CIFAR-10 selection or recovery checkpoint and its preprocessing data.

    Return an evaluation-mode model and metadata including the actual epoch.
    Recovery files use the last completed epoch, even if an earlier one was best.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "signature" in saved:
        record = saved["signature"]["config"]
        config = record["hyperparameters"]
        dataset = record["dataset"]
        metadata = {
            "architecture": record["architecture"],
            "model_options": config.get("model_options", {}),
            "mode": config.get("mode", "unknown"),
            "config": config,
            "classes": dataset.get("classes"),
            "rgb_mean": dataset.get("rgb_mean"),
            "rgb_std": dataset.get("rgb_std"),
            "epoch": saved["completed_epochs"],
        }
    else:
        metadata = dict(saved.get("metadata") or {})
        # Early baseline checkpoints predate architecture metadata.
        metadata.setdefault("architecture", "BaselineCNN")
        metadata["epoch"] = saved.get("epoch")

    architecture = metadata["architecture"]
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"unsupported architecture: {architecture}")
    if not all(metadata.get(key) for key in ("classes", "rgb_mean", "rgb_std")):
        raise ValueError("checkpoint requires class names and RGB normalization")
    mean, std = metadata["rgb_mean"], metadata["rgb_std"]
    if (
        len(mean) != 3 or len(std) != 3
        or not all(map(isfinite, (*mean, *std))) or min(std) <= 0
    ):
        raise ValueError("invalid RGB normalization in checkpoint")

    model = _ARCHITECTURES[architecture](
        in_channels=3, num_classes=len(metadata["classes"]),
        **metadata.get("model_options", {}),
    )
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval(), metadata


def _resolve_layer(model: nn.Module, target: str | nn.Conv2d | None) -> nn.Conv2d:
    """Choose a convolution on the main feature path by default."""
    if target is None:
        # The residual model also has a late 1×1 shortcut projection.
        layers = [
            layer for name, layer in model.named_modules()
            if isinstance(layer, nn.Conv2d) and "shortcut" not in name.split(".")
        ]
        if not layers:
            raise ValueError("model has no main-path convolution")
        return layers[-1]
    if isinstance(target, str):
        target = dict(model.named_modules()).get(target)
    if not isinstance(target, nn.Conv2d) or target not in model.modules():
        raise ValueError("target_layer must identify a convolution in the model")
    return target


@torch.inference_mode(False)
@torch.enable_grad()
def grad_cam(
    model: nn.Module,
    images: Tensor,
    *,
    target_layer: str | nn.Conv2d | None = None,
    target_classes: int | Sequence[int] | Tensor | None = None,
) -> Tensor:
    """Return detached Grad-CAM maps (N, H, W) in [0, 1] for (N, C, H, W) inputs.

    Use model-ready floating point images on the model device. Select a
    convolution by module or dotted name. By default use the final main-path
    convolution and each image's predicted class. An integer targets the same
    logit for every image, or pass one integer per image.
    """
    if images.ndim != 4 or not len(images) or not images.is_floating_point():
        raise ValueError("expected a nonempty floating point (N, C, H, W) batch")
    layer = _resolve_layer(model, target_layer)
    activations = []

    def capture(module, inputs, output):
        activations.append(output)

    modes = [(module, module.training) for module in model.modules()]
    handle = layer.register_forward_hook(capture)
    try:
        model.eval()
        # A fresh leaf also supports frozen weights and inference-mode inputs.
        logits = model(images.detach().clone().requires_grad_(True))
        if len(activations) != 1:
            raise ValueError("target convolution must run exactly once")
        features = activations[0]
        if target_classes is None:
            targets = logits.argmax(dim=1)
        else:
            targets = torch.as_tensor(target_classes, device=logits.device)
            if targets.ndim == 0:
                targets = targets.expand(len(images))
            if targets.shape != (len(images),) or targets.dtype not in (
                torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
            ):
                raise ValueError("expected one integer class per image")
            if (targets < 0).any() or (targets >= logits.shape[1]).any():
                raise ValueError("target class outside the model output range")

        score = logits.gather(1, targets.long()[:, None]).sum()
        gradients, = torch.autograd.grad(score, features)
    finally:
        handle.remove()
        for module, training in modes:
            module.training = training

    # The spatial mean gradient weights each feature channel for this logit.
    weights = gradients.mean(dim=(-2, -1), keepdim=True)
    maps = (weights * features.detach()).sum(dim=1, keepdim=True).relu()
    maps = F.interpolate(maps, images.shape[-2:], mode="bilinear", align_corners=False)
    maps = maps[:, 0] - maps[:, 0].amin(dim=(-2, -1), keepdim=True)
    peak = maps.amax(dim=(-2, -1), keepdim=True)
    return maps / peak.masked_fill(peak == 0, 1)


def overlay_heatmap(image: Tensor, heatmap: Tensor, *, alpha: float = 0.65) -> Tensor:
    """Blend a normalized (H, W) map onto original RGB (3, H, W) pixels in [0, 1].

    Return a CPU tensor in channel-first order. Zero intensity leaves the
    original pixel unchanged. Undo training normalization before calling.
    """
    if image.shape != (3, *heatmap.shape) or heatmap.ndim != 2:
        raise ValueError("expected RGB image and matching spatial heatmap")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    image = image.detach().cpu().float()
    heatmap = heatmap.detach().cpu().float()
    for value in (image, heatmap):
        if not ((value >= 0) & (value <= 1)).all():
            raise ValueError("image and heatmap must be finite and in [0, 1]")
    colors = colormaps["inferno"](heatmap.numpy())[..., :3]
    rgb = torch.from_numpy(colors).float().permute(2, 0, 1)
    return torch.lerp(image, rgb, alpha * heatmap)


def checkpoint_validation(metadata: dict, *, root: str | Path) -> Subset:
    """Rebuild the saved validation view from cached CIFAR-10 training data.

    Recheck the seed-dependent training statistics and class order before
    applying the original checkpoint's normalization to validation images.
    """
    config = metadata.get("config", {})
    required = {"validation_fraction", "train_limit", "validation_limit"}
    split_seed = config.get("split_seed", config.get("seed"))
    if split_seed is None or not required.issubset(config):
        raise ValueError("checkpoint lacks the original split configuration")
    splits = prepare_cifar10_splits(
        root=root, download=False, seed=split_seed,
        validation_fraction=config["validation_fraction"],
        train_samples_per_class=config["train_limit"],
        validation_samples_per_class=config["validation_limit"],
    )
    mean, std = metadata["rgb_mean"], metadata["rgb_std"]
    if tuple(metadata["classes"]) != splits.classes:
        raise ValueError("checkpoint and dataset class orders differ")
    for actual, saved in ((splits.mean, mean), (splits.std, std)):
        if not torch.allclose(torch.tensor(actual), torch.tensor(saved)):
            raise ValueError("checkpoint statistics do not match the training subset")
    _, transform = build_transforms((32, 32), mean=mean, std=std)
    splits.validation.dataset.transform = transform
    return splits.validation
