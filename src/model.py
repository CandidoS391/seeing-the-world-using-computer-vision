"""A small convolutional baseline for image classification."""

from torch import Tensor, nn


class BaselineCNN(nn.Module):
    """Map (N, in_channels, H, W) images to (N, num_classes) logits.

    Both spatial dimensions must be at least four pixels. Two max-pooling
    layers downsample the feature maps, then global average pooling produces
    one feature per channel for the linear classifier.
    """

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, images: Tensor) -> Tensor:
        """Return raw logits for a batch of channel-first images."""
        return self.classifier(self.features(images).flatten(1))
