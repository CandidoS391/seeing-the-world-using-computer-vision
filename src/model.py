"""Convolutional classifiers for image classification experiments."""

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


class ImprovedCNN(nn.Module):
    """Map (N, in_channels, H, W) images to (N, num_classes) logits.

    Three pooling stages require H and W of at least eight pixels. Each
    stage learns two sets of features before halving the spatial dimensions.
    Dropout masks pooled features during training.
    """

    def __init__(
        self, in_channels: int, num_classes: int, dropout: float = 0.3
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(in_channels, 16),
            self._block(16, 32),
            self._block(32, 64),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(64, num_classes)

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        """Apply two normalized convolutions and downsample by a factor of two."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Classify the 64 globally averaged features of each image."""
        features = self.features(images).flatten(1)
        return self.classifier(self.dropout(features))
