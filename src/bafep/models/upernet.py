"""UPerNet with a ConvNeXt backbone via segmentation-models-pytorch."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch.nn as nn
from torch import Tensor


class UPerNetConvNeXt(nn.Module):
    """UPerNet segmentation head with a ConvNeXt timm encoder.

    Input:  ``(B, in_channels, H, W)``
    Output: ``(B, num_classes, H, W)``  (raw logits)

    Args:
        in_channels:      Number of input spectral / feature channels.
        encoder_name:     timm ConvNeXt variant, e.g. ``"tu-convnext_tiny"``,
                          ``"tu-convnext_small"``, ``"tu-convnext_base"``.
        encoder_weights:  ``"imagenet"`` for ImageNet-pretrained weights,
                          ``None`` to train from scratch.
        num_classes:      Number of output classes.
    """

    def __init__(
        self,
        in_channels: int = 22,
        encoder_name: str = "tu-convnext_tiny",
        encoder_weights: str | None = "imagenet",
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.net = smp.UPerNet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
