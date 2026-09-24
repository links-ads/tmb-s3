"""Minimal UNet backbones for burn-scar segmentation.

:class:`UNet2D`
    Single-frame encoder-decoder.  Input ``(B, C, H, W)``,
    output ``(B, num_classes, H, W)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class _DoubleConv(nn.Sequential):
    """Two 3×3 conv → BN → ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class UNet2D(nn.Module):
    """Minimal UNet-style encoder-decoder for single-frame segmentation.

    Input:  ``(B, in_channels, H, W)``
    Output: ``(B, num_classes, H, W)``  (raw logits)

    Args:
        in_channels: Number of spectral bands.
        base_ch:     Base channel count; doubles at each encoder level.
        depth:       Number of encoder/decoder levels (default 3).
        num_classes: Number of output classes (default 3: unburnt,
                     burnt, cloud).
    """

    def __init__(
        self,
        in_channels: int = 12,
        base_ch: int = 32,
        depth: int = 3,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.depth = depth

        enc_chs = [in_channels] + [base_ch * (2**i) for i in range(depth)]
        self.encoders = nn.ModuleList([_DoubleConv(enc_chs[i], enc_chs[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(enc_chs[-1], enc_chs[-1] * 2)

        dec_chs = [enc_chs[-1] * 2] + [enc_chs[d + 1] for d in range(depth - 1, -1, -1)]
        self.upconvs = nn.ModuleList(
            [nn.ConvTranspose2d(dec_chs[i], dec_chs[i + 1], 2, stride=2) for i in range(depth)]
        )
        self.decoders = nn.ModuleList([_DoubleConv(dec_chs[i + 1] * 2, dec_chs[i + 1]) for i in range(depth)])
        self.head = nn.Conv2d(dec_chs[-1], num_classes, 1)

    def forward(self, x: Tensor) -> Tensor:
        # (B, C, H, W) → (B, num_classes, H, W)
        skip_feats: list[Tensor] = []
        for enc in self.encoders:
            x = enc(x)
            skip_feats.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skip_feats)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = torch.nn.functional.interpolate(
                    x,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            x = torch.cat([x, skip], dim=1)
            x = dec(x)
        return self.head(x)
