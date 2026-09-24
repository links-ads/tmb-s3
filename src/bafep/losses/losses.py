"""Loss functions for the weakly supervised burn-scar segmentation pipeline.

:class:`WeightedCELoss`
    Multiclass cross-entropy with per-pixel weights and an ignore index.

:class:`WeightedBCELoss`
    Binary cross-entropy with per-pixel weights and an ignore index.

:class:`TemporalConsistencyLoss`
    Soft penalty for the ``"2d_loss"`` mode that penalises non-monotonic
    fire predictions across consecutive frames.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX: int = 255


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with per-pixel weights and an ignore index.

    Args:
        ignore_index: Pixels with this target value are excluded from the loss.
    """

    def __init__(self, ignore_index: int = IGNORE_INDEX) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: Tensor,  # (B, H, W) or (B, 1, H, W)
        target: Tensor,  # (B, H, W) long  — 0/1 or ignore_index
        weights: Tensor,  # (B, H, W) float — per-pixel loss weight
    ) -> Tensor:
        """Compute weighted BCE.  Returns zero when no valid pixels."""
        if logits.dim() == 4:
            logits = logits.squeeze(1)  # (B, H, W)

        valid = target != self.ignore_index  # (B, H, W) bool
        if not valid.any():
            return logits.sum() * 0.0

        per_pixel = F.binary_cross_entropy_with_logits(
            logits[valid].float(),
            target[valid].float(),
            reduction="none",
        )
        return (per_pixel * weights[valid]).mean()


class TemporalConsistencyLoss(nn.Module):
    """Penalty for non-monotonic fire predictions (``"2d_loss"`` mode).

    Fire scars only grow.  When the model predicts a pixel as burnt at
    time *t* but unburnt at *t+1*, that violates the physical constraint.
    This loss adds a soft penalty proportional to the magnitude of the
    reversal:

    .. math::
        \\mathcal{L}_{\\text{tc}} = \\lambda \\cdot
            \\frac{1}{T-1} \\sum_{t=1}^{T-1}
            \\text{ReLU}(p_t - p_{t+1})

    where :math:`p_t` are burnt-class probabilities.

    Args:
        lambda_tc: Multiplier applied to the temporal penalty.
    """

    def __init__(self, lambda_tc: float = 0.1) -> None:
        super().__init__()
        self.lambda_tc = lambda_tc

    def forward(self, probs: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        """Compute the temporal consistency penalty.

        Args:
            probs:      ``(B, T, H, W)`` burnt-class probabilities.
            valid_mask: Optional ``(B, T)`` bool mask; only consecutive
                        pairs where both frames are valid are penalised.

        Returns:
            Scalar temporal consistency loss.
        """
        if probs.shape[1] < 2:
            return probs.sum() * 0.0

        decrease = F.relu(probs[:, :-1] - probs[:, 1:])  # (B, T-1, H, W)

        if valid_mask is not None:
            pair_valid = valid_mask[:, :-1] & valid_mask[:, 1:]  # (B, T-1)
            pair_valid = pair_valid[:, :, None, None].float()  # (B, T-1, 1, 1)
            decrease = decrease * pair_valid

        return self.lambda_tc * decrease.mean()
