"""Pseudo-label construction for the Mean Teacher pipeline.

:func:`build_fire_pseudo_target` builds binary fire pseudo-labels for one
timestep, combining teacher confidence-thresholded predictions with the final
fire GT and enforcing the *monotonic growth* constraint (fire scars only expand).

:func:`build_cloud_target` provides direct cloud supervision from cloudmask GT,
independently of the fire head.
"""

from __future__ import annotations

import torch
from torch import Tensor

IGNORE_INDEX: int = 255


def build_fire_pseudo_target(
    teacher_fire_prob: Tensor,  # (B, H, W) sigmoid prob of burnt
    final_gt: Tensor,  # (B, H, W) long: 0=unburnt, 1=burnt, ignore_index=unknown
    is_final_step: Tensor,  # (B,) bool
    conf_threshold: float = 0.9,
    pseudo_weight_scale: float = 0.1,
    gt_weight: float = 1.0,
    ignore_index: int = IGNORE_INDEX,
    apply_mono_constraint: bool = True,
) -> tuple[Tensor, Tensor]:
    """Build a pixel-wise fire target and loss-weight map for one time step.

    Label priority (highest first):

    1. **Fire GT** (final step only): hard fire/unburnt annotations.
    2. **Teacher pseudo-labels**: confident predictions for the remaining
       unannotated pixels.

    **Monotonic growth constraint**: if the teacher predicts *burnt* at an
    intermediate step but the final GT says *unburnt*, the prediction is
    overridden to 0 before any labelling occurs. Controlled by
    ``apply_mono_constraint``; disable early in training before the model
    can reliably distinguish fire size.

    **Spatial anchor constraint** (always active): burnt pseudo-labels are
    only assigned where the final GT has a known anchor. This blocks
    cloud-shadow / water false positives on pixels with no GT reference.

    Args:
        teacher_fire_prob: ``(B, H, W)`` sigmoid probability of burnt.
        final_gt: ``(B, H, W)`` long — fire GT at *t_final*.
            0 = unburnt, 1 = burnt, ``ignore_index`` = unknown.
        is_final_step: ``(B,)`` bool — True for samples whose last valid
            timestep is the current step. Hard GT is applied only for those
            samples; others get pseudo-labels only.
        conf_threshold: Confidence gate. Pixels with prob >= threshold are
            considered confidently burnt; prob <= (1-threshold) unburnt.
        pseudo_weight_scale: Multiplier for pseudo-label pixel weights.
        gt_weight: Loss weight for hard fire GT pixels.
        ignore_index: Target value excluded from the loss.
        apply_mono_constraint: When False, skip the burnt→unburnt override
            (used early in training).

    Returns:
        target:  ``(B, H, W)`` long — class labels or ignore_index.
        weights: ``(B, H, W)`` float32 — per-pixel loss weights.
    """
    b, h, w = teacher_fire_prob.shape
    n_pix = float(h * w)
    device = teacher_fire_prob.device

    teacher_burnt = teacher_fire_prob >= conf_threshold
    teacher_unburnt = teacher_fire_prob <= (1.0 - conf_threshold)
    teacher_confident = teacher_burnt | teacher_unburnt
    teacher_pred = teacher_burnt.long()

    gt_known = final_gt != ignore_index
    gt_unburnt = (final_gt == 0) & gt_known

    # Monotonic growth constraint: burnt predictions where GT is unburnt → 0.
    if apply_mono_constraint:
        teacher_pred = teacher_pred.masked_fill(teacher_burnt & gt_unburnt, 0)

    # Spatial anchor constraint (always active): burnt pseudo-labels only where
    # final GT has a known anchor.
    teacher_pred = teacher_pred.masked_fill((teacher_pred == 1) & ~gt_known, 0)

    target = torch.full((b, h, w), ignore_index, dtype=torch.long, device=device)
    weights = torch.zeros(b, h, w, dtype=torch.float32, device=device)

    final_mask = is_final_step[:, None, None]  # (B, 1, 1)

    # Priority 1: hard GT for samples at their last valid step.
    gt_known_final = gt_known & final_mask
    target[gt_known_final] = final_gt[gt_known_final].long()
    weights[gt_known_final] = gt_weight

    # Priority 2: pseudo-labels for all other confident pixels.
    usable = teacher_confident & ~(gt_known & final_mask)

    n_conf = usable.float().sum(dim=(1, 2), keepdim=True)
    coverage = (n_conf / n_pix).clamp(min=1e-6)
    pseudo_w = (pseudo_weight_scale * coverage).expand(b, h, w)

    target[usable] = teacher_pred[usable]
    weights[usable] = pseudo_w[usable]

    return target, weights


def build_cloud_target(
    cloud_gt: Tensor,  # (B, H, W) long: 0=clear, 1=cloud, 255=nodata
    cloud_gt_weight: float = 1.0,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[Tensor, Tensor]:
    """Build a pixel-wise cloud target and loss-weight map from hard GT.

    Args:
        cloud_gt: ``(B, H, W)`` long cloud mask. 0 = clear, 1 = cloud,
            ``ignore_index`` = nodata / out-of-swath.
        cloud_gt_weight: Loss weight for valid cloud GT pixels.
        ignore_index: Target value excluded from the loss.

    Returns:
        target:  ``(B, H, W)`` long — 0/1 labels or ignore_index.
        weights: ``(B, H, W)`` float32 — per-pixel loss weights.
    """
    valid = cloud_gt != ignore_index
    target = torch.where(valid, cloud_gt.long(), torch.full_like(cloud_gt, ignore_index))
    weights = torch.where(
        valid,
        torch.full_like(cloud_gt, cloud_gt_weight, dtype=torch.float32),
        torch.zeros_like(cloud_gt, dtype=torch.float32),
    )
    return target, weights
