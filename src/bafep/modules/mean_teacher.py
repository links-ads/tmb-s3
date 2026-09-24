"""Mean Teacher training module for weakly supervised burn-scar segmentation.

Implements a dual-mode :class:`MeanTeacherModule` (PyTorch Lightning) that
supports two architectural approaches selected at construction time via the
``mode`` argument:

``"2d_loss"``
    The student/teacher model processes single frames ``(B, C, H, W)``.
    Temporal context is injected implicitly through a
    :class:`~bafep.losses.TemporalConsistencyLoss` that penalises
    the student when its per-frame predictions violate the fire-growth
    monotonicity constraint.

``"3d_sequence"``
    The student/teacher model ingests the whole sequence ``(B, T, C, H, W)``
    and produces per-frame segmentation maps.  Temporal coherence is handled
    internally by the model; pseudo-labelling and final-GT anchoring are
    still applied to the output sequence at loss time.

In TMB-S3 all models are trained with :class:`~bafep.modules.SupervisedModule`,
which subclasses :class:`MeanTeacherModule` and reuses its forward passes and
sliding-window test-time inference; the teacher / pseudo-label path is unused.
"""

from __future__ import annotations

import copy
import functools
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch import LightningModule
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from bafep.losses import TemporalConsistencyLoss, WeightedBCELoss
from bafep.modules.pseudo_labels import build_cloud_target, build_fire_pseudo_target

_FIRE_CH = 0
_CLOUD_CH = 1


class MeanTeacherModule(LightningModule):
    """Mean Teacher module for weakly supervised burn-scar segmentation.

    The student is trained end-to-end; the teacher is its EMA shadow and
    is never updated by gradient descent.  For each training batch the
    teacher produces pseudo-labels for unlabelled timesteps, anchored by
    the final fire GT mask and the monotonic-growth constraint.

    Cloud masks, when present in the batch (key ``"cloudmask"``,
    shape ``(B, T, H, W)``), are used as hard GT labels at **every
    timestep** — cloud pixels always contribute to the loss with
    ``gt_weight``.

    Args:
        student:             Student model.  Must accept ``(B, C, H, W)``
                             in ``"2d_loss"`` mode, or
                             ``(B, T, C, H, W)`` in ``"3d_sequence"``.
        mode:                ``"2d_loss"`` — per-frame model + temporal
                             loss; ``"3d_sequence"`` — sequence model.
        num_classes:         Number of output classes (default 3:
                             0=unburnt, 1=burnt, 2=cloud).
        conf_threshold:      Confidence gate for pseudo-labels.
        pseudo_weight_scale: Scales pseudo-label pixel weights.
        gt_weight:           Loss weight for hard GT pixels.
        lambda_tc:           Temporal consistency weight (2D mode only).
        ema_alpha:           EMA decay for teacher update.
        lr:                  AdamW learning rate.
        T_max:               ``CosineAnnealingLR`` period in epochs.
        ignore_index:        Pixel value excluded from the loss.
    """

    def __init__(
        self,
        student: nn.Module,
        mode: Literal["2d_loss", "3d_sequence"] = "2d_loss",
        num_classes: int = 2,
        conf_threshold: float = 0.9,
        pseudo_weight_scale: float = 0.1,
        gt_weight: float = 1.0,
        cloud_gt_weight: float = 1.0,
        lambda_cloud: float = 1.0,
        lambda_tc: float = 0.1,
        ema_alpha: float = 0.999,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        T_max: int = 100,
        ignore_index: int = 255,
        padding: int = 0,
        padding_mode: str = "reflect",
        mono_fire_dice_threshold: float = 0.0,
        conf_threshold_start: float | None = None,
        conf_threshold_ramp_epochs: int = 50,
        build_teacher: bool = True,
        test_crop_size: int = 64,
        test_subdivisions: int = 2,
        test_tta: bool = False,
        test_temporal_agg: Literal["last", "last_full", "mean", "max"] = "last",
        test_output_dir: str | None = None,
        test_plot_rgb_indices: list[int] | None = None,
        test_results_path: str | None = None,
        test_exclude_frames: list[int] | None = None,
        test_apply_mono_constraint: bool = True,
        test_burnt_vote_threshold: float = 0.0,
        test_water_mask_key: str | None = None,
        test_water_mask_value: int | list[int] = 8,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            ignore=[
                "student",
                "test_output_dir",
                "test_plot_rgb_indices",
                "test_results_path",
            ]
        )

        self.student = student
        if build_teacher:
            self.teacher = copy.deepcopy(student)
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        else:
            self.teacher = None

        self.test_crop_size = test_crop_size
        self.test_subdivisions = test_subdivisions
        self.test_tta = test_tta
        self.test_temporal_agg = test_temporal_agg
        self.test_results_path = test_results_path
        self._test_records: list[dict] = []
        self.test_output_dir = test_output_dir
        self.test_plot_rgb_indices = list(test_plot_rgb_indices) if test_plot_rgb_indices else [3, 2, 1]
        self.test_exclude_frames = list(test_exclude_frames) if test_exclude_frames else []
        self._test_exclude_set: set[int] = set(self.test_exclude_frames)
        self.test_apply_mono_constraint = test_apply_mono_constraint
        self.test_burnt_vote_threshold = test_burnt_vote_threshold
        self.test_water_mask_key = test_water_mask_key
        self.test_water_mask_value = test_water_mask_value

        self.mode = mode
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
        self.pseudo_weight_scale = pseudo_weight_scale
        self.gt_weight = gt_weight
        self.cloud_gt_weight = cloud_gt_weight
        self.lambda_cloud = lambda_cloud
        self.ema_alpha = ema_alpha
        self.lr = lr
        self.weight_decay = weight_decay
        self.T_max = T_max
        self.ignore_index = ignore_index
        self.padding = padding
        self.padding_mode = padding_mode
        self.mono_fire_dice_threshold = mono_fire_dice_threshold
        self.conf_threshold_start = conf_threshold_start if conf_threshold_start is not None else conf_threshold
        self.conf_threshold_ramp_epochs = conf_threshold_ramp_epochs

        self._fire_dice: float = 0.0  # epoch-mean, updated in on_validation_epoch_end
        self._fire_dice_sum: float = 0.0
        self._fire_dice_count: int = 0

        self.fire_loss = WeightedBCELoss(ignore_index=ignore_index)
        self.cloud_loss = WeightedBCELoss(ignore_index=ignore_index)
        self.tc_loss = TemporalConsistencyLoss(lambda_tc=lambda_tc)

    # ── Padding helpers ───────────────────────────────────────────────────────

    def _pad(self, x: Tensor) -> Tensor:
        if self.padding == 0:
            return x
        p = self.padding
        return F.pad(x, (p, p, p, p), mode=self.padding_mode)

    def _unpad(self, x: Tensor, h: int, w: int) -> Tensor:
        if self.padding == 0:
            return x
        p = self.padding
        return x[..., p : p + h, p : p + w]

    # ── Forward helpers ───────────────────────────────────────────────────────

    def _run_2d(self, model: nn.Module, images: Tensor) -> Tensor:
        """Run a single-frame model over all timesteps.

        Args:
            images: ``(B, T, C, H, W)``
        Returns:
            logits: ``(B, T, num_classes, H, W)``
        """
        b, t, c, h, w = images.shape
        flat = images.view(b * t, c, h, w)
        out = model(self._pad(flat))  # (B*T, num_classes, H+2p, W+2p)
        nc = out.shape[1]
        return self._unpad(out, h, w).view(b, t, nc, h, w)

    def _run_3d(
        self,
        model: nn.Module,
        images: Tensor,
        flag: Tensor | None = None,
        day_night_flag: Tensor | None = None,
    ) -> Tensor:
        """Run a sequence model over the full temporal stack.

        Args:
            images:         ``(B, T, C, H, W)``
            flag:           ``(B, T)`` pre/post indicator.
            day_night_flag: ``(B, T)`` day/night indicator (VIIRS only).
        Returns:
            logits: ``(B, T, num_classes, H, W)``
        """
        b, t, c, h, w = images.shape
        if self.padding > 0:
            flat = self._pad(images.view(b * t, c, h, w))
            ph, pw = flat.shape[-2], flat.shape[-1]
            images = flat.view(b, t, c, ph, pw)
        change = None
        if flag is not None and getattr(model, "use_change_features", False):
            flag_f = (
                flag.float()
                .to(images.device)
                .view(
                    images.shape[0],
                    images.shape[1],
                    1,
                    1,
                    1,
                )
            )
            n_post = flag_f.sum(1).clamp(min=1)
            n_pre = (1 - flag_f).sum(1).clamp(min=1)
            mean_post = (images * flag_f).sum(1) / n_post
            mean_pre = (images * (1 - flag_f)).sum(1) / n_pre
            change = mean_post - mean_pre  # (B, C, H, W)

        eff_flag = flag if getattr(model, "use_pre_post_flag", False) else None
        eff_dn = day_night_flag if getattr(model, "use_day_night_flag", False) else None
        out = model(images, eff_flag, eff_dn, change)
        return self._unpad(out, h, w)

    def _forward_logits(
        self,
        model: nn.Module,
        images: Tensor,
        flag: Tensor | None = None,
        day_night_flag: Tensor | None = None,
    ) -> Tensor:
        """Dispatch to 2D or 3D forward based on ``self.mode``."""
        if self.mode == "2d_loss":
            return self._run_2d(model, images)
        return self._run_3d(model, images, flag, day_night_flag)

    def _teacher_probs(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """Return (fire_prob, cloud_prob), each (B, T, H, W), via independent sigmoids."""
        fire_prob = torch.sigmoid(logits[:, :, _FIRE_CH])  # (B, T, H, W)
        cloud_prob = torch.sigmoid(logits[:, :, _CLOUD_CH])  # (B, T, H, W)
        return fire_prob, cloud_prob

    # ── Conf threshold schedule ───────────────────────────────────────────────

    def _current_conf_threshold(self) -> float:
        alpha = min(self.current_epoch / max(self.conf_threshold_ramp_epochs, 1), 1.0)
        return self.conf_threshold_start + alpha * (self.conf_threshold - self.conf_threshold_start)

    # ── EMA update ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _update_teacher(self) -> None:
        alpha = self.ema_alpha
        for t_p, s_p in zip(self.teacher.parameters(), self.student.parameters()):
            t_p.data.mul_(alpha).add_(s_p.data, alpha=1.0 - alpha)
        for t_b, s_b in zip(self.teacher.buffers(), self.student.buffers()):
            t_b.copy_(s_b)

    # ── Training step ─────────────────────────────────────────────────────────

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        images: Tensor = batch["image"].float()  # (B, T, C, H, W)
        final_gt: Tensor = batch["mask"]  # (B, H, W) long
        # Per-timestep cloud GT; present when ApplyCloudMask is not used
        # to bake clouds into the firemask.
        cloudmask: Tensor | None = batch.get("cloudmask")  # (B, T, H, W)

        b, t_len = images.shape[0], images.shape[1]
        device = images.device

        valid_mask: Tensor | None = batch.get("valid_mask")
        timestamps: Tensor | None = batch.get("timestamps")
        flag: Tensor | None = batch.get("pre_post_flag")
        day_night_flag: Tensor | None = batch.get("day_night_flag")
        if valid_mask is not None:
            valid_steps = valid_mask.to(device)
        elif timestamps is not None:
            valid_steps = timestamps != -1
        else:
            valid_steps = torch.ones(
                b,
                t_len,
                dtype=torch.bool,
                device=device,
            )

        # ── Teacher forward (no gradient) ─────────────────────────────
        with torch.no_grad():
            t_logits = self._forward_logits(self.teacher, images, flag, day_night_flag)
            t_fire_probs, t_cloud_probs = self._teacher_probs(t_logits)

        # ── Student forward ───────────────────────────────────────────
        s_logits = self._forward_logits(self.student, images, flag, day_night_flag)

        # ── Per-timestep pseudo-label loss ────────────────────────────
        total_fire_loss = torch.tensor(0.0, device=device)
        total_cloud_loss = torch.tensor(0.0, device=device)
        n_valid = 0
        mono_active = self._fire_dice >= self.mono_fire_dice_threshold
        conf_thr = self._current_conf_threshold()
        self.log(
            "train/conf_threshold",
            conf_thr,
            on_step=False,
            on_epoch=True,
        )

        # Last valid step index per sample — fire GT is applied there.
        t_idx = torch.arange(t_len, device=device).unsqueeze(0).expand(b, -1)
        last_valid_step = torch.where(valid_steps, t_idx, torch.full_like(t_idx, -1)).max(dim=1).values  # (B,)

        for step in range(t_len):
            step_valid = valid_steps[:, step]
            if not step_valid.any():
                continue

            is_final = last_valid_step[step_valid] == step  # (n,) bool

            sl_fire = s_logits[step_valid, step, _FIRE_CH]  # (n, H, W)
            sl_cloud = s_logits[step_valid, step, _CLOUD_CH]  # (n, H, W)
            tp_fire = t_fire_probs[step_valid, step]  # (n, H, W)

            gt_step = final_gt[step_valid]
            cloud_gt_step = cloudmask[step_valid, step] if cloudmask is not None else None

            # Progressive temporal weight: pseudo-labels from early frames
            # are down-weighted because fire extent is small and cloud/shadow
            # confusion is highest. Weight ramps linearly from 1/T to 1.0.
            temporal_scale = (step + 1) / t_len
            fire_target, fire_weights = build_fire_pseudo_target(
                teacher_fire_prob=tp_fire,
                final_gt=gt_step,
                is_final_step=is_final,
                conf_threshold=conf_thr,
                pseudo_weight_scale=self.pseudo_weight_scale * temporal_scale,
                gt_weight=self.gt_weight,
                ignore_index=self.ignore_index,
                apply_mono_constraint=mono_active,
            )
            total_fire_loss = total_fire_loss + self.fire_loss(
                sl_fire,
                fire_target,
                fire_weights,
            )

            if cloud_gt_step is not None:
                cloud_target, cloud_weights = build_cloud_target(
                    cloud_gt=cloud_gt_step,
                    cloud_gt_weight=self.cloud_gt_weight,
                    ignore_index=self.ignore_index,
                )
                total_cloud_loss = total_cloud_loss + self.cloud_loss(
                    sl_cloud,
                    cloud_target,
                    cloud_weights,
                )

            n_valid += 1

        fire_loss = total_fire_loss / max(n_valid, 1)
        cloud_loss = total_cloud_loss / max(n_valid, 1)
        self.log("train/fire_loss", fire_loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/cloud_loss", cloud_loss, on_step=True, on_epoch=True)
        seg_loss = fire_loss + self.lambda_cloud * cloud_loss
        self.log(
            "train/seg_loss",
            seg_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )

        # ── Temporal consistency loss (2D mode only) ──────────────────
        self.log("train/mono_active", float(mono_active), on_step=True, on_epoch=False)
        if self.mode == "2d_loss" and mono_active:
            tc_probs = torch.sigmoid(s_logits[:, :, _FIRE_CH])  # (B, T, H, W)
            tc_loss = self.tc_loss(tc_probs, valid_steps)
            self.log("train/tc_loss", tc_loss, on_step=True, on_epoch=True)
            total_loss = seg_loss + tc_loss
        else:
            total_loss = seg_loss

        self.log(
            "train/loss",
            total_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )
        return total_loss

    # ── Validation step ───────────────────────────────────────────────────────

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        """Evaluate on the final GT frame only (student, no teacher)."""
        images: Tensor = batch["image"].float()  # (B, T, C, H, W)
        final_gt: Tensor = batch["mask"]  # (B, H, W) long
        cloudmask: Tensor | None = batch.get("cloudmask")
        flag: Tensor | None = batch.get("pre_post_flag")
        day_night_flag: Tensor | None = batch.get("day_night_flag")

        valid_mask: Tensor | None = batch.get("valid_mask")  # (B, T) bool
        if valid_mask is not None:
            # Last valid (non-padded) frame index per sample.
            last_idx = valid_mask.long().sum(dim=1).sub(1).clamp(min=0)
            last_frame = torch.stack([images[b, last_idx[b]] for b in range(images.shape[0])])
        else:
            last_frame = images[:, -1]  # (B, C, H, W)

        h, w = last_frame.shape[-2:]
        if self.mode == "2d_loss":
            logits = self._unpad(self.student(self._pad(last_frame)), h, w)
        else:
            all_logits = self._run_3d(self.student, images, flag, day_night_flag)
            if valid_mask is not None:
                logits = torch.stack([all_logits[b, last_idx[b]] for b in range(images.shape[0])])
            else:
                logits = all_logits[:, -1]

        known = final_gt != self.ignore_index
        if not known.any():
            return

        preds = (torch.sigmoid(logits[:, _FIRE_CH]) >= 0.5).long()  # (B, H, W)

        acc = (preds[known] == final_gt[known]).float().mean()

        # Fire Dice
        b_pred = (preds[known] == 1).float()
        b_gt = (final_gt[known] == 1).float()
        tp = (b_pred * b_gt).sum()
        fire_dice = (2 * tp) / (b_pred.sum() + b_gt.sum()).clamp(min=1e-6)

        self._fire_dice_sum += fire_dice.item()
        self._fire_dice_count += 1
        self.log("val/acc", acc, prog_bar=True, on_epoch=True)
        self.log("val/fire_dice", fire_dice, prog_bar=True, on_epoch=True)
        self.log("val/pred_frac_fire", (preds[known] == 1).float().mean(), on_epoch=True)
        self.log("val/pred_frac_unburnt", (preds[known] == 0).float().mean(), on_epoch=True)

        # Cloud accuracy from the cloud head at the last valid timestep.
        if cloudmask is not None:
            b_size = images.shape[0]
            device = images.device
            if valid_mask is not None:
                cloud_gt_last = cloudmask[torch.arange(b_size, device=device), last_idx] == 1
            else:
                cloud_gt_last = cloudmask[:, -1] == 1
            c_pred = (torch.sigmoid(logits[:, _CLOUD_CH]) >= 0.5).bool()
            cloud_acc = (c_pred[known] == cloud_gt_last[known]).float().mean()
            self.log("val/cloud_acc", cloud_acc, on_epoch=True)

    # ── Validation epoch bookkeeping ──────────────────────────────────────────

    def on_validation_epoch_start(self) -> None:
        self._fire_dice_sum = 0.0
        self._fire_dice_count = 0

    def on_validation_epoch_end(self) -> None:
        if self._fire_dice_count > 0:
            self._fire_dice = self._fire_dice_sum / self._fire_dice_count

    # ── Sliding-window inference ──────────────────────────────────────────────

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def _spline_weight_2d(crop_size: int, power: int = 2) -> Tensor:
        """2D spline window for smooth tile blending, shape (1, 1, H, W).

        Adapted from Vooban's smooth-blending library. When ``subdivisions``
        uniformly-overlapping copies are summed, the result is exactly 1.0
        everywhere — so the weighted average is analytically correct, not
        just an approximation.
        """
        n = crop_size
        t = np.arange(n)
        triang = 1.0 - np.abs(2.0 * t / (n - 1) - 1.0)  # 0 → 1 → 0
        intersection = n // 4
        wind_outer = (np.abs(2.0 * triang) ** power) / 2.0
        wind_outer[intersection:-intersection] = 0.0
        wind_inner = 1.0 - (np.abs(2.0 * (triang - 1.0)) ** power) / 2.0
        wind_inner[:intersection] = 0.0
        wind_inner[-intersection:] = 0.0
        wind_1d = wind_outer + wind_inner
        wind_1d /= wind_1d.mean()
        wind_2d = np.outer(wind_1d, wind_1d)
        return torch.from_numpy(wind_2d).float().unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _tile_starts(dim: int, crop: int, stride: int) -> list[int]:
        """Tile start positions along one axis, always covering the full extent."""
        if dim <= crop:
            return [0]
        starts = list(range(0, dim - crop + 1, stride))
        if starts[-1] + crop < dim:
            starts.append(dim - crop)
        return starts

    @staticmethod
    def _d4_do(x: Tensor) -> list[Tensor]:
        """Return all 8 D4 (dihedral) variants of x (..., H, W)."""
        variants = [torch.rot90(x, k, dims=[-2, -1]) for k in range(4)]
        m = torch.flip(x, dims=[-1])
        variants += [torch.rot90(m, k, dims=[-2, -1]) for k in range(4)]
        return variants

    @staticmethod
    def _d4_undo(variants: list[Tensor]) -> Tensor:
        """Undo D4 transforms on 8 prediction tensors and average them."""
        origs = [torch.rot90(variants[k], -k, dims=[-2, -1]) for k in range(4)]
        origs += [torch.flip(torch.rot90(variants[4 + k], -k, dims=[-2, -1]), dims=[-1]) for k in range(4)]
        return torch.stack(origs).mean(dim=0)

    def _sw_predict_2d(self, frame: Tensor) -> Tensor:
        """Full-image prediction on a single frame via smooth sliding window.

        When ``test_tta`` is True, runs inference on all 8 D4 symmetry variants
        and averages the un-transformed results (test-time augmentation).

        Args:
            frame: ``(B, C, H, W)`` — normalised input, no crop applied.

        Returns:
            logits: ``(B, num_classes, H, W)``
        """
        if self.test_tta:
            preds = [self._sw_2d_core(v) for v in self._d4_do(frame)]
            return self._d4_undo(preds)
        return self._sw_2d_core(frame)

    def _sw_2d_core(self, frame: Tensor) -> Tensor:
        B, C, H, W = frame.shape
        crop = self.test_crop_size
        stride = max(1, crop // self.test_subdivisions)
        aug = crop - stride
        padded = F.pad(frame, (aug, aug, aug, aug), mode="reflect")
        _, _, pH, pW = padded.shape

        weight = self._spline_weight_2d(crop).to(frame.device)
        pred_sum: Tensor | None = None
        weight_sum = frame.new_zeros(B, 1, pH, pW)

        for r in self._tile_starts(pH, crop, stride):
            for c in self._tile_starts(pW, crop, stride):
                tile = padded[:, :, r : r + crop, c : c + crop]
                logits = self._unpad(self.student(self._pad(tile)), crop, crop)
                if pred_sum is None:
                    pred_sum = frame.new_zeros(B, logits.shape[1], pH, pW)
                pred_sum[:, :, r : r + crop, c : c + crop] += logits * weight
                weight_sum[:, :, r : r + crop, c : c + crop] += weight

        out = pred_sum / weight_sum.clamp(min=1e-6)
        return out[:, :, aug : aug + H, aug : aug + W]

    def _sw_predict_3d(
        self,
        images: Tensor,
        flag: Tensor | None = None,
        day_night_flag: Tensor | None = None,
    ) -> Tensor:
        """Full-image prediction on a temporal sequence via smooth sliding window.

        Tiles the spatial dimensions while keeping the full temporal stack.
        Returns logits for the **last** timestep: ``(B, num_classes, H, W)``.
        When ``test_tta`` is True, applies D4 TTA over the spatial dimensions.

        Args:
            images: ``(B, T, C, H, W)`` — normalised input, no crop applied.
        """
        if self.test_tta:
            preds = [self._sw_3d_core(v, flag, day_night_flag) for v in self._d4_do(images)]
            return self._d4_undo(preds)
        return self._sw_3d_core(images, flag, day_night_flag)

    def _sw_3d_core(self, images: Tensor, flag: Tensor | None = None, day_night_flag: Tensor | None = None) -> Tensor:
        B, T, C, H, W = images.shape
        crop = self.test_crop_size
        stride = max(1, crop // self.test_subdivisions)
        aug = crop - stride

        flat = F.pad(images.view(B * T, C, H, W), (aug, aug, aug, aug), mode="reflect")
        padded = flat.view(B, T, C, H + 2 * aug, W + 2 * aug)
        _, _, _, pH, pW = padded.shape

        weight = self._spline_weight_2d(crop).to(images.device)
        pred_sum: Tensor | None = None
        weight_sum = images.new_zeros(B, 1, pH, pW)

        for r in self._tile_starts(pH, crop, stride):
            for c in self._tile_starts(pW, crop, stride):
                tile = padded[:, :, :, r : r + crop, c : c + crop]
                last = self._run_3d(self.student, tile, flag, day_night_flag)[:, -1]
                if pred_sum is None:
                    pred_sum = images.new_zeros(B, last.shape[1], pH, pW)
                pred_sum[:, :, r : r + crop, c : c + crop] += last * weight
                weight_sum[:, :, r : r + crop, c : c + crop] += weight

        out = pred_sum / weight_sum.clamp(min=1e-6)
        return out[:, :, aug : aug + H, aug : aug + W]

    def _sw_3d_all(
        self,
        images: Tensor,
        flag: Tensor | None = None,
        day_night_flag: Tensor | None = None,
    ) -> Tensor:
        """Like _sw_3d_core but returns all T timestep logits: (B, T, nc, H, W).

        TTA is not applied here — used only for visualisation in last_full mode.
        """
        B, T, C, H, W = images.shape
        crop = self.test_crop_size
        stride = max(1, crop // self.test_subdivisions)
        aug = crop - stride

        flat = F.pad(images.view(B * T, C, H, W), (aug, aug, aug, aug), mode="reflect")
        padded = flat.view(B, T, C, H + 2 * aug, W + 2 * aug)
        _, _, _, pH, pW = padded.shape

        weight = self._spline_weight_2d(crop).to(images.device)  # (1, 1, crop, crop)
        pred_sum: Tensor | None = None
        weight_sum = images.new_zeros(B, 1, pH, pW)

        for r in self._tile_starts(pH, crop, stride):
            for c in self._tile_starts(pW, crop, stride):
                tile = padded[:, :, :, r : r + crop, c : c + crop]
                out_t = self._run_3d(self.student, tile, flag, day_night_flag)  # (B, T, nc, crop, crop)
                if pred_sum is None:
                    pred_sum = images.new_zeros(B, T, out_t.shape[2], pH, pW)
                pred_sum[:, :, :, r : r + crop, c : c + crop] += out_t * weight.unsqueeze(1)
                weight_sum[:, :, r : r + crop, c : c + crop] += weight

        out = pred_sum / weight_sum.unsqueeze(1).clamp(min=1e-6)
        return out[:, :, :, aug : aug + H, aug : aug + W]

    # ── Prediction plotting ───────────────────────────────────────────────────

    # ── Shared plot helpers ───────────────────────────────────────────────────

    @staticmethod
    def _plot_imports():
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap

        return plt, BoundaryNorm, ListedColormap

    def _rgb(self, f: Tensor):
        r = f[self.test_plot_rgb_indices].float().cpu().numpy().transpose(1, 2, 0)
        lo = np.percentile(r, 2, axis=(0, 1))
        hi = np.percentile(r, 98, axis=(0, 1))
        return np.clip((r - lo) / np.where(hi - lo > 0, hi - lo, 1), 0, 1)

    def _fire_mask(self, t: Tensor):
        a = t.float().cpu().numpy()
        return np.where(a == self.ignore_index, np.nan, a)

    @staticmethod
    def _cloud_mask(cm: Tensor):
        a = cm.float().cpu().numpy()
        return np.where(a == 255, np.nan, a)

    # ── Fire plot ─────────────────────────────────────────────────────────────

    def _save_fire_plot(
        self,
        frames: list[Tensor],  # (C, H, W) per timestep
        gt: Tensor,  # (H, W) fire GT (last timestep)
        pred: Tensor,  # (H, W) final (aggregated) fire pred
        bbox_id: str,
        per_frame_preds: list[Tensor] | None = None,  # (H, W) per-frame argmax pred
    ) -> None:
        from pathlib import Path as _Path

        plt, BoundaryNorm, ListedColormap = self._plot_imports()

        out_dir = _Path(self.test_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        fire_cmap = ListedColormap(["white", "#e41a1c", "#cccccc"][: self.num_classes])
        fire_cmap.set_bad("#888888")
        fire_norm = BoundaryNorm(list(range(self.num_classes + 1)), ncolors=self.num_classes)

        def _show(ax, title, data, cmap=None, norm=None):
            ax.imshow(data, **({} if cmap is None else {"cmap": cmap, "norm": norm}))
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        multi = per_frame_preds is not None

        if not multi:
            # Single frame: [False color | Fire GT | Fire Pred]
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            _show(axes[0], "False color", self._rgb(frames[0]))
            _show(axes[1], "Fire GT", self._fire_mask(gt), fire_cmap, fire_norm)
            _show(axes[2], "Fire Pred", self._fire_mask(pred), fire_cmap, fire_norm)
        else:
            # Multi-frame:
            #   Row 0: RGB per frame
            #   Row 1: per-frame fire predictions
            #   Row 2: Fire GT (last timestep) | Final pred (centred)
            T = len(frames)
            n_cols = max(T, 2)
            fig = plt.figure(figsize=(4 * n_cols, 12))
            gs = fig.add_gridspec(3, n_cols, hspace=0.35, wspace=0.05)

            for t in range(T):
                _show(fig.add_subplot(gs[0, t]), f"False color {t}", self._rgb(frames[t]))
            for t in range(T, n_cols):
                fig.add_subplot(gs[0, t]).set_visible(False)

            for t, p_t in enumerate(per_frame_preds):
                _show(fig.add_subplot(gs[1, t]), f"Fire Pred {t}", self._fire_mask(p_t), fire_cmap, fire_norm)
            for t in range(len(per_frame_preds), n_cols):
                fig.add_subplot(gs[1, t]).set_visible(False)

            offset = (n_cols - 2) // 2
            _show(fig.add_subplot(gs[2, offset]), "Fire GT", self._fire_mask(gt), fire_cmap, fire_norm)
            _show(
                fig.add_subplot(gs[2, offset + 1]),
                f"Final ({self.test_temporal_agg})",
                self._fire_mask(pred),
                fire_cmap,
                fire_norm,
            )
            for c in set(range(n_cols)) - {offset, offset + 1}:
                fig.add_subplot(gs[2, c]).set_visible(False)

        fig.suptitle(f"{bbox_id} — fire", fontsize=10, y=1.01)
        fig.savefig(out_dir / f"{bbox_id}_fire.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Cloud plot ────────────────────────────────────────────────────────────

    def _save_cloud_plot(
        self,
        frames: list[Tensor],  # (C, H, W) per timestep
        cloud_gts: list[Tensor],  # (H, W) raw cloudmask per timestep (0/1/255)
        cloud_preds: list[Tensor],  # (H, W) bool per timestep — predicted cloud
        bbox_id: str,
    ) -> None:
        from pathlib import Path as _Path

        plt, BoundaryNorm, ListedColormap = self._plot_imports()

        out_dir = _Path(self.test_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        cloud_cmap = ListedColormap(["white", "#999999"])
        cloud_cmap.set_bad("#444444")
        cloud_norm = BoundaryNorm([0, 1, 2], ncolors=2)

        def _show(ax, title, data, cmap=None, norm=None):
            ax.imshow(data, **({} if cmap is None else {"cmap": cmap, "norm": norm}))
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        T = len(frames)

        if T == 1:
            # Single frame: [RGB | Cloud GT | Cloud Pred]
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            _show(axes[0], "False color", self._rgb(frames[0]))
            _show(axes[1], "Cloud GT", self._cloud_mask(cloud_gts[0]), cloud_cmap, cloud_norm)
            _show(axes[2], "Cloud Pred", cloud_preds[0].float().cpu().numpy(), cloud_cmap, cloud_norm)
        else:
            # Multi-frame:
            #   Row 0: RGB per frame
            #   Row 1: Cloud GT per frame
            #   Row 2: Cloud Pred per frame
            fig = plt.figure(figsize=(4 * T, 12))
            gs = fig.add_gridspec(3, T, hspace=0.35, wspace=0.05)

            for t in range(T):
                _show(fig.add_subplot(gs[0, t]), f"False color {t}", self._rgb(frames[t]))
                _show(
                    fig.add_subplot(gs[1, t]), f"Cloud GT {t}", self._cloud_mask(cloud_gts[t]), cloud_cmap, cloud_norm
                )
                _show(
                    fig.add_subplot(gs[2, t]),
                    f"Cloud Pred {t}",
                    cloud_preds[t].float().cpu().numpy(),
                    cloud_cmap,
                    cloud_norm,
                )

        fig.suptitle(f"{bbox_id} — cloud", fontsize=10, y=1.01)
        fig.savefig(out_dir / f"{bbox_id}_cloud.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── Test step ─────────────────────────────────────────────────────────────

    def test_step(self, batch: dict, batch_idx: int) -> None:
        """Full-image evaluation on the student via smooth sliding-window inference."""
        images: Tensor = batch["image"].float()  # (B, T, C, H, W)
        final_gt: Tensor = batch["mask"]  # (B, H, W)
        cloudmask: Tensor | None = batch.get("cloudmask")
        valid_mask: Tensor | None = batch.get("valid_mask")
        flag: Tensor | None = batch.get("pre_post_flag")
        day_night_flag: Tensor | None = batch.get("day_night_flag")

        last_idx = valid_mask.long().sum(dim=1).sub(1).clamp(min=0) if valid_mask is not None else None

        last_frame = (
            torch.stack([images[b, last_idx[b]] for b in range(images.shape[0])])
            if last_idx is not None
            else images[:, -1]
        )  # (B, C, H, W) — always the last valid frame, used for plotting

        # per_frame_logits / per_frame_frames / per_frame_t_indices track each
        # timestep used so the plot can show individual predictions and the
        # matching cloudmask frame alongside the aggregated result.
        per_frame_logits: list[Tensor] = []
        per_frame_frames: list[Tensor] = []  # (B, C, H, W) per used timestep
        per_frame_t_indices: list[int] = []  # original timestep index in images

        if self.mode == "2d_loss":
            T = images.shape[1]
            if self.test_temporal_agg == "last":
                t_last = int(last_idx[0].item()) if last_idx is not None else T - 1
                logits = self._sw_predict_2d(last_frame)
                per_frame_logits = [logits]
                per_frame_frames = [last_frame]
                per_frame_t_indices = [t_last]
            elif self.test_temporal_agg == "last_full":
                # Run all frames for visualization, but use only the last valid
                # frame's prediction for evaluation (no aggregation).
                for t in range(T):
                    if t in self._test_exclude_set:
                        continue
                    if valid_mask is not None and not valid_mask[:, t].any():
                        continue
                    frame_t = images[:, t]
                    logits_t = self._sw_predict_2d(frame_t)
                    per_frame_frames.append(frame_t)
                    per_frame_t_indices.append(t)
                    per_frame_logits.append(logits_t)
                logits = per_frame_logits[-1]
            else:
                for t in range(T):
                    if t in self._test_exclude_set:
                        continue
                    if valid_mask is not None and not valid_mask[:, t].any():
                        continue
                    frame_t = images[:, t]
                    logits_t = self._sw_predict_2d(frame_t)
                    per_frame_frames.append(frame_t)
                    per_frame_t_indices.append(t)
                    if valid_mask is not None:
                        vm = valid_mask[:, t].float().view(-1, 1, 1, 1)
                        logits_t = logits_t * vm
                    per_frame_logits.append(logits_t)
                stacked = torch.stack(per_frame_logits, dim=0)  # (T', B, nc, H, W)
                if self.test_temporal_agg == "mean":
                    if valid_mask is not None:
                        n_valid = valid_mask.float().sum(dim=1).clamp(min=1).view(1, -1, 1, 1, 1)
                        logits = stacked.sum(dim=0) / n_valid.squeeze(0)
                    else:
                        logits = stacked.mean(dim=0)
                else:  # max
                    if valid_mask is not None:
                        stacked[stacked == 0] = float("-inf")
                    logits = stacked.max(dim=0).values
        else:
            t_last_3d = int(last_idx[0].item()) if last_idx is not None else images.shape[1] - 1
            if self.test_temporal_agg == "last_full":
                # Run the 3D model once; collect per-timestep logits and frames
                # for visualisation, then use the last valid frame's logit for metrics.
                all_logits = self._sw_3d_all(images, flag, day_night_flag)  # (B, T, nc, H, W)
                T = images.shape[1]
                for t in range(T):
                    if t in self._test_exclude_set:
                        continue
                    if valid_mask is not None and not valid_mask[:, t].any():
                        continue
                    per_frame_frames.append(images[:, t])
                    per_frame_t_indices.append(t)
                    per_frame_logits.append(all_logits[:, t])
                logits = all_logits[:, t_last_3d]
            else:
                logits = self._sw_predict_3d(images, flag, day_night_flag)
                per_frame_logits = [logits]
                per_frame_frames = [last_frame]
                per_frame_t_indices = [t_last_3d]

        # Align GT to prediction resolution (S2 firemask vs S3OLCI image).
        B, device = images.shape[0], images.device
        H_pred, W_pred = logits.shape[-2], logits.shape[-1]
        if final_gt.shape[-2] != H_pred or final_gt.shape[-1] != W_pred:
            final_gt = (
                F.interpolate(
                    final_gt.unsqueeze(1).float(),
                    size=(H_pred, W_pred),
                    mode="nearest-exact",
                )
                .squeeze(1)
                .long()
            )

        # Base validity: pixels with a known GT label.
        known = final_gt != self.ignore_index

        # Also exclude cloudmask out-of-swath nodata (cm == 255) —
        # those pixels have no reliable label for any class.
        last_cm: Tensor | None = None
        if cloudmask is not None:
            last_cm = cloudmask[torch.arange(B, device=device), last_idx] if last_idx is not None else cloudmask[:, -1]
            if last_cm.shape[-2] != H_pred or last_cm.shape[-1] != W_pred:
                last_cm = (
                    F.interpolate(
                        last_cm.float().unsqueeze(1),
                        size=(H_pred, W_pred),
                        mode="nearest-exact",
                    )
                    .squeeze(1)
                    .to(cloudmask.dtype)
                )
            known = known & (last_cm != 255)

        if not known.any():
            return

        preds = (torch.sigmoid(logits[:, _FIRE_CH]) >= 0.5).long()  # (B, H, W)

        # Fire monotonicity (inference-time): override the aggregated prediction
        # with a burnt label wherever any frame is confident enough.
        # - test_apply_mono_constraint=False: skip entirely (use raw aggregation).
        # - test_burnt_vote_threshold=0.0: any argmax-burnt frame triggers (original).
        # - test_burnt_vote_threshold=0.5+: threshold on the MAX soft burnt
        #   probability across frames — one clean frame cannot erase detections
        #   from other frames, and one noisy frame must exceed the threshold.
        # test_exclude_frames already removed bad frames from per_frame_logits.
        if len(per_frame_logits) > 1 and self.test_apply_mono_constraint and self.test_temporal_agg != "last_full":
            if self.test_burnt_vote_threshold > 0.0:
                max_burnt_prob = torch.zeros(B, H_pred, W_pred, device=device)
                for lt in per_frame_logits:
                    prob = torch.sigmoid(lt[:, _FIRE_CH])
                    max_burnt_prob = torch.maximum(max_burnt_prob, prob)
                burnt_mask = max_burnt_prob >= self.test_burnt_vote_threshold
            else:
                burnt_mask = torch.zeros(B, H_pred, W_pred, dtype=torch.bool, device=device)
                for lt in per_frame_logits:
                    frame_pred = (torch.sigmoid(lt[:, _FIRE_CH]) >= 0.5).long()
                    burnt_mask |= frame_pred.bool()
            preds[burnt_mask] = 1  # 1 = burnt

        # Water constraint: force unburnt on water pixels (test time only).
        if self.test_water_mask_key is not None and self.test_water_mask_key in batch:
            water = batch[self.test_water_mask_key]  # (B, H, W) or (B, H', W')
            if water.shape[-2] != H_pred or water.shape[-1] != W_pred:
                water = F.interpolate(
                    water.float().unsqueeze(1),
                    size=(H_pred, W_pred),
                    mode="nearest-exact",
                ).squeeze(1)
            values = self.test_water_mask_value
            if isinstance(values, int):
                non_burnable = water == values
            else:
                non_burnable = torch.zeros_like(water, dtype=torch.bool)
                for v in values:
                    non_burnable |= water == v
            preds[non_burnable] = 0

        bbox_ids: list[str] = batch.get("bbox_id") or [f"batch{batch_idx:04d}_{i}" for i in range(images.shape[0])]

        for i, bid in enumerate(bbox_ids):
            row: dict = {"bbox_id": bid}
            kn = known[i]  # (H, W) validity mask for this sample

            row["acc"] = (preds[i][kn] == final_gt[i][kn]).float().mean().item()

            f1_list, iou_list = [], []
            for c, cname in [(0, "unburnt"), (1, "burnt")]:
                p_c = (preds[i][kn] == c).float()
                g_c = (final_gt[i][kn] == c).float()
                tp_c = (p_c * g_c).sum()
                fp_c = (p_c * (1 - g_c)).sum()
                fn_c = ((1 - p_c) * g_c).sum()
                f1_c = (2 * tp_c) / (2 * tp_c + fp_c + fn_c).clamp(min=1e-6)
                iou_c = tp_c / (tp_c + fp_c + fn_c).clamp(min=1e-6)
                f1_list.append(f1_c)
                iou_list.append(iou_c)
                row[f"f1_{cname}"] = f1_c.item()
                row[f"iou_{cname}"] = iou_c.item()
                row[f"pred_frac_{cname}"] = p_c.mean().item()

            # Cloud head metrics
            if last_cm is not None:
                cloud_pred_i = (torch.sigmoid(logits[i, _CLOUD_CH]) >= 0.5).bool()[kn]
                cloud_gt_i = (last_cm[i] == 1)[kn]
                tp_cl = (cloud_pred_i & cloud_gt_i).float().sum()
                fp_cl = (cloud_pred_i & ~cloud_gt_i).float().sum()
                fn_cl = (~cloud_pred_i & cloud_gt_i).float().sum()
                f1_cloud = (2 * tp_cl) / (2 * tp_cl + fp_cl + fn_cl).clamp(min=1e-6)
                iou_cloud = tp_cl / (tp_cl + fp_cl + fn_cl).clamp(min=1e-6)
                f1_list.append(f1_cloud)
                iou_list.append(iou_cloud)
                row["f1_cloud"] = f1_cloud.item()
                row["iou_cloud"] = iou_cloud.item()
                row["cloud_acc"] = (cloud_pred_i == cloud_gt_i).float().mean().item()
                row["pred_frac_cloud"] = cloud_pred_i.float().mean().item()

            row["mean_f1"] = torch.stack(f1_list).mean().item()
            row["mean_iou"] = torch.stack(iou_list).mean().item()
            row["fire_dice"] = f1_list[1].item()  # index 1 = burnt

            self._test_records.append(row)

            if self.test_output_dir is not None:
                sample_frames = [f[i] for f in per_frame_frames]
                sample_frame_preds = [(torch.sigmoid(lt[i, _FIRE_CH]) >= 0.5).long() for lt in per_frame_logits]

                self._save_fire_plot(
                    frames=sample_frames,
                    gt=final_gt[i],
                    pred=preds[i],
                    bbox_id=bid,
                    per_frame_preds=sample_frame_preds,
                )

    def on_test_epoch_start(self) -> None:
        self._test_records = []

    def on_test_epoch_end(self) -> None:
        if not self._test_records or self.test_results_path is None:
            return

        import csv
        from pathlib import Path as _Path

        fieldnames = list(self._test_records[0].keys())
        numeric_keys = [k for k in fieldnames if k != "bbox_id"]

        # Compute mean across all samples.
        mean_row: dict = {"bbox_id": "MEAN"}
        for k in numeric_keys:
            vals = [r[k] for r in self._test_records if k in r]
            mean_row[k] = sum(vals) / len(vals) if vals else float("nan")

        _Path(self.test_results_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.test_results_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._test_records)
            writer.writerow(mean_row)

        summary_path = _Path(self.test_results_path).with_name("summary.txt")
        col_w = max(len(k) for k in numeric_keys) + 2
        val_w = 10
        with open(summary_path, "w") as f:
            f.write(f"{'metric':<{col_w}}{'mean':>{val_w}}\n")
            f.write("-" * (col_w + val_w) + "\n")
            for k in numeric_keys:
                f.write(f"{k:<{col_w}}{mean_row[k]:>{val_w}.4f}\n")

        print(f"\nTest results written to {self.test_results_path}")
        print(f"Summary written to {summary_path}")

    # ── EMA teacher update (after each optimizer step) ────────────────────────

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        self._update_teacher()

    # ── Optimiser & scheduler ─────────────────────────────────────────────────

    def configure_optimizers(self):
        opt = AdamW(self.student.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = CosineAnnealingLR(opt, T_max=self.T_max, eta_min=self.lr * 0.01)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "epoch", "frequency": 1},
        }
