"""Supervised baseline module for burn-scar segmentation.

Trains on the final-GT fire mask only — no teacher, no pseudo-labels.
Intended as a comparison baseline against :class:`MeanTeacherModule`.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from bafep.modules.mean_teacher import _CLOUD_CH, _FIRE_CH, MeanTeacherModule
from bafep.modules.pseudo_labels import build_cloud_target


class SupervisedModule(MeanTeacherModule):
    """Fully supervised baseline — no teacher, no pseudo-labels.

    Applies hard BCE loss on the fire head using the last valid frame's GT
    mask, and direct cloud supervision on the cloud head at every timestep.
    Validation, test, and sliding-window inference are identical to
    :class:`MeanTeacherModule`.

    Args:
        student:      Segmentation model.
        mode:         ``"2d_loss"`` or ``"3d_sequence"``.
        num_classes:  Backbone output channels (default 2: fire + cloud).
        gt_weight:    Loss weight applied to fire GT pixels.
        lambda_tc:    Temporal consistency weight (2D mode only, default 0).
        lr:           AdamW learning rate.
    """

    def __init__(
        self,
        student: nn.Module,
        mode: Literal["2d_loss", "3d_sequence"] = "2d_loss",
        num_classes: int = 2,
        gt_weight: float = 1.0,
        cloud_gt_weight: float = 1.0,
        lambda_cloud: float = 1.0,
        lambda_tc: float = 0.0,
        lambda_aux: float = 0.0,
        bg_prior_weight: float = 0.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        T_max: int = 100,
        ignore_index: int = 255,
        padding: int = 0,
        padding_mode: str = "reflect",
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
        test_water_mask_value: int = 8,
    ) -> None:
        super().__init__(
            student=student,
            mode=mode,
            num_classes=num_classes,
            gt_weight=gt_weight,
            cloud_gt_weight=cloud_gt_weight,
            lambda_cloud=lambda_cloud,
            lambda_tc=lambda_tc,
            lr=lr,
            weight_decay=weight_decay,
            T_max=T_max,
            ignore_index=ignore_index,
            padding=padding,
            padding_mode=padding_mode,
            build_teacher=False,
            test_crop_size=test_crop_size,
            test_subdivisions=test_subdivisions,
            test_tta=test_tta,
            test_temporal_agg=test_temporal_agg,
            test_output_dir=test_output_dir,
            test_plot_rgb_indices=test_plot_rgb_indices,
            test_results_path=test_results_path,
            test_exclude_frames=test_exclude_frames,
            test_apply_mono_constraint=test_apply_mono_constraint,
            test_burnt_vote_threshold=test_burnt_vote_threshold,
            test_water_mask_key=test_water_mask_key,
            test_water_mask_value=test_water_mask_value,
        )
        self.lambda_aux = lambda_aux
        self.bg_prior_weight = bg_prior_weight
        self.save_hyperparameters(
            ignore=[
                "student",
                "test_output_dir",
                "test_plot_rgb_indices",
                "test_results_path",
            ]
        )

    # ── No EMA teacher ────────────────────────────────────────────────────────

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        pass

    # ── Training step ─────────────────────────────────────────────────────────

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        images: Tensor = batch["image"].float()  # (B, T, C, H, W)
        final_gt: Tensor = batch["mask"]  # (B, H, W) 0=unburnt 1=burnt 255=ignore
        cloudmask: Tensor | None = batch.get("cloudmask")  # (B, T, H, W)

        b, t_len = images.shape[0], images.shape[1]
        device = images.device
        h, w = final_gt.shape[-2], final_gt.shape[-1]

        valid_mask: Tensor | None = batch.get("valid_mask")
        timestamps: Tensor | None = batch.get("timestamps")
        flag: Tensor | None = batch.get("pre_post_flag")
        day_night_flag: Tensor | None = batch.get("day_night_flag")
        if valid_mask is not None:
            valid_steps = valid_mask.to(device)
        elif timestamps is not None:
            valid_steps = timestamps != -1
        else:
            valid_steps = torch.ones(b, t_len, dtype=torch.bool, device=device)

        s_logits = self._forward_logits(  # (B, T, 2, H, W)
            self.student, images, flag, day_night_flag
        )

        t_idx = torch.arange(t_len, device=device).unsqueeze(0).expand(b, -1)
        last_valid_step = (
            torch.where(
                valid_steps,
                t_idx,
                torch.full_like(t_idx, -1),
            )
            .max(dim=1)
            .values
        )  # (B,)

        total_fire_loss = torch.tensor(0.0, device=device)
        total_cloud_loss = torch.tensor(0.0, device=device)
        total_aux_loss = torch.tensor(0.0, device=device)
        n_steps = 0

        for step in range(t_len):
            step_valid = valid_steps[:, step]
            if not step_valid.any():
                continue

            n = int(step_valid.sum().item())
            sl_fire = s_logits[step_valid, step, _FIRE_CH]  # (n, H, W)
            sl_cloud = s_logits[step_valid, step, _CLOUD_CH]  # (n, H, W)
            is_last = (last_valid_step[step_valid] == step)[:, None, None]  # (n,1,1)

            # Fire head: hard GT only at the last valid step; ignore elsewhere.
            gt_step = final_gt[step_valid]  # (n, H, W)
            known = (gt_step != self.ignore_index) & is_last.expand(n, h, w)
            fire_target = torch.full((n, h, w), self.ignore_index, dtype=torch.long, device=device)
            fire_weights = torch.zeros((n, h, w), dtype=torch.float32, device=device)
            fire_target[known] = gt_step[known].long()
            fire_weights[known] = self.gt_weight

            # Weak background prior: treat unknown pixels at the final step as
            # soft-unburnt.  Gives a gradient signal for the ~80% of pixels that
            # are ignore_index, preventing the model from freely predicting fire
            # there.  bg_prior_weight << gt_weight so hard GT always dominates.
            if self.bg_prior_weight > 0.0:
                unknown_last = (gt_step == self.ignore_index) & is_last.expand(n, h, w)
                fire_target[unknown_last] = 0
                fire_weights[unknown_last] = self.bg_prior_weight

            total_fire_loss = total_fire_loss + self.fire_loss(
                sl_fire,
                fire_target,
                fire_weights,
            )

            # Auxiliary unburnt prior: pixels burnt in the final GT should be
            # predicted unburnt at pre-event steps (guides BPTT through LSTM).
            if self.lambda_aux > 0.0:
                not_last = ~is_last.expand(n, h, w)
                pre_fire = not_last & (gt_step == 1)
                if pre_fire.any():
                    aux_tgt = torch.full(
                        (n, h, w),
                        self.ignore_index,
                        dtype=torch.long,
                        device=device,
                    )
                    aux_w = torch.zeros(
                        (n, h, w),
                        dtype=torch.float32,
                        device=device,
                    )
                    aux_tgt[pre_fire] = 0
                    aux_w[pre_fire] = 1.0
                    total_aux_loss = total_aux_loss + self.fire_loss(
                        sl_fire,
                        aux_tgt,
                        aux_w,
                    )

            # Cloud head: hard GT at every valid step.
            if cloudmask is not None:
                cloud_target, cloud_weights = build_cloud_target(
                    cloud_gt=cloudmask[step_valid, step],
                    cloud_gt_weight=self.cloud_gt_weight,
                    ignore_index=self.ignore_index,
                )
                total_cloud_loss = total_cloud_loss + self.cloud_loss(
                    sl_cloud,
                    cloud_target,
                    cloud_weights,
                )

            n_steps += 1

        fire_loss = total_fire_loss / max(n_steps, 1)
        cloud_loss = total_cloud_loss / max(n_steps, 1)
        aux_loss = total_aux_loss / max(n_steps, 1)
        self.log(
            "train/fire_loss",
            fire_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )
        self.log("train/cloud_loss", cloud_loss, on_step=True, on_epoch=True)
        if self.lambda_aux > 0.0:
            self.log("train/aux_loss", aux_loss, on_step=True, on_epoch=True)
        seg_loss = fire_loss + self.lambda_cloud * cloud_loss + self.lambda_aux * aux_loss
        self.log(
            "train/seg_loss",
            seg_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )

        # Temporal consistency loss (2D mode only)
        if self.mode == "2d_loss":
            tc_probs = torch.sigmoid(s_logits[:, :, _FIRE_CH])
            tc_loss = self.tc_loss(tc_probs, valid_steps)
            self.log("train/tc_loss", tc_loss, on_step=True, on_epoch=True)
            total_loss = seg_loss + tc_loss
        else:
            total_loss = seg_loss

        self.log("train/loss", total_loss, prog_bar=True, on_step=True, on_epoch=True)
        return total_loss
