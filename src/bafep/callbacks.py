"""Lightning callbacks for the BAFEP pipeline."""

from __future__ import annotations

import numpy as np
import torch
import wandb
from lightning.pytorch import Callback, LightningModule, Trainer


class WandbTrainSampleLogger(Callback):
    """Log training samples with teacher soft-label heatmaps to wandb.

    Plots a dynamic grid per sample:
      Row 0          — RGB image for each valid timestep.
      Rows 1..K      — Teacher probability map for each of the K classes.
      Row K+1        — Student argmax prediction per timestep
                       + GT mask (last col).

    Args:
        n_samples:       Number of samples to log per event.
        every_n_epochs:  Log every this many epochs (default 1).
        max_timesteps:   Maximum number of timestep columns shown (default 8).
    """

    def __init__(
        self,
        n_samples: int = 4,
        every_n_epochs: int = 1,
        max_timesteps: int = 8,
    ) -> None:
        self.n_samples = n_samples
        self.every_n_epochs = every_n_epochs
        self.max_timesteps = max_timesteps

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs,
        batch: dict,
        batch_idx: int,
    ) -> None:
        if batch_idx != 0:
            return
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0:
            return
        if not hasattr(trainer.logger, "experiment"):
            return

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap

        images = batch.get("image")
        if images is None:
            return

        images_f = images.float().to(pl_module.device)  # (B, T, C, H, W)
        B, T = images_f.shape[:2]
        valid_mask = batch.get("valid_mask")  # (B, T) bool or None
        flag = batch.get("pre_post_flag")
        day_night_flag = batch.get("day_night_flag")

        has_teacher = pl_module.teacher is not None
        with torch.no_grad():
            if has_teacher:
                t_logits = pl_module._forward_logits(pl_module.teacher, images_f, flag, day_night_flag)
                t_fire_probs, t_cloud_probs = pl_module._teacher_probs(t_logits)
                teacher_fire = t_fire_probs.cpu().numpy()  # (B, T, H, W)
                teacher_cloud = t_cloud_probs.cpu().numpy()  # (B, T, H, W)
            else:
                teacher_fire = teacher_cloud = None
            s_logits = pl_module._forward_logits(pl_module.student, images_f, flag, day_night_flag)

        # Fire pred from channel 0; binary threshold
        student_pred = (torch.sigmoid(s_logits[:, :, 0]) >= 0.5).long().cpu().numpy()  # (B, T, H, W)

        row_labels = ["RGB"]
        if has_teacher:
            row_labels += ["Teacher\nfire prob", "Teacher\ncloud prob"]
        row_labels += ["Student pred"]
        n_rows = len(row_labels)
        student_row = n_rows - 1

        # Discrete colormap for fire: 0=unburnt (white), 1=burnt (red)
        cmap_cls = ListedColormap(["white", "#e41a1c"])
        cmap_cls.set_bad(color="#888888")
        norm_cls = BoundaryNorm([0, 1, 2], ncolors=2)

        dm = trainer.datamodule
        n = min(self.n_samples, B)

        # Prefer samples that have fire pixels in their cropped GT.
        gt_mask = batch["mask"]  # (B, H, W)
        has_fire = (gt_mask == 1).any(dim=(1, 2))  # 1 = burnt class
        fire_idxs = has_fire.nonzero(as_tuple=True)[0].tolist()
        other_idxs = (~has_fire).nonzero(as_tuple=True)[0].tolist()
        sample_indices = (fire_idxs + other_idxs)[:n]

        figs = []

        for i in sample_indices:
            t_indices = np.where(valid_mask[i].cpu().numpy())[0] if valid_mask is not None else np.arange(T)
            if len(t_indices) == 0:
                continue
            t_indices = t_indices[: self.max_timesteps]

            n_t = len(t_indices)
            n_cols = n_t + 1  # last column = GT mask
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=(3 * n_cols, 3 * n_rows),
                squeeze=False,
            )

            rgb_idx = dm.plot_rgb_indices

            for col, t in enumerate(t_indices):
                img = images[i, t].float().cpu().numpy()  # (C, H, W)
                rgb = img[rgb_idx].transpose(1, 2, 0)
                lo = np.percentile(rgb, 2, axis=(0, 1))
                hi = np.percentile(rgb, 98, axis=(0, 1))
                rgb = np.clip((rgb - lo) / np.where(hi - lo > 0, hi - lo, 1), 0.0, 1.0)

                axes[0, col].imshow(rgb)
                axes[0, col].set_title(f"t={t}", fontsize=8)
                axes[0, col].axis("off")

                if has_teacher:
                    axes[1, col].imshow(teacher_fire[i, t], cmap="RdYlGn_r", vmin=0, vmax=1)
                    axes[1, col].set_title(f"t={t}", fontsize=8)
                    axes[1, col].axis("off")
                    axes[2, col].imshow(teacher_cloud[i, t], cmap="Blues", vmin=0, vmax=1)
                    axes[2, col].set_title(f"t={t}", fontsize=8)
                    axes[2, col].axis("off")

                axes[student_row, col].imshow(
                    student_pred[i, t],
                    cmap=cmap_cls,
                    norm=norm_cls,
                )
                axes[student_row, col].set_title(f"t={t}", fontsize=8)
                axes[student_row, col].axis("off")

            # Last column: GT mask in student row; other rows blank
            gt = batch["mask"][i].cpu().float().numpy()  # (H, W)
            ignore = dm.plot_ignore_index
            gt_disp = np.where(gt == ignore, np.nan, gt)

            for row in range(n_rows - 1):
                axes[row, -1].axis("off")
            axes[student_row, -1].imshow(
                gt_disp,
                cmap=cmap_cls,
                norm=norm_cls,
            )
            axes[student_row, -1].set_title("GT", fontsize=8)
            axes[student_row, -1].axis("off")

            # Row labels via text on leftmost column (works with axis("off"))
            for row, label in enumerate(row_labels):
                axes[row, 0].text(
                    -0.05,
                    0.5,
                    label,
                    transform=axes[row, 0].transAxes,
                    va="center",
                    ha="right",
                    rotation=90,
                    fontsize=8,
                )

            plt.suptitle(f"Train sample {i} — epoch {trainer.current_epoch}", fontsize=9)
            plt.tight_layout()
            figs.append(fig)

        if figs:
            trainer.logger.experiment.log(
                {
                    "train/samples": [wandb.Image(f) for f in figs],
                    "trainer/global_step": trainer.global_step,
                }
            )
        for fig in figs:
            plt.close(fig)


class WandbValSampleLogger(Callback):
    """Log a handful of validation predictions as wandb images each epoch.

    Runs on the first validation batch only.  For each sample it calls
    ``trainer.datamodule.plot()`` — which uses the datamodule's configured
    ``plot_rgb_indices`` — and logs the resulting figures.

    Args:
        n_samples:       Number of samples to log per epoch.
        every_n_epochs:  Log every this many epochs (default 1).
    """

    def __init__(self, n_samples: int = 4, every_n_epochs: int = 1) -> None:
        self.n_samples = n_samples
        self.every_n_epochs = every_n_epochs

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs,
        batch: dict,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if batch_idx != 0:
            return
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0:
            return
        if not hasattr(trainer.logger, "experiment"):
            return

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        images = batch.get("image")
        if images is None:
            return

        images_f = images.float().to(pl_module.device)  # (B, T, C, H, W)

        valid_mask = batch.get("valid_mask")  # (B, T) bool or None
        flag = batch.get("pre_post_flag")
        day_night_flag = batch.get("day_night_flag")
        if valid_mask is not None:
            last_idx = valid_mask.long().sum(dim=1).sub(1).clamp(min=0)  # (B,) int
            last_frames = torch.stack([images_f[b, last_idx[b]] for b in range(images_f.shape[0])])
        else:
            last_idx = None
            last_frames = images_f[:, -1]

        with torch.no_grad():
            if pl_module.mode == "2d_loss":
                logits = pl_module.student(last_frames)
            else:
                seq_logits = pl_module._run_3d(pl_module.student, images_f, flag, day_night_flag)
                if last_idx is not None:
                    logits = torch.stack([seq_logits[b, last_idx[b]] for b in range(seq_logits.shape[0])])
                else:
                    logits = seq_logits[:, -1]

            preds = (torch.sigmoid(logits[:, 0]) >= 0.5).long().cpu()  # fire head, channel 0

        dm = trainer.datamodule
        n = min(self.n_samples, images.shape[0])

        # Prefer samples that have fire pixels in their cropped GT.
        gt_mask = batch["mask"]
        has_fire = (gt_mask == 1).any(dim=(1, 2))  # 1 = burnt class
        fire_idxs = has_fire.nonzero(as_tuple=True)[0].tolist()
        other_idxs = (~has_fire).nonzero(as_tuple=True)[0].tolist()
        sample_indices = (fire_idxs + other_idxs)[:n]

        figs = []
        for i in sample_indices:
            sample = {
                "image": images[i].cpu(),
                "mask": batch["mask"][i].cpu(),
                "prediction": preds[i],
                "last_t": (int(last_idx[i].item()) if last_idx is not None else None),
            }
            fig = dm.plot(sample, split="val")
            if fig is not None:
                figs.append(fig)

        if figs:
            trainer.logger.experiment.log(
                {
                    "val/samples": [wandb.Image(f) for f in figs],
                    "trainer/global_step": trainer.global_step,
                }
            )
        for fig in figs:
            plt.close(fig)
