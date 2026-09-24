#!/usr/bin/env python3
"""Compose the qualitative figure of the paper (per-timestep predictions).

Rows: S3 OLCI input, prediction (all bands), prediction (band subset).
Columns: the timesteps of the sequence, then GT (overlaid on the last frame).
The figure is drawn at its final printed width so fonts keep their nominal size.

Usage::

    uv run tools/make_qualitative_figure.py \\
        --ckpt-all outputs/<all_bands_run>/checkpoints/<ckpt>.ckpt \\
        --ckpt-subset outputs/<subset_run>/checkpoints/<ckpt>.ckpt

Each checkpoint must sit in ``<run>/checkpoints/`` next to ``<run>/config.yaml``.
Writes ``<out-dir>/{event}_qualitatives.{pdf,png}``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bafep.dataset.burned_area import BurnedAreaDataset  # noqa: E402
from bafep.modules.supervised import SupervisedModule  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# IEEE two-column text width is 7.16 in. EMSR457 (8 timesteps + GT) spans the full
# width; EMSR454 (3 + GT) sits below it at 0.455 width, so both get the same tile size.
TEXT_WIDTH_IN = 7.16

# event -> (timesteps to show, None = all; fraction of \textwidth the subfigure uses)
EVENTS: dict[str, tuple[list[int] | None, float]] = {
    "EMSR457-1-1": (None, 1.0),
    "EMSR454-4-0": (None, 0.455),
}

RGB_BANDS = [20, 16, 7]  # S3 OLCI false-colour composite (Oa21, Oa17, Oa08)
ROW_LABELS = ["S3 OLCI", "All bands", "Subset"]
FONT_PT = 8
FIRE_RGB = np.array([0.89, 0.10, 0.11])  # "#e41a1c"
FILL_ALPHA = 0.45


def load_module(ckpt_path: Path):
    """Rebuild model + full-image test transform from the run's config.yaml."""
    from launch import _build_model, _build_test_transform  # tools/ is on sys.path

    cfg = yaml.safe_load((ckpt_path.parents[1] / "config.yaml").read_text())
    module = SupervisedModule.load_from_checkpoint(
        str(ckpt_path), student=_build_model(cfg), strict=False, map_location=DEVICE
    )
    return module.eval().to(DEVICE), _build_test_transform(cfg)


def fire_probs_all_timesteps(module: SupervisedModule, norm_images: torch.Tensor) -> np.ndarray:
    """Sliding-window 3D inference; (T, C, H, W) -> (T, H, W) fire probabilities."""
    with torch.no_grad():
        logits = module._sw_3d_all(norm_images.unsqueeze(0).float().to(DEVICE))  # (1, T, 2, H, W)
    return torch.sigmoid(logits[0, :, 0]).cpu().numpy()  # channel 0 = fire


def common_minmax(raw: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-band 2-98 percentile stretch computed over all timesteps of the event."""
    rgb = raw[:, RGB_BANDS].astype(np.float32)  # (T, 3, H, W)
    return np.percentile(rgb, lo_pct, axis=(0, 2, 3)), np.percentile(rgb, hi_pct, axis=(0, 2, 3))


def to_rgb(frame: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(C, H, W) raw frame -> (H, W, 3) in [0, 1] with the event-wide stretch."""
    rgb = frame[RGB_BANDS].astype(np.float32).transpose(1, 2, 0)
    scale = np.where(hi - lo > 0, hi - lo, 1.0)
    return np.clip((rgb - lo) / scale, 0.0, 1.0)


def draw_tile(ax: plt.Axes, rgb: np.ndarray, mask: np.ndarray | None) -> None:
    """RGB tile, optionally with a filled + outlined fire mask on top."""
    if mask is not None and mask.any():
        rgb = rgb.copy()
        rgb[mask] = (1 - FILL_ALPHA) * rgb[mask] + FILL_ALPHA * FIRE_RGB
    ax.imshow(rgb, interpolation="nearest")
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[FIRE_RGB], linewidths=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
        spine.set_color("#888888")


def make_figure(
    event_id: str, steps: list[int] | None, width_frac: float, models: dict, dataset_dir: Path, out_dir: Path
) -> None:
    ds = BurnedAreaDataset(
        zarr_dir=str(dataset_dir / "data"),
        manifest_path=str(dataset_dir / "manifest.parquet"),
        modalities=["s3olci"],
        temporal_mode="both",
        temporal_strategy="variable",
        static_layers=["landcover"],
        sample_ids=[event_id],
    )
    sample = ds[0]
    raw = sample["s3olci"].numpy()  # (T, 21, H, W)
    t_len = raw.shape[0]
    steps = list(range(t_len)) if steps is None else steps
    assert max(steps) < t_len, f"{event_id}: only {t_len} frames"

    lo, hi = common_minmax(raw)
    first_transform = next(iter(models.values()))[1]
    gt = first_transform(sample)["firemask"].numpy() == 1  # ignore (255) -> not burned

    preds = {}
    for name, (module, transform) in models.items():
        preds[name] = fire_probs_all_timesteps(module, transform(sample)["s3olci"].float()) >= 0.5

    n_cols = len(steps) + 1
    h, w = raw.shape[-2:]
    label_w = 0.16  # in, rotated row labels
    fig_w = TEXT_WIDTH_IN * width_frac
    gap = 0.03
    tile_w = (fig_w - label_w - gap * (n_cols - 1)) / n_cols
    tile_h = tile_w * h / w
    title_h = 0.16
    fig_h = title_h + 3 * tile_h + 2 * gap

    # TrueType (42) instead of Type 3 fonts: IEEE PDF eXpress rejects Type 3.
    plt.rcParams.update({"font.size": FONT_PT, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(fig_w, fig_h))
    for r, row_label in enumerate(ROW_LABELS):
        y0 = fig_h - title_h - (r + 1) * tile_h - r * gap
        for c in range(n_cols):
            x0 = label_w + c * (tile_w + gap)
            ax = fig.add_axes([x0 / fig_w, y0 / fig_h, tile_w / fig_w, tile_h / fig_h])
            is_gt = c == n_cols - 1
            t = t_len - 1 if is_gt else steps[c]
            if r == 0:
                mask = None
            elif is_gt:
                mask = gt
            else:
                mask = preds["ALL" if r == 1 else "SUBSET"][t]
            draw_tile(ax, to_rgb(raw[t], lo, hi), mask)
            if r == 0:
                ax.set_title(
                    "GT" if is_gt else f"$t_{{{t}}}$",
                    fontsize=FONT_PT,
                    pad=2,
                    fontweight="bold" if is_gt else "normal",
                )
            if c == 0:
                ax.set_ylabel(row_label, fontsize=FONT_PT, labelpad=2)

    stem = out_dir / f"{event_id.split('-')[0]}_qualitatives"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print(f"{event_id}: {len(steps)} of {t_len} timesteps -> {stem}.pdf/.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt-all", type=Path, required=True, help="Checkpoint of the all-bands model")
    parser.add_argument("--ckpt-subset", type=Path, required=True, help="Checkpoint of the band-subset model")
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("data/tmb-s3"), help="Dataset root (manifest.parquet, data/)"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = {"ALL": load_module(args.ckpt_all), "SUBSET": load_module(args.ckpt_subset)}
    for event_id, (steps, width_frac) in EVENTS.items():
        make_figure(event_id, steps, width_frac, models, args.dataset_dir, args.out_dir)


if __name__ == "__main__":
    main()
