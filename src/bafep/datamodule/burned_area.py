"""BurnedAreaDataModule: Lightning DataModule for the burned-area zarr dataset."""

from pathlib import Path
from typing import Any, Literal

import pandas as pd
import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from bafep.dataset.burned_area import BurnedAreaDataset, _build_index
from bafep.transforms.burned_area import SampleTransform

# ── Transform wrapper dataset ────────────────────────────────────────────────


class _TransformDataset(Dataset):
    """Wraps BurnedAreaDataset and renames keys to the terratorch-compatible
    ``"image"`` / ``"mask"`` convention.

    Args:
        dataset: The underlying BurnedAreaDataset.
        transform: Optional callable applied before key renaming.
        image_key: Source key (or list of keys) to expose as ``"image"``.
        mask_key: Source key to expose as ``"mask"`` (int64).
    """

    def __init__(
        self,
        dataset: BurnedAreaDataset,
        transform: SampleTransform | None,
        image_key: str | list[str],
        mask_key: str,
    ) -> None:
        self.dataset = dataset
        self.transform = transform
        self.image_key = image_key
        self.mask_key = mask_key

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.dataset[idx]
        if self.transform is not None:
            sample = self.transform(sample)

        result: dict[str, Any] = {}

        if isinstance(self.image_key, str):
            result["image"] = sample[self.image_key]
        else:
            result["image"] = {k: sample[k] for k in self.image_key}

        result["mask"] = sample[self.mask_key].long()

        excluded = {self.image_key} if isinstance(self.image_key, str) else set(self.image_key)
        excluded.add(self.mask_key)
        for k, v in sample.items():
            if k in excluded:
                continue
            if isinstance(v, torch.Tensor):
                # Normalise sensor-specific cloudmask keys (e.g. "s3olci_cloudmask")
                # to a single "cloudmask" key expected by the training modules.
                out_key = "cloudmask" if k.endswith("_cloudmask") else k
                result[out_key] = v
            elif isinstance(v, str):
                result[k] = v

        return result


# ── Collate for variable-length temporal sequences ───────────────────────────


def variable_collate_fn(batch: list[dict]) -> dict:
    """Collate samples with different T dimensions by zero-padding along T.

    Handles any tensor with dim >= 3 whose leading (T) dimension varies
    across samples, e.g. both ``(T, C, H, W)`` images and ``(T, H, W)``
    cloud masks.  2-D tensors (masks) are stacked as-is.

    Adds a ``"valid_mask"`` key of shape ``(B, T_max)`` (bool) that is True
    for real timesteps and False for zero-padded ones.  Downstream code
    (training / validation / visualization) should use this mask rather than
    blindly taking ``[:, -1]`` to avoid processing padding frames.
    """
    result: dict = {}
    valid_mask: torch.Tensor | None = None

    for key in batch[0].keys():
        if key == "bbox_id":
            result[key] = [item[key] for item in batch]
            continue
        tensors = [item[key] for item in batch]
        t0 = tensors[0]
        if t0.dim() >= 1 and not all(t.shape == t0.shape for t in tensors):
            # Pad each dimension to the per-batch maximum.
            # F.pad takes padding in reverse-dim order (last dim first).
            max_sizes = [max(t.shape[d] for t in tensors) for d in range(t0.dim())]
            # Build valid_mask once from dim-0 (T) variation.
            if valid_mask is None:
                t_lengths = [t.shape[0] for t in tensors]
                if any(tl != max_sizes[0] for tl in t_lengths):
                    valid_mask = torch.zeros(len(batch), max_sizes[0], dtype=torch.bool)
                    for i, tl in enumerate(t_lengths):
                        valid_mask[i, :tl] = True
            padded = []
            for t in tensors:
                pad: list[int] = []
                for d in range(t.dim() - 1, -1, -1):
                    pad.extend([0, max_sizes[d] - t.shape[d]])
                padded.append(torch.nn.functional.pad(t, pad))
            result[key] = torch.stack(padded)
        else:
            result[key] = torch.stack(tensors)

    if valid_mask is not None:
        result["valid_mask"] = valid_mask
    return result


# ── DataModule ───────────────────────────────────────────────────────────────


class BurnedAreaDataModule(LightningDataModule):
    """Lightning DataModule for the burned-area zarr dataset.

    Builds the full bbox index once in :meth:`setup` and shares it
    across the three splits to avoid redundant zarr metadata reads.
    The manifest parquet must contain a ``split`` column with values
    ``"train"``, ``"val"``, or ``"test"``.

    Args:
        zarr_dir: Directory containing ``{bbox_id}.zarr`` stores.
        manifest_path: Manifest parquet with a ``split`` column.
        modalities: Satellite modalities to load.
        temporal_mode: ``"pre"``, ``"post"``, or ``"both"``.
        temporal_strategy: ``"fixed"``, ``"closest"``, ``"clearest"``,
            ``"closest_clear"``, ``"aggregate"``, or ``"variable"``.
        batch_size: DataLoader batch size.
        num_workers: DataLoader worker count.
        transform: Optional callable applied before batching.
        image_key: Key(s) to expose as ``batch["image"]``.
        mask_key: Key to expose as ``batch["mask"]`` (int64).
        n_pre: Number of pre-event images (fixed/closest strategies).
        n_post: Number of post-event images.
        aggregate_fn: Reduction over time (aggregate strategy).
        max_cloud_frac: Maximum cloud fraction [0, 1].
    """

    def __init__(
        self,
        zarr_dir: str | Path,
        manifest_path: str | Path,
        modalities: list[str] = (),
        temporal_mode: Literal["pre", "post", "both"] = "both",
        temporal_strategy: Literal[
            "fixed",
            "random",
            "closest",
            "clearest",
            "closest_clear",
            "aggregate",
            "variable",
        ] = "fixed",
        batch_size: int = 8,
        num_workers: int = 2,
        drop_last: bool = False,
        transform: SampleTransform | None = None,
        image_key: str | list[str] = "s2l2a",
        mask_key: str = "firemask",
        n_pre: int = 1,
        n_post: int = 1,
        aggregate_fn: Literal["mean", "median", "max", "latest"] = "mean",
        max_cloud_frac: float = 1.0,
        thick_cloud_values: list[int] | None = None,
        return_cloudmask: bool = False,
        static_layers: list[str] | None = None,
        require_fire: bool = False,
        band_indices: dict[str, list[int]] | None = None,
        plot_rgb_indices: list[int] = (3, 2, 1),
        plot_ignore_index: int = 255,
        test_temporal_mode: Literal["pre", "post", "both"] | None = None,
        test_temporal_strategy: Literal[
            "fixed",
            "random",
            "closest",
            "clearest",
            "closest_clear",
            "aggregate",
            "variable",
        ]
        | None = None,
        test_split: str = "test",
    ) -> None:
        super().__init__()
        self.zarr_dir = Path(zarr_dir)
        self.manifest_path = Path(manifest_path)
        self.modalities = modalities
        self.temporal_mode = temporal_mode
        self.temporal_strategy = temporal_strategy
        self.test_temporal_mode = test_temporal_mode or temporal_mode
        self.test_temporal_strategy = test_temporal_strategy or temporal_strategy
        self.test_split = test_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.drop_last = drop_last
        self.transform = transform
        self.image_key = image_key
        self.mask_key = mask_key
        self.plot_rgb_indices = list(plot_rgb_indices)
        self.plot_ignore_index = plot_ignore_index
        self._static_layers: list[str] = list(static_layers) if static_layers else []
        self.dataset_kwargs: dict = {
            "n_pre": n_pre,
            "n_post": n_post,
            "aggregate_fn": aggregate_fn,
            "max_cloud_frac": max_cloud_frac,
            "thick_cloud_values": list(thick_cloud_values) if thick_cloud_values else None,
            "return_cloudmask": return_cloudmask,
            "static_layers": self._static_layers or None,
            "require_fire": require_fire,
            "band_indices": band_indices,
        }

        self._train_ds: _TransformDataset | None = None
        self._val_ds: _TransformDataset | None = None
        self._test_ds: _TransformDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        mods = [m.lower() for m in self.modalities]

        # Build separate indices when test uses a different temporal_mode so
        # that the index covers the right set of frames for each split.
        full_index = _build_index(
            self.zarr_dir,
            self.manifest_path,
            mods,
            self.temporal_mode,
            self._static_layers,
        )
        if self.test_temporal_mode != self.temporal_mode:
            test_index = _build_index(
                self.zarr_dir,
                self.manifest_path,
                mods,
                self.test_temporal_mode,
                self._static_layers,
            )
        else:
            test_index = full_index

        df = pd.read_parquet(self.manifest_path, columns=["bbox_id", "split"])
        split_map: dict[str, str] = dict(zip(df["bbox_id"], df["split"]))

        split_ids: dict[str, list[str]] = {}
        for bid in full_index:
            s = split_map.get(bid)
            if s is not None:
                split_ids.setdefault(s, []).append(bid)

        self._train_ds = self._make_split(full_index, split_ids.get("train", []))
        self._val_ds = self._make_split(full_index, split_ids.get("val", []))
        self._test_ds = self._make_split(
            test_index,
            split_ids.get(self.test_split, []),
            temporal_mode=self.test_temporal_mode,
            temporal_strategy=self.test_temporal_strategy,
        )

    def _make_split(
        self,
        full_index: dict,
        sample_ids: list[str],
        temporal_mode: str | None = None,
        temporal_strategy: str | None = None,
    ) -> "_TransformDataset | None":
        if not sample_ids:
            return None
        ds = BurnedAreaDataset(
            zarr_dir=self.zarr_dir,
            manifest_path=self.manifest_path,
            modalities=self.modalities,
            temporal_mode=temporal_mode or self.temporal_mode,
            temporal_strategy=temporal_strategy or self.temporal_strategy,
            sample_ids=sample_ids,
            _prebuilt_index=full_index,
            **self.dataset_kwargs,
        )
        return _TransformDataset(ds, self.transform, self.image_key, self.mask_key)

    @property
    def train_dataset(self) -> _TransformDataset | None:
        return self._train_ds

    @property
    def val_dataset(self) -> _TransformDataset | None:
        return self._val_ds

    @property
    def test_dataset(self) -> _TransformDataset | None:
        return self._test_ds

    def _collate_fn(self, strategy: str | None = None) -> Any:
        s = strategy or self.temporal_strategy
        return variable_collate_fn if s == "variable" else None

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn(),
            pin_memory=True,
            drop_last=self.drop_last,
        )

    def val_dataloader(self) -> DataLoader | list:
        if self._val_ds is None:
            return []
        return DataLoader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn(),
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader | list:
        if self._test_ds is None:
            return []
        return DataLoader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn(self.test_temporal_strategy),
            pin_memory=True,
        )

    def plot(self, sample: dict[str, Any], split: str):
        import matplotlib.pyplot as plt
        import numpy as np

        image = sample.get("image")
        if image is None:
            # batch["image"] was a dict and was unpacked into top-level keys by
            # plot_sample; find the first configured image key that is present.
            keys = self.image_key if isinstance(self.image_key, list) else [self.image_key]
            for k in keys:
                if k in sample:
                    image = sample[k]
                    break
        if image is None:
            return None

        if isinstance(image, dict):
            for key in ("s3olci",):
                if key in image:
                    image = image[key]
                    break
            else:
                return None

        if image.dim() == 4:
            last_t = sample.get("last_t")
            if last_t is not None:
                image = image[last_t]  # (C, H, W) exact valid frame
            elif image.shape[0] <= image.shape[1]:
                image = image[-1]
            else:
                image = image[:, -1, :, :]

        rgb = image[self.plot_rgb_indices].float().numpy().transpose(1, 2, 0)
        lo = np.percentile(rgb, 2, axis=(0, 1))
        hi = np.percentile(rgb, 98, axis=(0, 1))
        rgb = np.clip((rgb - lo) / np.where(hi - lo > 0, hi - lo, 1), 0.0, 1.0)

        from matplotlib.colors import BoundaryNorm, ListedColormap

        def _mask_to_float(t):
            arr = t.float().numpy()
            return np.where(arr == self.plot_ignore_index, np.nan, arr)

        # Discrete colormap: 0=unburnt (white), 1=burnt (red), 2=cloud (light grey)
        # ignore_index pixels rendered as medium grey via set_bad
        cmap_mask = ListedColormap(["white", "#e41a1c", "#cccccc"])
        cmap_mask.set_bad(color="#888888")
        norm_mask = BoundaryNorm([0, 1, 2, 3], ncolors=3)

        mask = sample.get("mask")
        if mask is not None and not (mask == 1).any():
            return None

        prediction = sample.get("prediction")
        panels = [("S2 RGB", rgb, None, None)]
        if mask is not None:
            panels.append(("GT mask", _mask_to_float(mask), cmap_mask, norm_mask))
        if prediction is not None:
            panels.append(("Prediction", _mask_to_float(prediction), cmap_mask, norm_mask))

        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, data, cmap, norm) in zip(axes, panels):
            if cmap:
                ax.imshow(data, cmap=cmap, norm=norm)
            else:
                ax.imshow(data)
            ax.set_title(f"{title} ({split})" if title == "S2 RGB" else title)
            ax.axis("off")
        plt.tight_layout()
        return fig
