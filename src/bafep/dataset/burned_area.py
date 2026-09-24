"""BurnedAreaDataset: PyTorch Dataset for the burned-area zarr dataset."""

import functools
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import Dataset

# (unix_timestamp_s, t_index_in_zarr_array)
ZarrAcqInfo = tuple[int, int]


def _event_tile_id(bbox_id: str) -> str:
    return bbox_id.rsplit("-", 1)[0]


@functools.cache
def _cloud_fraction(
    zarr_path: Path,
    sensor: str,
    t_idx: int,
    thick_values: frozenset[int] = frozenset(),
) -> float:
    """Fraction of cloudy pixels. If thick_values is non-empty, counts only
    those pixel values (e.g. {2} for omnicloudmask thick clouds); otherwise
    counts all non-zero pixels."""
    try:
        grp = zarr.open(str(zarr_path), mode="r")[sensor]
        if "cloudmask" not in grp:
            return 0.0
        mask = np.asarray(grp["cloudmask"][t_idx])
        if thick_values:
            return float(np.isin(mask, list(thick_values)).mean())
        # Value 255 means out-of-swath nodata, not cloud — counting it inflates
        # the fraction and causes closest_clear to reject valid acquisitions.
        return float((mask == 1).mean())
    except Exception:
        return 0.0


def _build_index(
    zarr_dir: Path,
    manifest_path: Path,
    modalities: list[str],
    temporal_mode: Literal["pre", "post", "both"],
    static_layers: list[str],
) -> dict[str, dict]:
    """Build per-bbox index from manifest parquet + zarr time/prefix metadata.

    Each entry stores raw pre/post ZarrAcqInfo lists and pre-reads all affine
    transforms from zarr attrs so __getitem__ never has to touch attrs.
    """
    df = pd.read_parquet(manifest_path)
    index: dict[str, dict] = {}

    for _, row in df.iterrows():
        bbox_id = row["bbox_id"]
        zarr_path = zarr_dir / f"{bbox_id}.zarr"
        if not zarr_path.exists():
            continue

        et = row.get("event_time")
        try:
            event_time: datetime | None = (
                None
                if et is None or pd.isna(et)
                else (
                    (et if isinstance(et, datetime) else datetime.fromisoformat(str(et))).replace(tzinfo=UTC)
                    if not hasattr(et, "tzinfo") or et.tzinfo is None
                    else et
                )
            )
        except Exception:
            event_time = None

        try:
            root = zarr.open(str(zarr_path), mode="r")
        except Exception:
            continue

        entry: dict = {"zarr_path": zarr_path, "event_time": event_time, "transforms": {}}
        skip = False

        for sensor in modalities:
            if sensor not in root:
                skip = True
                break
            grp = root[sensor]
            times = np.asarray(grp["time"][:])
            prefixes = np.asarray(grp["prefix"][:])

            pre = sorted(
                [(int(ts), int(t)) for t, (ts, p) in enumerate(zip(times, prefixes)) if p == 0],
                key=lambda x: x[0],
            )
            post = sorted(
                [(int(ts), int(t)) for t, (ts, p) in enumerate(zip(times, prefixes)) if p == 1],
                key=lambda x: x[0],
            )

            if temporal_mode in ("pre", "both") and not pre:
                skip = True
                break
            if temporal_mode in ("post", "both") and not post:
                skip = True
                break

            entry[sensor] = {"pre": pre, "post": post}
            t = grp.attrs.get("transform")
            if t:
                entry["transforms"][sensor] = t

        if skip:
            continue

        for key in ("firemask", "validity", *static_layers):
            if key in root:
                t = root[key].attrs.get("transform")
                if t:
                    entry["transforms"][key] = t

        index[bbox_id] = entry

    return index


def _resolve_selections(
    index: dict[str, dict],
    modalities: list[str],
    temporal_mode: Literal["pre", "post", "both"],
    temporal_strategy: str,
    n_pre: int,
    n_post: int,
    max_cloud_frac: float,
    thick_cloud_values: frozenset[int],
) -> None:
    """Pre-compute t_pre/t_post (or cloud-filtered pools for random) per sample+sensor.

    Mutates index in-place so __getitem__ only does I/O — no selection logic at call time.
    For ``random`` strategy the full filtered pool is stored; __getitem__ samples from it.
    """
    want_pre = temporal_mode in ("pre", "both")
    want_post = temporal_mode in ("post", "both")

    for entry in index.values():
        zarr_path: Path = entry["zarr_path"]
        event_time: datetime | None = entry["event_time"]

        for sensor in modalities:
            pre_acqs: list[ZarrAcqInfo] = entry[sensor]["pre"]
            post_acqs: list[ZarrAcqInfo] = entry[sensor]["post"]
            s = entry[sensor]

            if temporal_strategy == "random":
                # Pre-filter by cloud; random.sample happens at __getitem__
                for acqs, pool_key, want in (
                    (pre_acqs, "pool_pre", want_pre),
                    (post_acqs, "pool_post", want_post),
                ):
                    if want and max_cloud_frac < 1.0:
                        filtered = [
                            a
                            for a in acqs
                            if _cloud_fraction(zarr_path, sensor, a[1], thick_cloud_values) <= max_cloud_frac
                        ]
                        pool = filtered or acqs
                    else:
                        pool = acqs if want else []
                    s[pool_key] = [t for _, t in pool]

            elif temporal_strategy in ("variable", "aggregate"):
                s["t_pre"] = [t for _, t in pre_acqs] if want_pre else []
                s["t_post"] = [t for _, t in post_acqs] if want_post else []

            else:  # fixed, closest, clearest, closest_clear
                s["t_pre"] = (
                    _select(
                        pre_acqs,
                        zarr_path,
                        sensor,
                        n_pre,
                        temporal_strategy,
                        event_time,
                        max_cloud_frac,
                        thick_cloud_values,
                        is_pre=True,
                    )
                    if want_pre
                    else []
                )
                s["t_post"] = (
                    _select(
                        post_acqs,
                        zarr_path,
                        sensor,
                        n_post,
                        temporal_strategy,
                        event_time,
                        max_cloud_frac,
                        thick_cloud_values,
                        is_pre=False,
                    )
                    if want_post
                    else []
                )


def _select(
    items: list[ZarrAcqInfo],
    zarr_path: Path,
    sensor: str,
    n: int,
    strategy: str,
    event_time: datetime | None,
    max_cloud_frac: float,
    thick_cloud_values: frozenset[int],
    is_pre: bool,
) -> list[int]:
    """Select up to n acquisitions; returns t_indices into the zarr array."""
    if not items:
        return []

    if max_cloud_frac < 1.0:
        filtered = [a for a in items if _cloud_fraction(zarr_path, sensor, a[1], thick_cloud_values) <= max_cloud_frac]
        items = filtered or items

    if strategy == "fixed":
        selected = items[-n:] if is_pre else items[:n]

    elif strategy == "random":
        selected = random.sample(items, min(n, len(items)))

    elif strategy in ("closest", "closest_clear"):
        if event_time is None:
            selected = items[-n:] if is_pre else items[:n]
        else:
            et_ts = int(event_time.timestamp())
            selected = sorted(items, key=lambda a: abs(a[0] - et_ts))[:n]

    elif strategy == "clearest":
        selected = sorted(
            items,
            key=lambda a: _cloud_fraction(zarr_path, sensor, a[1], thick_cloud_values),
        )[:n]

    else:  # variable / aggregate — caller handles
        selected = items

    return [t for _, t in selected]


class BurnedAreaDataset(Dataset):
    """PyTorch Dataset for the burned-area zarr dataset.

    Each sample is a dict keyed by modality name plus ``"firemask"``,
    ``"validity"``, and ``"bbox_id"``.

    Args:
        zarr_dir: Directory containing ``{bbox_id}.zarr`` stores.
        manifest_path: Manifest parquet written by build_zarr_dataset.py.
        modalities: Satellite modalities to load. Available: ``"s3olci"``.
        temporal_mode: ``"pre"``, ``"post"``, or ``"both"``.
        temporal_strategy: ``"fixed"``, ``"closest"``, ``"clearest"``,
            ``"closest_clear"``, ``"aggregate"``, or ``"variable"``.
        n_pre: Number of pre-event images to select.
        n_post: Number of post-event images to select.
        aggregate_fn: Reduction for ``"aggregate"`` strategy.
        max_cloud_frac: Maximum cloud fraction [0, 1].
        sample_ids: Optional explicit list of bbox_ids to include.
        _prebuilt_index: Pre-built index (skips manifest scan). Internal use only.
    """

    VALID_MODALITIES = frozenset({"s3olci"})

    def __init__(
        self,
        zarr_dir: str | Path,
        manifest_path: str | Path,
        modalities: list[str],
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
        n_pre: int = 1,
        n_post: int = 1,
        aggregate_fn: Literal["mean", "median", "max", "latest"] = "mean",
        max_cloud_frac: float = 1.0,
        thick_cloud_values: list[int] | None = None,
        return_cloudmask: bool = False,
        static_layers: list[str] | None = None,
        sample_ids: list[str] | None = None,
        require_fire: bool = False,
        band_indices: dict[str, list[int]] | None = None,
        _prebuilt_index: dict | None = None,
    ) -> None:
        self.zarr_dir = Path(zarr_dir)
        self.manifest_path = Path(manifest_path)
        self.modalities = [m.lower() for m in modalities]
        self.temporal_mode = temporal_mode
        self.temporal_strategy = temporal_strategy
        self.n_pre = n_pre
        self.n_post = n_post
        self.aggregate_fn = aggregate_fn
        self.max_cloud_frac = max_cloud_frac
        self.thick_cloud_values = frozenset(thick_cloud_values) if thick_cloud_values else frozenset()
        self.return_cloudmask = return_cloudmask
        self.static_layers = list(static_layers) if static_layers else []
        self.band_indices = band_indices or {}
        unknown = set(self.modalities) - self.VALID_MODALITIES
        if unknown:
            raise ValueError(f"Unknown modalities: {unknown}. Valid: {self.VALID_MODALITIES}")

        if _prebuilt_index is not None:
            self.index = _prebuilt_index
        else:
            self.index = _build_index(
                self.zarr_dir,
                self.manifest_path,
                self.modalities,
                self.temporal_mode,
                self.static_layers,
            )

        if sample_ids is not None:
            id_set = set(sample_ids)
            self.index = {k: v for k, v in self.index.items() if k in id_set}

        self.samples: list[str] = list(self.index.keys())

        if require_fire:
            self.samples = [bid for bid in self.samples if self._has_fire(self.index[bid]["zarr_path"])]

        _resolve_selections(
            self.index,
            self.modalities,
            self.temporal_mode,
            self.temporal_strategy,
            self.n_pre,
            self.n_post,
            self.max_cloud_frac,
            self.thick_cloud_values,
        )

    @staticmethod
    def _has_fire(zarr_path: Path) -> bool:
        try:
            root = zarr.open(str(zarr_path), mode="r")
            fm = np.asarray(root["firemask"]["data"])
            return bool((fm == 1).any())
        except Exception:
            return False

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        bbox_id = self.samples[idx]
        entry = self.index[bbox_id]
        root = zarr.open(str(entry["zarr_path"]), mode="r")
        result: dict = {"bbox_id": bbox_id}

        _flag_n_pre: int | None = None
        _flag_n_post: int | None = None
        for sensor in self.modalities:
            t_pre, t_post = self._get_t_indices(entry[sensor])
            if _flag_n_pre is None:
                _flag_n_pre, _flag_n_post = len(t_pre), len(t_post)
            if self.temporal_strategy == "aggregate":
                result[sensor] = self._aggregate(root, sensor, t_pre, t_post)
            else:
                t_indices = t_pre + t_post
                result[sensor] = torch.from_numpy(self._read(root, sensor, t_indices))
                times_arr = np.asarray(root[sensor]["time"][:])
                result[f"{sensor}_timestamps"] = torch.tensor(
                    [int(times_arr[t]) for t in t_indices], dtype=torch.int64
                )
            if self.return_cloudmask:
                cm = self._read_cloudmask(root, sensor, t_pre + t_post)
                if cm is not None:
                    result[f"{sensor}_cloudmask"] = torch.from_numpy(cm)

        if self.temporal_strategy != "aggregate" and _flag_n_pre is not None:
            result["pre_post_flag"] = torch.cat(
                [
                    torch.zeros(_flag_n_pre, dtype=torch.float32),
                    torch.ones(_flag_n_post, dtype=torch.float32),
                ]
            )

        result["firemask"] = torch.from_numpy(np.asarray(root["firemask"]["data"]).squeeze())
        result["validity"] = torch.from_numpy(np.asarray(root["validity"]["data"]).squeeze())

        for layer in self.static_layers:
            if layer in root:
                result[layer] = torch.from_numpy(np.asarray(root[layer]["data"]).squeeze())

        if entry["transforms"]:
            result["_transforms"] = entry["transforms"]

        return result

    def _get_t_indices(self, sensor_entry: dict) -> tuple[list[int], list[int]]:
        if self.temporal_strategy == "random":
            t_pre = random.sample(sensor_entry["pool_pre"], min(self.n_pre, len(sensor_entry["pool_pre"])))
            t_post = random.sample(sensor_entry["pool_post"], min(self.n_post, len(sensor_entry["pool_post"])))
            return t_pre, t_post
        return sensor_entry["t_pre"], sensor_entry["t_post"]

    def _read(self, root: zarr.Group, sensor: str, t_indices: list[int]) -> np.ndarray:
        """Read selected timesteps; returns (n, C, H, W).

        uint16 zarr arrays are upcast to int32 (PyTorch has no uint16 support).
        float32 zarr arrays are kept as float32.
        Applies band subsetting if band_indices is configured for this sensor.
        """
        data = root[sensor]["data"]
        out_dtype = np.float32 if np.issubdtype(data.dtype, np.floating) else np.int32
        arr = np.stack([np.asarray(data[t], dtype=out_dtype) for t in t_indices])
        if sensor in self.band_indices:
            arr = arr[:, self.band_indices[sensor], :, :]
        return arr

    @staticmethod
    def _read_cloudmask(root: zarr.Group, sensor: str, t_indices: list[int]) -> np.ndarray | None:
        """Read cloudmask for selected timesteps; returns (n, H, W) uint8 or None."""
        grp = root[sensor]
        if "cloudmask" not in grp:
            return None
        return np.stack([np.asarray(grp["cloudmask"][t]) for t in t_indices])

    def _aggregate(
        self,
        root: zarr.Group,
        sensor: str,
        t_pre: list[int],
        t_post: list[int],
    ) -> torch.Tensor:
        phases: list[np.ndarray] = []
        for t_indices in (t_pre, t_post):
            if not t_indices:
                continue
            data = self._read(root, sensor, t_indices).astype(np.float32)
            if self.aggregate_fn == "latest":
                phases.append(data[-1])
            else:
                fn = {"mean": np.mean, "median": np.median, "max": np.max}[self.aggregate_fn]
                phases.append(fn(data, axis=0))
        return torch.from_numpy(np.stack(phases))
