"""Transforms for the burned-area dataset sample dicts.

Each transform accepts and returns a ``dict[str, Any]`` sample as produced by
:class:`~baseg.dataset.BurnedAreaDataset`.  Tensor values have shapes:

* modality (e.g. ``"s2l2a"``): ``(T, C, H, W)``
* mask (e.g. ``"firemask"``, ``"validity"``): ``(H, W)``
* ``"bbox_id"``: ``str``
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


class SampleTransform:
    """Base class for transforms operating on sample dicts.

    Subclass this to create transforms compatible with jsonargparse's
    ``class_path``/``init_args`` instantiation in LightningCLI configs.
    """

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class Compose(SampleTransform):
    """Apply a sequence of transforms to a sample dict."""

    def __init__(self, transforms: list[SampleTransform]) -> None:
        self.transforms = transforms

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for t in self.transforms:
            sample = t(sample)
        return sample


class ApplyValidityMask(SampleTransform):
    """Set mask pixels to ignore_index where validity == 0.

    Args:
        mask_key: Key of the segmentation mask to modify (default: ``"firemask"``).
        validity_key: Key of the validity mask (default: ``"validity"``).
        ignore_index: Value written to invalid pixels (default: 255).
    """

    def __init__(
        self,
        mask_key: str = "firemask",
        validity_key: str = "validity",
        ignore_index: int = 255,
        remove_validity: bool = True,
    ) -> None:
        self.mask_key = mask_key
        self.validity_key = validity_key
        self.ignore_index = ignore_index
        self.remove_validity = remove_validity

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result = dict(sample)
        if self.validity_key in sample and self.mask_key in sample:
            mask = sample[self.mask_key].clone()
            mask[sample[self.validity_key] == 0] = self.ignore_index
            result[self.mask_key] = mask
            if self.remove_validity:
                del result[self.validity_key]
        return result


class SampleRandomCrop(SampleTransform):
    """Randomly crop all spatial tensors in the sample dict consistently.

    A crop region of ``size × size`` is sampled uniformly within the spatial
    extent of ``primary_modality``.  For other modalities whose spatial
    dimensions differ (e.g. S3OLCI, VIIRS), the crop region is scaled
    proportionally so that the same geographic area is extracted.

    Args:
        size: Crop size in pixels, applied to the primary modality.
        primary_modality: Key of the high-resolution modality used to derive
            the crop coordinates (default: ``"s2l2a"``).
    """

    def __init__(
        self,
        size: int,
        primary_modality: str = "s2l2a",
        focus_key: str | None = None,
        focus_prob: float = 1.0,
        scale_range: tuple[float, float] | None = None,
        categorical_keys: tuple[str, ...] = (),
        deterministic: bool = False,
    ) -> None:
        self.size = size
        self.primary = primary_modality
        self.focus_key = focus_key
        self.focus_prob = focus_prob
        self.scale_range = scale_range
        self.categorical_keys = set(categorical_keys)
        self.deterministic = deterministic

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        primary = sample[self.primary]
        if primary.dim() == 4:
            H, W = primary.shape[-2], primary.shape[-1]
        elif primary.dim() == 3:
            H, W = primary.shape[-2], primary.shape[-1]
        else:
            raise ValueError(f"Primary modality '{self.primary}' must be 3-D or 4-D, got {primary.dim()}-D")

        if H < self.size or W < self.size:
            raise ValueError(
                f"Primary modality spatial size ({H}×{W}) is smaller than crop size ({self.size}). "
                "Consider reducing the crop size or using padding."
            )

        # If a focus_key is provided, center the crop on a random valid pixel.
        # Falls back to a fully random crop if no valid pixels are found.
        if self.deterministic:
            i = (H - self.size) // 2
            j = (W - self.size) // 2
        else:
            i = int(torch.randint(0, H - self.size + 1, (1,)).item())
            j = int(torch.randint(0, W - self.size + 1, (1,)).item())
        if (
            not self.deterministic
            and self.focus_key is not None
            and self.focus_key in sample
            and (self.focus_prob >= 1.0 or torch.rand(1).item() < self.focus_prob)
        ):
            focus = sample[self.focus_key]
            valid = torch.nonzero(focus > 0)  # (N, 2): rows of (row, col)
            if len(valid) > 0:
                idx = int(torch.randint(0, len(valid), (1,)).item())
                cy, cx = int(valid[idx, 0]), int(valid[idx, 1])
                i = max(0, min(cy - self.size // 2, H - self.size))
                j = max(0, min(cx - self.size // 2, W - self.size))

        result: dict[str, Any] = {}
        for key, value in sample.items():
            if not isinstance(value, Tensor):
                result[key] = value
                continue

            if value.dim() == 4:  # (T, C, H', W')
                h, w = value.shape[-2], value.shape[-1]
            elif value.dim() == 3:  # (T, H', W') — e.g. cloudmask
                h, w = value.shape[-2], value.shape[-1]
            elif value.dim() == 2:  # (H', W') — masks
                h, w = value.shape
            else:
                result[key] = value
                continue

            if h == H and w == W:
                # Same resolution as primary: apply the exact crop
                if value.dim() == 4:
                    result[key] = value[:, :, i : i + self.size, j : j + self.size]
                elif value.dim() == 3:
                    result[key] = value[:, i : i + self.size, j : j + self.size]
                else:
                    result[key] = value[i : i + self.size, j : j + self.size]
            else:
                # Different resolution: proportional crop then resize.
                # Use affine transforms when available (stored by the dataset as
                # "_transforms") so that the geographic origin offset between
                # modalities is accounted for — pixel-ratio alone ignores this.
                transforms = sample.get("_transforms") or {}
                pt = transforms.get(self.primary)  # primary affine [a,b,c,d,e,f,...]
                tt = transforms.get(key)  # target affine
                if (
                    pt
                    and tt
                    and pt[1] == 0
                    and pt[3] == 0  # north-up only
                    and tt[1] == 0
                    and tt[3] == 0
                    and tt[0] != 0
                    and tt[4] != 0
                ):
                    # row' = (f_p - f_t)/e_t  +  row * e_p/e_t
                    # col' = (c_p - c_t)/a_t  +  col * a_p/a_t
                    scale_h = pt[4] / tt[4]
                    scale_w = pt[0] / tt[0]
                    offset_h = (pt[5] - tt[5]) / tt[4]
                    offset_w = (pt[2] - tt[2]) / tt[0]
                    i_raw = offset_h + i * scale_h
                    j_raw = offset_w + j * scale_w
                else:
                    scale_h = h / H
                    scale_w = w / W
                    i_raw = i * scale_h
                    j_raw = j * scale_w
                h_ = max(1, round(self.size * scale_h))
                w_ = max(1, round(self.size * scale_w))
                i_ = int(max(0, min(i_raw, h - h_)))
                j_ = int(max(0, min(j_raw, w - w_)))
                if value.dim() == 4:
                    # Multi-resolution modality: keep native crop size
                    result[key] = value[:, :, i_ : i_ + h_, j_ : j_ + w_]
                elif value.dim() == 3:
                    # (T, H, W) temporal mask: keep native crop size
                    result[key] = value[:, i_ : i_ + h_, j_ : j_ + w_]
                else:
                    # 2-D mask: proportional crop only.
                    # Categorical maps are resized here with nearest-neighbour to
                    # preserve class indices.  Binary masks are left at native
                    # crop size; use ResampleMask afterwards to downsample them.
                    cropped = value[i_ : i_ + h_, j_ : j_ + w_]
                    if key in self.categorical_keys:
                        result[key] = (
                            torch.nn.functional.interpolate(
                                cropped.float().unsqueeze(0).unsqueeze(0),
                                size=(self.size, self.size),
                                mode="nearest",
                            )
                            .squeeze(0)
                            .squeeze(0)
                            .to(value.dtype)
                        )
                    else:
                        result[key] = cropped

        return result


class SampleRandomFlip(SampleTransform):
    """Randomly flip all spatial tensors horizontally and/or vertically.

    Each axis is flipped independently with probability ``p``.  Works on
    tensors of any dimensionality ≥ 2 (H and W are always the last two axes).
    Non-tensor entries in the sample dict are passed through unchanged.

    Args:
        p: Probability of flipping along each axis (default 0.5).
    """

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        flip_h = torch.rand(1).item() < self.p
        flip_v = torch.rand(1).item() < self.p
        if not flip_h and not flip_v:
            return sample
        result: dict[str, Any] = {}
        for key, value in sample.items():
            if not isinstance(value, Tensor) or value.dim() < 2:
                result[key] = value
                continue
            if flip_h:
                value = torch.flip(value, [-1])
            if flip_v:
                value = torch.flip(value, [-2])
            result[key] = value
        return result


class SampleRandomRotate90(SampleTransform):
    """Randomly rotate all spatial tensors by a multiple of 90 degrees.

    Works on tensors of any dimensionality ≥ 2.  Non-tensor entries are
    passed through unchanged.

    Args:
        p: Probability of applying a rotation (default 0.75).  When applied,
           each of 90°, 180°, 270° is equally likely.
    """

    def __init__(self, p: float = 0.75) -> None:
        self.p = p

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if torch.rand(1).item() >= self.p:
            return sample
        k = int(torch.randint(1, 4, (1,)).item())  # 1, 2, or 3 × 90°
        result: dict[str, Any] = {}
        for key, value in sample.items():
            if not isinstance(value, Tensor) or value.dim() < 2:
                result[key] = value
                continue
            result[key] = torch.rot90(value, k, dims=[-2, -1])
        return result


class BandSelect(SampleTransform):
    """Select a subset of spectral bands from one modality tensor.

    The temporal dimension (if present) is preserved.

    Args:
        modality: Sample dict key to apply the selection to.
        indices: Band indices to keep (0-based, applied along the C axis).
    """

    def __init__(self, modality: str, indices: list[int]) -> None:
        self.modality = modality
        self.indices = indices

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result = dict(sample)
        if self.modality in sample:
            t = sample[self.modality]
            if t.dim() == 4:  # (T, C, H, W)
                result[self.modality] = t[:, self.indices, :, :]
            elif t.dim() == 3:  # (C, H, W)
                result[self.modality] = t[self.indices, :, :]
        return result


class StackPrePost(SampleTransform):
    """Early fusion: stack the last pre-event and last post-event frames along C.

    Turns a ``(T, C, H, W)`` sequence into a single ``(1, 2C, H, W)`` frame
    ``[pre ‖ post]`` so a 2D backbone sees both acquisitions at once.  The
    pre-event frame is the last one with ``flag == 0``; the post-event frame
    is the last frame of the sequence (the one aligned with the final GT).
    The flag and timestamp keys are reduced to the kept post-event step.

    Args:
        modality: Sample dict key of the ``(T, C, H, W)`` sequence.
        flag_key: Key of the ``(T,)`` pre/post flag (0 = pre, 1 = post).
    """

    def __init__(self, modality: str = "s3olci", flag_key: str = "pre_post_flag") -> None:
        self.modality = modality
        self.flag_key = flag_key

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result = dict(sample)
        frames = sample[self.modality]
        flag = sample.get(self.flag_key)
        if flag is None or not (flag == 0).any() or flag[-1] != 1:
            raise ValueError(f"StackPrePost needs at least one pre-event and a final post-event frame ({flag=})")
        pre_idx = int(torch.nonzero(flag == 0)[-1].item())
        result[self.modality] = torch.cat([frames[pre_idx], frames[-1]], dim=0).unsqueeze(0)
        result[self.flag_key] = flag[-1:]
        ts_key = f"{self.modality}_timestamps"
        if ts_key in sample:
            result[ts_key] = sample[ts_key][-1:]
        return result


class Normalize(SampleTransform):
    """Normalize modality tensors using pre-computed per-modality statistics.

    Args:
        stats: Mapping from modality key to ``(mean, std)`` where each is a
            list of per-channel floats.  Only modalities present in *stats*
            are normalized; all others pass through unchanged.
    """

    def __init__(self, stats: dict[str, tuple[list[float], list[float]]]) -> None:
        self._stats: dict[str, tuple[Tensor, Tensor]] = {}
        for key, (mean, std) in stats.items():
            m = torch.tensor(mean, dtype=torch.float32)
            s = torch.tensor(std, dtype=torch.float32)
            self._stats[key] = (m, s)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in sample.items():
            if key not in self._stats or not isinstance(value, Tensor):
                result[key] = value
                continue

            mean, std = self._stats[key]
            t = value.float()

            if t.dim() == 4:  # (T, C, H, W)
                m = mean.view(1, -1, 1, 1)
                s = std.view(1, -1, 1, 1)
            elif t.dim() == 3:  # (C, H, W)
                m = mean.view(-1, 1, 1)
                s = std.view(-1, 1, 1)
            else:
                result[key] = value
                continue

            result[key] = (t - m) / s

        return result


class ConcatStaticLayer(SampleTransform):
    """Append a static (H, W) layer as an extra channel to a modality tensor.

    The static layer is expected to be 2-D ``(H, W)`` after ``SampleRandomCrop``
    has already resized it to match the primary modality's spatial size.

    Args:
        source_key: Sample dict key of the static layer (e.g. ``"landcover"``).
        target_key: Sample dict key of the modality to append to (e.g. ``"s3olci"``).
        scale: Optional divisor applied to the static layer before concatenation
            so that its value range is comparable to normalised inputs.
            Example: ``scale=11.0`` maps WorldCover classes 1–11 to [~0.09, 1.0].
        remove_source: Remove the source key from the sample after concatenation
            (default ``True``).
    """

    def __init__(
        self,
        source_key: str = "landcover",
        target_key: str = "s3olci",
        scale: float | None = None,
        remove_source: bool = True,
    ) -> None:
        self.source_key = source_key
        self.target_key = target_key
        self.scale = scale
        self.remove_source = remove_source

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result = dict(sample)
        if self.source_key not in sample or self.target_key not in sample:
            return result

        static = sample[self.source_key].float()  # (H, W)
        if self.scale is not None:
            static = static / self.scale

        target = sample[self.target_key]

        if target.dim() == 3:  # (C, H, W)
            result[self.target_key] = torch.cat([target, static.unsqueeze(0)], dim=0)
        elif target.dim() == 4:  # (T, C, H, W) — broadcast static across time
            static_t = static.unsqueeze(0).unsqueeze(0).expand(target.shape[0], 1, -1, -1)
            result[self.target_key] = torch.cat([target, static_t], dim=1)
        else:
            return result
        if self.remove_source:
            del result[self.source_key]
        return result


# ── Pre-built experiment transform pipelines ─────────────────────────────────
#
# jsonargparse (used by LightningCLI) cannot instantiate nested class_path/init_args
# inside a Compose.transforms list.  These named classes expose only simple
# primitive parameters so that a single class_path + flat init_args works.


class S3OLCIMeanTeacherTransform(SampleTransform):
    """Crop → Augment → ApplyValidityMask → Normalize for Mean Teacher with S3OLCI.

    Unlike :class:`S3OLCIFinetuneTransform`, the temporal dimension is **not**
    squeezed so that the full acquisition sequence is preserved for the Mean
    Teacher module.  The cloudmask key is also preserved so the module can use
    it for pseudo-label anchoring.

    Args:
        size:  Spatial crop size in S3OLCI pixels (default 64 ≈ 19 km at 300 m).
        bands: Optional list of 0-based band indices to select.  Uses all 21
               bands when ``None``.  Remember to set ``in_channels`` in the
               model config to ``len(bands)``.
        stack_pre_post: Early fusion — replace the sequence with a single
               ``[pre ‖ last post]`` frame (see :class:`StackPrePost`).  Model
               ``in_channels`` becomes ``2 * n_bands (+1 landcover)``.
    """

    _MEAN = [
        3952.4,
        3863.7,
        3636.6,
        3373.9,
        3240.3,
        3003.0,
        2891.2,
        2983.6,
        3008.1,
        3014.4,
        3104.4,
        3592.3,
        1267.1,
        2032.8,
        3276.7,
        3624.6,
        3790.5,
        3798.3,
        2881.4,
        1482.8,
        3923.9,
    ]
    _STD = [
        1787.9,
        1839.8,
        1952.7,
        2078.6,
        2088.0,
        2065.4,
        2144.9,
        2300.5,
        2334.1,
        2345.2,
        2296.1,
        2349.1,
        970.7,
        1439.9,
        2160.1,
        2345.7,
        2391.9,
        2390.7,
        1988.2,
        1421.1,
        2360.5,
    ]

    def __init__(
        self,
        size: int = 64,
        bands: list[int] | None = None,
        landcover_key: str | None = None,
        focus_key: str | None = "firemask",
        augmentations: list[SampleTransform] | None = None,
        stack_pre_post: bool = False,
    ) -> None:
        mean = [self._MEAN[i] for i in bands] if bands is not None else self._MEAN
        std = [self._STD[i] for i in bands] if bands is not None else self._STD
        cat_keys: tuple[str, ...] = (landcover_key,) if landcover_key is not None else ()
        # ResampleMask runs first so the firemask is in S3OLCI pixel space before
        # SampleRandomCrop — this makes focus_key coordinates valid (no S2→S3 mismatch).
        steps: list[SampleTransform] = [
            ResampleMask("firemask", "s3olci"),
            ResampleMask("validity", "s3olci"),
            SampleRandomCrop(
                size,
                primary_modality="s3olci",
                categorical_keys=cat_keys,
                focus_key=focus_key,
                focus_prob=0.5,
            ),
            SampleRandomFlip(p=0.5),
            SampleRandomRotate90(p=0.75),
            ApplyValidityMask(),
        ]
        if bands is not None:
            steps.append(BandSelect("s3olci", bands))
        if augmentations:
            steps.extend(augmentations)
        steps.append(Normalize({"s3olci": (mean, std)}))
        if stack_pre_post:
            steps.append(StackPrePost("s3olci"))
        if landcover_key is not None:
            steps.append(
                ConcatStaticLayer(
                    source_key=landcover_key,
                    target_key="s3olci",
                    scale=11.0,
                )
            )
        self._pipeline = Compose(steps)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        return self._pipeline(sample)


class ResizeToMatch(SampleTransform):
    """Resize a 2-D static layer to match the spatial size of a reference modality.

    Needed for test-time transforms where no crop step has aligned resolutions.

    Args:
        source_key:    Key of the ``(H', W')`` tensor to resize.
        reference_key: Key whose last two dims give the target ``(H, W)``.
        mode:          Interpolation mode passed to ``F.interpolate``
                       (default ``"nearest"`` to preserve categorical values).
    """

    def __init__(
        self,
        source_key: str,
        reference_key: str,
        mode: str = "nearest",
    ) -> None:
        self.source_key = source_key
        self.reference_key = reference_key
        self.mode = mode

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result = dict(sample)
        if self.source_key not in sample or self.reference_key not in sample:
            return result
        ref = sample[self.reference_key]
        src = sample[self.source_key]
        H, W = ref.shape[-2], ref.shape[-1]
        if src.shape[-2] == H and src.shape[-1] == W:
            return result
        resized = (
            torch.nn.functional.interpolate(
                src.float().unsqueeze(0).unsqueeze(0),
                size=(H, W),
                mode=self.mode,
            )
            .squeeze(0)
            .squeeze(0)
            .to(src.dtype)
        )
        result[self.source_key] = resized
        return result


class ResampleMask(SampleTransform):
    """Resample a binary mask to match the spatial size of a reference modality.

    Uses area-average interpolation followed by a >0 threshold: any fine-
    resolution burned pixel within a coarse pixel marks it as burned.
    Passes through unchanged when resolutions already match.

    Args:
        mask_key:      Key of the ``(H', W')`` binary mask (default: ``"firemask"``).
        reference_key: Key whose last two dims give the target ``(H, W)``.
    """

    def __init__(self, mask_key: str = "firemask", reference_key: str = "s3olci") -> None:
        self.mask_key = mask_key
        self.reference_key = reference_key

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        result = dict(sample)
        if self.mask_key not in sample or self.reference_key not in sample:
            return result
        mask = sample[self.mask_key]
        ref = sample[self.reference_key]
        H, W = ref.shape[-2], ref.shape[-1]
        if mask.shape[-2] == H and mask.shape[-1] == W:
            return result
        resampled = (
            torch.nn.functional.interpolate(
                mask.float().unsqueeze(0).unsqueeze(0),
                size=(H, W),
                mode="area",
            )
            .squeeze(0)
            .squeeze(0)
        )
        result[self.mask_key] = resampled.gt(0).to(mask.dtype)
        return result


class S3OLCIMeanTeacherTestTransform(SampleTransform):
    """Test-time counterpart to :class:`S3OLCIMeanTeacherTransform`.

    Applies ApplyValidityMask → [BandSelect] → Normalize → [ConcatStaticLayer]
    on the **full image** — no crop, no augmentation.  Pass this as the
    datamodule transform when running ``trainer.test()`` so the module receives
    complete images and can do sliding-window inference internally.

    Args:
        bands:          Optional 0-based band indices (same as training).
        landcover_key:  Optional static-layer key (same as training).
        stack_pre_post: Early fusion, same as training.
    """

    _MEAN = S3OLCIMeanTeacherTransform._MEAN
    _STD = S3OLCIMeanTeacherTransform._STD

    def __init__(
        self,
        bands: list[int] | None = None,
        landcover_key: str | None = None,
        stack_pre_post: bool = False,
    ) -> None:
        mean = [self._MEAN[i] for i in bands] if bands is not None else list(self._MEAN)
        std = [self._STD[i] for i in bands] if bands is not None else list(self._STD)
        steps: list[SampleTransform] = [
            ResampleMask("firemask", "s3olci"),
            ResampleMask("validity", "s3olci"),
            ApplyValidityMask(),
        ]
        if bands is not None:
            steps.append(BandSelect("s3olci", bands))
        steps.append(Normalize({"s3olci": (mean, std)}))
        if stack_pre_post:
            steps.append(StackPrePost("s3olci"))
        if landcover_key is not None:
            steps.append(
                ResizeToMatch(
                    source_key=landcover_key,
                    reference_key="s3olci",
                )
            )
            steps.append(
                ConcatStaticLayer(
                    source_key=landcover_key,
                    target_key="s3olci",
                    scale=11.0,
                    remove_source=False,
                )
            )
        self._pipeline = Compose(steps)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        return self._pipeline(sample)


# ── Dev utilities ─────────────────────────────────────────────────────────────


def make_deterministic(transform: SampleTransform) -> None:
    """Disable all stochastic behaviour in a transform tree (in-place).

    - ``SampleRandomCrop`` → fixed center crop.
    - ``SampleRandomFlip``, ``SampleRandomRotate90``, ``SampleRandomScale``
      → ``p = 0`` (never applied).
    - ``Compose`` and transforms that wrap a ``_pipeline`` are recursed into.
    """
    if isinstance(transform, Compose):
        for t in transform.transforms:
            make_deterministic(t)
    if isinstance(transform, SampleRandomCrop):
        transform.deterministic = True
    if hasattr(transform, "p"):
        transform.p = 0.0
    if hasattr(transform, "_pipeline"):
        make_deterministic(transform._pipeline)


# ── Pre-built normalization statistics ────────────────────────────────────────


# ── VIIRS normalization statistics ────────────────────────────────────────────
# Computed from 100 zarr files.
# Interleaved layout: day channels [0:5] + night channels [5:7].
