"""Hierarchical YAML config loader.

Config files may declare a ``_base_`` list of YAML paths (relative to the
file itself) that are loaded and deep-merged first.  The current file is
merged on top, so it wins on every key.

Usage::

    cfg = load_config(["configs/experiment/baseline.yaml"])
    # or stack overrides from the CLI:
    cfg = load_config(["configs/experiment/baseline.yaml", "configs/experiment/my_exp.yaml"])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge *override* into *base* in-place (recursive), return *base*."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _load_single(path: Path) -> dict[str, Any]:
    """Load one YAML file, resolving ``_base_`` inheritance recursively."""
    raw: dict = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base_refs: list[str] = raw.pop("_base_", [])

    merged: dict = {}
    for ref in base_refs:
        _deep_merge(merged, _load_single(path.parent / ref))

    return _deep_merge(merged, raw)


def load_config(paths: list[str | Path]) -> dict[str, Any]:
    """Load and merge config files left-to-right (rightmost wins).

    Args:
        paths: Ordered list of YAML config paths.

    Returns:
        Single merged config dict.
    """
    merged: dict = {}
    for p in paths:
        _deep_merge(merged, _load_single(Path(p)))
    return merged
