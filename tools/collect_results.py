#!/usr/bin/env python3
"""Aggregate test results into the paper's Table I.

Reads ``outputs/<timestamp>_<base_name>_seed<S>/test/<ckpt>_last_full_vote0.50/results.csv``
(one row per test bbox plus a ``MEAN`` row) and reports burned-class F1 / IoU (x100),
mean ± sample std over seeds:

* per bbox:  mean over the 118 test bboxes;
* per event: bboxes averaged within each EMSR activation, then over the 50 events.

When a config/seed pair was run more than once, the most recent run with a test result is used.

Usage::

    uv run tools/collect_results.py [--outputs outputs] [--csv table1.csv]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

PROTOCOL = "_last_full_vote0.50"
RUN_RE = re.compile(r"^\d{8}_\d{4}_(?P<base>.+)_seed(?P<seed>\d+)$")


def per_run_scores(csv: Path) -> dict[str, float]:
    df = pd.read_csv(csv)
    df = df[df.bbox_id != "MEAN"]
    event = df.bbox_id.str.split("-").str[0]
    ev = df.groupby(event)[["f1_burnt", "iou_burnt"]].mean()
    return {
        "f1_bbox": 100 * df.f1_burnt.mean(),
        "iou_bbox": 100 * df.iou_burnt.mean(),
        "f1_event": 100 * ev.f1_burnt.mean(),
        "iou_event": 100 * ev.iou_burnt.mean(),
        "n_bbox": len(df),
        "n_event": len(ev),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--csv", type=Path, default=None, help="Optional path for the aggregated table")
    args = parser.parse_args()

    runs: dict[tuple[str, int], Path] = {}
    for run_dir in sorted(args.outputs.iterdir()):  # timestamp prefix -> newest last
        m = RUN_RE.match(run_dir.name)
        tests = sorted(run_dir.glob(f"test/*{PROTOCOL}/results.csv"))
        if m and tests:
            runs[(m["base"], int(m["seed"]))] = tests[-1]

    rows = [{"config": base, "seed": seed, **per_run_scores(csv)} for (base, seed), csv in runs.items()]
    per_seed = pd.DataFrame(rows).sort_values(["config", "seed"])
    metrics = ["f1_bbox", "iou_bbox", "f1_event", "iou_event"]
    table = per_seed.groupby("config").agg(
        n_seeds=("seed", "count"),
        **{f"{k}_mean": (k, "mean") for k in metrics},
        **{f"{k}_std": (k, "std") for k in metrics},  # pandas std = sample std (ddof=1)
    )
    table = table[["n_seeds"] + [f"{k}_{s}" for k in metrics for s in ("mean", "std")]]

    pd.set_option("display.width", 250)
    print(table.round(2).to_string())
    if args.csv is not None:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()
