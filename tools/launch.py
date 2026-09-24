"""Train / evaluate the TMB-S3 models.

Usage
-----
Train::

    uv run tools/launch.py train configs/21_temporal_convlstm_segformer_both_subset.yaml --seed 17

Test (paper protocol, see scripts/train_and_test.sh)::

    uv run tools/launch.py test outputs/<run_name> \\
        -c outputs/<run_name>/checkpoints/epoch<NNN>-fire_dice<X>.ckpt \\
        --temporal-agg last_full --burnt-vote-threshold 0.5 \\
        --water-mask-key landcover --water-mask-value 7 8

Results are written to outputs/<run_name>/test/<checkpoint_stem>_<suffix>/results.csv.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import wandb
import yaml
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from bafep.callbacks import WandbTrainSampleLogger, WandbValSampleLogger
from bafep.config import load_config
from bafep.datamodule import BurnedAreaDataModule
from bafep.models import MiniSegFormer, TemporalContextModel, UNet2D, UPerNetConvNeXt
from bafep.modules import SupervisedModule
from bafep.transforms import (
    S3OLCIMeanTeacherTestTransform,
    S3OLCIMeanTeacherTransform,
    SampleTransform,
    make_deterministic,
)

_MODEL_REGISTRY = {
    "unet2d": UNet2D,
    "upernet_convnext": UPerNetConvNeXt,
    "mini_segformer": MiniSegFormer,
}

_TRANSFORM_REGISTRY = {
    "S3OLCIMeanTeacherTransform": S3OLCIMeanTeacherTransform,
}

_TEST_TRANSFORM_REGISTRY: dict[str, type] = {
    "S3OLCIMeanTeacherTransform": S3OLCIMeanTeacherTestTransform,
}


def _build_model(cfg: dict):
    model_cfg = dict(cfg["model"])
    model_type = model_cfg.pop("type")

    if model_type == "convlstm_unet2d":
        in_ch = model_cfg.pop("in_channels", 22)
        hidden_ch = model_cfg.pop("hidden_ch", 64)
        use_flag = model_cfg.pop("use_pre_post_flag", False)
        use_dn_flag = model_cfg.pop("use_day_night_flag", False)
        use_change = model_cfg.pop("use_change_features", False)
        backbone = UNet2D(
            in_channels=in_ch + hidden_ch + (in_ch if use_change else 0),
            base_ch=model_cfg.get("base_ch", 32),
            depth=model_cfg.get("depth", 3),
            num_classes=model_cfg.get("num_classes", 2),
        )
        return TemporalContextModel(
            backbone,
            in_channels=in_ch,
            hidden_ch=hidden_ch,
            use_pre_post_flag=use_flag,
            use_day_night_flag=use_dn_flag,
            use_change_features=use_change,
        )

    if model_type == "convlstm_segformer":
        in_ch = model_cfg.pop("in_channels", 22)
        hidden_ch = model_cfg.pop("hidden_ch", 64)
        use_flag = model_cfg.pop("use_pre_post_flag", False)
        use_dn_flag = model_cfg.pop("use_day_night_flag", False)
        use_change = model_cfg.pop("use_change_features", False)
        num_classes = model_cfg.pop("num_classes", 2)
        backbone = MiniSegFormer(
            in_channels=in_ch + hidden_ch + (in_ch if use_change else 0),
            num_classes=num_classes,
            **model_cfg,
        )
        return TemporalContextModel(
            backbone,
            in_channels=in_ch,
            hidden_ch=hidden_ch,
            use_pre_post_flag=use_flag,
            use_day_night_flag=use_dn_flag,
            use_change_features=use_change,
        )

    if model_type == "convlstm_upernet_convnext":
        in_ch = model_cfg.pop("in_channels", 22)
        hidden_ch = model_cfg.pop("hidden_ch", 64)
        use_flag = model_cfg.pop("use_pre_post_flag", False)
        use_dn_flag = model_cfg.pop("use_day_night_flag", False)
        use_change = model_cfg.pop("use_change_features", False)
        num_classes = model_cfg.pop("num_classes", 2)
        backbone = UPerNetConvNeXt(
            in_channels=in_ch + hidden_ch + (in_ch if use_change else 0),
            num_classes=num_classes,
            **model_cfg,
        )
        return TemporalContextModel(
            backbone,
            in_channels=in_ch,
            hidden_ch=hidden_ch,
            use_pre_post_flag=use_flag,
            use_day_night_flag=use_dn_flag,
            use_change_features=use_change,
        )

    return _MODEL_REGISTRY[model_type](**model_cfg)


def _build_transform(cfg: dict) -> SampleTransform | None:
    transform_cfg = cfg.get("transform")
    if not transform_cfg:
        return None
    transform_cfg = dict(transform_cfg)
    cls = _TRANSFORM_REGISTRY[transform_cfg.pop("type")]
    return cls(**transform_cfg)


def _build_test_transform(cfg: dict) -> SampleTransform | None:
    """Build a crop/augmentation-free transform for full-image test inference."""
    transform_cfg = cfg.get("transform")
    if not transform_cfg:
        return None
    transform_type = transform_cfg.get("type", "")
    cls = _TEST_TRANSFORM_REGISTRY.get(transform_type)
    if cls is None:
        return None
    kwargs = {}
    if transform_cfg.get("bands") is not None:
        kwargs["bands"] = transform_cfg["bands"]
    if transform_cfg.get("landcover_key") is not None:
        kwargs["landcover_key"] = transform_cfg["landcover_key"]
    if transform_cfg.get("stack_pre_post"):
        kwargs["stack_pre_post"] = True
    return cls(**kwargs)


def _build_datamodule(cfg: dict) -> BurnedAreaDataModule:
    return BurnedAreaDataModule(transform=_build_transform(cfg), **cfg["dataset"])


_MODULE_REGISTRY = {
    "supervised": SupervisedModule,
}


def _build_module(cfg: dict, model):
    module_cfg = dict(cfg["module"])
    cls = _MODULE_REGISTRY[module_cfg.pop("type")]
    return cls(student=model, **module_cfg)


def cmd_train(args) -> None:
    from lightning.pytorch import seed_everything

    cfg = load_config(args.configs)

    if args.seed is not None:
        seed_everything(args.seed, workers=True)

    now = datetime.now()
    base_name = cfg.get("experiment", {}).get("base_name", "run")
    seed_suffix = f"_seed{args.seed}" if args.seed is not None else ""
    # output_dir is created before wandb.init so we can pass dir= to it.
    # The full run name (with wandb hash) is set on the run object after init.
    output_dir = Path("outputs") / f"{now.strftime('%Y%m%d_%H%M')}_{base_name}{seed_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg.get("wandb", {})
    run = wandb.init(
        project=wandb_cfg.get("project", "burned-area-fep"),
        entity=wandb_cfg.get("entity"),
        config=cfg,
        dir=str(output_dir),
    )

    run.name = f"{now.strftime('%Y%m%d_%H%M')}_{base_name}{seed_suffix}_{run.id}"
    (output_dir / "config.yaml").write_text(
        yaml.dump(cfg, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    model = _build_model(cfg)
    datamodule = _build_datamodule(cfg)
    if args.overfit and datamodule.transform is not None:
        make_deterministic(datamodule.transform)
    module = _build_module(cfg, model)

    trainer_cfg = dict(cfg.get("trainer", {}))
    trainer_cfg.pop("early_stopping_patience", None)

    val_plot_cfg = cfg.get("val_plot", {})
    train_plot_cfg = cfg.get("train_plot", {})

    plot_callbacks = [
        WandbValSampleLogger(
            n_samples=val_plot_cfg.get("n_samples", 4),
            every_n_epochs=val_plot_cfg.get("every_n_epochs", 1),
        ),
        WandbTrainSampleLogger(
            n_samples=train_plot_cfg.get("n_samples", 4),
            every_n_epochs=train_plot_cfg.get("every_n_epochs", 1),
            max_timesteps=train_plot_cfg.get("max_timesteps", 8),
        ),
    ]

    if args.overfit:
        trainer_cfg["overfit_batches"] = 1
        callbacks = plot_callbacks
    else:
        callbacks = [
            ModelCheckpoint(
                dirpath=output_dir / "checkpoints",
                filename="epoch{epoch:03d}-fire_dice{val/fire_dice:.3f}",
                monitor="val/fire_dice",
                mode="max",
                save_last=True,
                auto_insert_metric_name=False,
            ),
            LearningRateMonitor(logging_interval="epoch"),
            *plot_callbacks,
        ]

    trainer = Trainer(
        logger=WandbLogger(experiment=run, save_dir=str(output_dir)),
        callbacks=callbacks,
        default_root_dir=str(output_dir),
        **trainer_cfg,
    )
    trainer.fit(module, datamodule)


def cmd_test(args) -> None:
    exp_dir = Path(args.exp_dir)
    cfg = load_config([exp_dir / "config.yaml"])

    ckpt_stem = Path(args.checkpoint).stem
    run_suffix = args.temporal_agg
    if args.tta:
        run_suffix += "_tta"
    if args.exclude_frames:
        run_suffix += f"_excl{'_'.join(str(f) for f in args.exclude_frames)}"
    if not args.mono_constraint:
        run_suffix += "_nomono"
    if args.burnt_vote_threshold > 0.0:
        run_suffix += f"_vote{args.burnt_vote_threshold:.2f}"
    test_subdir = args.test_subdir or (args.test_split if args.test_split else "test")
    output_dir = exp_dir / test_subdir / f"{ckpt_stem}_{run_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Crop size from training transform config — used for sliding-window inference.
    test_crop_size = cfg.get("transform", {}).get("size", 64)

    model = _build_model(cfg)
    # Full-image transform: same normalization as training, no crop/augmentation.
    test_transform = _build_test_transform(cfg)
    # Full images have variable spatial sizes — batch_size must be 1.
    dataset_cfg = {**cfg["dataset"], "batch_size": 1}
    if args.test_split is not None:
        dataset_cfg["test_split"] = args.test_split
    if args.temporal_mode is not None:
        dataset_cfg["test_temporal_mode"] = args.temporal_mode
    datamodule = BurnedAreaDataModule(transform=test_transform, **dataset_cfg)

    plot_rgb_indices = args.plot_rgb_indices or cfg.get("dataset", {}).get("plot_rgb_indices", [20, 16, 7])
    module_cls = _MODULE_REGISTRY[cfg["module"]["type"]]
    load_kwargs = {"student": model, "strict": False}
    module = module_cls.load_from_checkpoint(
        str(args.checkpoint),
        **load_kwargs,
        test_crop_size=test_crop_size,
        test_tta=args.tta,
        test_temporal_agg=args.temporal_agg,
        test_output_dir=str(output_dir / "plots") if args.store_predictions else None,
        test_plot_rgb_indices=list(plot_rgb_indices),
        test_results_path=str(output_dir / "results.csv"),
        test_exclude_frames=args.exclude_frames or None,
        test_apply_mono_constraint=args.mono_constraint,
        test_burnt_vote_threshold=args.burnt_vote_threshold,
        test_water_mask_key=args.water_mask_key,
        test_water_mask_value=args.water_mask_value,
    )

    trainer = Trainer(default_root_dir=str(output_dir))
    trainer.test(module, datamodule)


def main() -> None:
    parser = argparse.ArgumentParser(prog="launch.py", description="TMB-S3 training / evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train a model")
    train_p.add_argument(
        "configs",
        nargs="+",
        metavar="CONFIG",
        help="YAML config files, merged left-to-right (rightmost wins)",
    )
    train_p.add_argument(
        "--overfit",
        action="store_true",
        help="Overfit on a single batch (disables wandb, checkpointing, and early stopping)",
    )
    train_p.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="SEED",
        help="Global random seed (sets output dir suffix _seedN and calls seed_everything)",
    )
    train_p.set_defaults(func=cmd_train)

    test_p = sub.add_parser("test", help="Evaluate a trained model on the test split")
    test_p.add_argument(
        "exp_dir",
        metavar="EXP_DIR",
        help="Experiment folder containing config.yaml (results go to <exp_dir>/test/<checkpoint_stem>/)",
    )
    test_p.add_argument("-c", "--checkpoint", required=True, type=Path, help="Path to .ckpt file")
    test_p.add_argument(
        "--test-split",
        default=None,
        help="Override the manifest split used for evaluation (e.g. 'ood' or 'test')",
    )
    test_p.add_argument(
        "--test-subdir",
        dest="test_subdir",
        default=None,
        help="Override the output subdirectory name inside <exp_dir> "
        "(default: test-split name, or 'test' if no split override)",
    )
    test_p.add_argument(
        "--tta",
        action="store_true",
        help="Enable D4 test-time augmentation (8 rotations/mirrors averaged; ~8× slower)",
    )
    test_p.add_argument(
        "--temporal-agg",
        dest="temporal_agg",
        default="last",
        choices=["last", "last_full", "mean", "max"],
        help="How to aggregate predictions across timesteps in 2D mode "
        "(last=only last valid frame; last_full=all frames processed but "
        "only last prediction used for evaluation; mean/max=aggregated; default: last)",
    )
    test_p.add_argument(
        "--store-predictions",
        action="store_true",
        dest="store_predictions",
        help="Save RGB / GT / prediction plots to <exp_dir>/test/<checkpoint_stem>/plots/",
    )
    test_p.add_argument(
        "--exclude-frames",
        dest="exclude_frames",
        type=int,
        nargs="+",
        metavar="T",
        help="Frame indices (0-based) to skip during multi-frame aggregation "
        "(e.g. --exclude-frames 6 to drop a mislabelled frame)",
    )
    test_p.add_argument(
        "--no-mono-constraint",
        dest="mono_constraint",
        action="store_false",
        help="Disable the burnt-override pass; use raw mean/max logit aggregation",
    )
    test_p.add_argument(
        "--burnt-vote-threshold",
        dest="burnt_vote_threshold",
        type=float,
        default=0.0,
        metavar="PROB",
        help="When >0: apply the monotonicity override only where the MAX burnt "
        "probability across frames exceeds this value (e.g. 0.5 or 0.7). "
        "One clean frame cannot erase detections from other frames. "
        "0.0=original argmax-any behaviour (default: 0.0)",
    )
    test_p.add_argument(
        "--plot-rgb-indices",
        dest="plot_rgb_indices",
        type=int,
        nargs=3,
        metavar=("R", "G", "B"),
        default=None,
        help="Three band indices (0-based) to use for the false-color plot panel "
        "(e.g. --plot-rgb-indices 20 16 7 for S3OLCI SWIR false color). "
        "Overrides the value saved in the experiment config.",
    )
    test_p.add_argument(
        "--temporal-mode",
        dest="temporal_mode",
        default=None,
        choices=["pre", "post", "both"],
        help="Override dataset temporal_mode at test time "
        "(e.g. --temporal-mode both to include pre-event frames in last_full plots). "
        "Defaults to the value saved in the experiment config.",
    )
    test_p.add_argument(
        "--water-mask-key",
        dest="water_mask_key",
        default=None,
        metavar="KEY",
        help="Batch key of a static layer to use as a water mask "
        "(e.g. 'landcover'). Pixels matching --water-mask-value are "
        "forced to unburnt in the final prediction.",
    )
    test_p.add_argument(
        "--water-mask-value",
        dest="water_mask_value",
        type=int,
        nargs="+",
        default=[8],
        metavar="VAL",
        help="One or more pixel values to treat as non-burnable in --water-mask-key "
        "(e.g. --water-mask-value 7 8 for snow+water). Default: 8.",
    )
    test_p.set_defaults(func=cmd_test, mono_constraint=True)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
