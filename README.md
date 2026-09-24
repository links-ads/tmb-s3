# TMB-S3: Temporal Modelling for Burn Scars on Sentinel-3

Code for the paper Temporal Modelling for Burn Scars on Sentinel-3: burned-area segmentation from Sentinel-3 OLCI time series on 246 European wildfire activations of the Copernicus Emergency Management Service (CEMS). It compares spatial (2D) and temporal (ConvLSTM, "3D") variants of three backbones (U-Net, SegFormer, ConvNeXt–UPerNet), with post-fire-only and pre- and post-fire inputs, on all 21 OLCI bands and on a 5-band subset.

- **Dataset:** [HuggingFace](https://huggingface.co/datasets/links-ads/tmb-s3)
- **Pretrained models:** [HuggingFace](https://huggingface.co/links-ads/tmb-s3-models)

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). PyTorch is installed from the
CUDA 12.8 wheel index (edit `[tool.uv.sources]` in `pyproject.toml` for another CUDA version).

```bash
uv sync
```

Training logs to [Weights &amp; Biases](https://wandb.ai). Run `wandb login` first, or set
`WANDB_MODE=offline` to log locally.

## Data

Download the dataset into `data/tmb-s3/` (or edit `zarr_dir` / `manifest_path` in the configs):

```bash
hf download links-ads/tmb-s3 --repo-type dataset --local-dir data/tmb-s3
```

```
data/tmb-s3/
├── manifest.parquet          one row per bounding box (bbox_id, split, event_time, ...)
└── data/
    ├── EMSR457-1-1.zarr/     one zarr store per bounding box
    │   ├── s3olci/           data (T, 21, H, W) at 300 m, time, prefix (0 = pre, 1 = post), cloudmask
    │   ├── firemask/         CEMS burned-area delineation at 10 m (0 / 1)
    │   ├── validity/         CEMS analysed area at 10 m (1 = labelled)
    │   └── landcover/        ESA WorldCover at 10 m, class index = WorldCover code / 10
    └── ...
```

The 10 m layers are resampled to the OLCI grid when loaded: a 300 m pixel is burned if any
10 m pixel inside it is burned, and pixels outside the analysed area get label 255 (ignored).

The `split` column of the manifest defines train / val / test (146 / 50 / 50 events,
517 / 135 / 118 bounding boxes).

## Reproducing Table I

Each of the 24 configurations in `configs/` is trained with seeds 17, 42 and 127:

```bash
# one run: train, then test the best checkpoint with the paper protocol
bash scripts/train_and_test.sh configs/21_temporal_convlstm_segformer_both_subset.yaml 17

# all 72 runs, then aggregate
bash scripts/run_all.sh
uv run tools/collect_results.py
```

Each run trains for 100 epochs (about 1.5–2 h on one A100). The checkpoint with the highest
validation burned-class F1 is kept for testing. `tools/collect_results.py` reports burned-class
F1 and IoU (×100) as mean ± sample standard deviation over the seeds, both per bounding box and
per event (bboxes are averaged within each event first).

| Prefix                    | Model                                          | Input                                                                     |
| ------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------- |
| `10_`, `11_`, `12_` | 2D U-Net, SegFormer, ConvNeXt–UPerNet         | post-fire only: last post-fire frame                                      |
| `13_`                   | 2D, same backbones                             | pre- and post-fire: bi-temporal early fusion                              |
| `20_`, `21_`, `22_` | ConvLSTM + U-Net, SegFormer, ConvNeXt–UPerNet | full sequence, post-fire only (`post`) or pre- and post-fire (`both`) |

`_all` configs use the 21 OLCI bands; `_subset` configs use Oa21, Oa17, Oa08, Oa06 and Oa04.
WorldCover is appended as one extra input channel in every configuration.

- **2D, post-fire only:** each frame goes through the backbone independently; the loss and
  the evaluation use only the last post-fire frame.
- **2D early fusion:** the pre-fire frame and the last post-fire frame are concatenated along
  channels (2 × bands + WorldCover: 43 or 11 channels).
- **ConvLSTM:** the whole sequence is processed recurrently; the prediction at the last frame
  is scored.

### Test protocol

`scripts/train_and_test.sh` runs:

```bash
uv run tools/launch.py test <run_dir> -c <best_ckpt> \
  --temporal-agg last_full --burnt-vote-threshold 0.5 \
  --water-mask-key landcover --water-mask-value 7 8
```

It runs full-image sliding-window inference (64 × 64 windows, stride 32) and scores the
prediction of the last frame with a 0.5 probability threshold. WorldCover snow/ice (7) and
permanent-water (8) pixels are set to unburned. Per-bbox metrics go to
`<run_dir>/test/<ckpt>_last_full_vote0.50/results.csv`.

## Pretrained models

Four SegFormer models are released: 2D bi-temporal early fusion and ConvLSTM with the pre- and
post-fire sequence, each with all bands and with the band subset.

| Model folder | Model | Bands | Seed | Test F1 | Test IoU |
|---|---|---|---|---|---|
| `segformer_2d_earlyfusion_all` | 2D SegFormer, bi-temporal early fusion | 21 | 42 | 66.01 | 57.43 |
| `segformer_2d_earlyfusion_subset` | 2D SegFormer, bi-temporal early fusion | 5 | 42 | 65.83 | 56.83 |
| `convlstm_segformer_prepost_all` | ConvLSTM + SegFormer, pre- and post-fire | 21 | 17 | 68.41 | 59.29 |
| `convlstm_segformer_prepost_subset` | ConvLSTM + SegFormer, pre- and post-fire | 5 | 127 | 69.45 | 59.81 |

Burned-class F1 and IoU (×100) on the 118 test bounding boxes, with the test protocol above.
Each configuration was trained with 3 seeds; the released weights are those of the seed with
the highest test F1, so these scores are above the means over seeds reported in the paper
(65.50, 65.73, 67.64 and 68.24 F1).

```bash
hf download links-ads/tmb-s3-models --local-dir models
uv run tools/launch.py test models/convlstm_segformer_prepost_subset \
  -c models/convlstm_segformer_prepost_subset/model.ckpt \
  --temporal-agg last_full --burnt-vote-threshold 0.5 \
  --water-mask-key landcover --water-mask-value 7 8
```

Each model folder has its `config.yaml`, so `launch.py test` works on it like on a training
run. The same weights are also provided as `model.safetensors`.

## Qualitative figure

The figure of the paper uses the two released ConvLSTM models:

```bash
uv run tools/make_qualitative_figure.py \
  --ckpt-all    models/convlstm_segformer_prepost_all/model.ckpt \
  --ckpt-subset models/convlstm_segformer_prepost_subset/model.ckpt
```

## Repository layout

```
configs/           the 24 experiment configurations of Table I
scripts/           train + test one run; reproduce all runs
tools/launch.py    training and evaluation entry point
tools/collect_results.py, tools/make_qualitative_figure.py
src/bafep/
  dataset/         zarr dataset and temporal frame selection
  datamodule/      Lightning datamodule, variable-length collation
  transforms/      normalisation, cropping, band subset, early fusion (StackPrePost)
  models/          U-Net, MiniSegFormer, ConvNeXt–UPerNet, ConvLSTM wrapper
  modules/         supervised training / sliding-window evaluation (SupervisedModule)
  losses/          weighted BCE
```

## Citation

TBD

## License

MIT, see `LICENSE`.
