<div align="center">

# Hapi

**A Swin Transformer V2 model for gridded river discharge and flood forecasting**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
![Domain: CONUS 5 km](https://img.shields.io/badge/domain-CONUS%205%20km-2E8B57)

<img src="assets/conus_forecast_demo.png" alt="Hapi 72-hour river discharge forecast over CONUS for 20 to 23 June 2024: initial state, Hapi forecast, reference, and 2-year flood hit/miss map with F1 0.84" width="90%">

<sub>A 72-hour Hapi forecast issued on 20 June 2024 (b) and the reference discharge (c). Panel (d) scores the forecast against 2-year return-level flood exceedances (F1 = 0.84).</sub>

</div>

## Overview

Hapi forecasts river discharge and related land-surface states over the contiguous United States on a 5 km daily grid. From the previous two days of gridded fields (discharge, soil and snow states, precipitation, evaporation, radiation and temperature) and static terrain, it predicts the next day. Longer forecasts feed each prediction back in as the next input (autoregressive rollout).

The backbone is a U-Net-style [Swin Transformer V2](https://arxiv.org/abs/2111.09883) with gated attention and 2D rotary position embeddings.

### Features

- Each variable is declared as *prognostic* (predicted and fed back), *forcing* (prescribed input at every step) or *static* (terrain and drainage).
- The loss is the mean absolute error of the prognostic targets, weighted by learned per-variable scales (a Laplacian form of the uncertainty weighting of Kendall et al., 2018).
- Models are trained single-step first, then fine-tuned on rollouts of randomized depth.
- Training runs on multiple GPUs and nodes with PyTorch DDP, `torchrun` and `torch.compile`.
- Evaluation reports continuous skill metrics and flood-detection scores at GloFAS return levels, alongside persistence and GloFAS baselines.

## Quick start

```bash
git clone https://github.com/caidao22/hapi.git
cd hapi
uv sync                                   # installs the locked environment

python -m unittest discover -s tests -t . # CPU-only, no data needed

# Pretrain (edit inputdir / outdir in the config first)
python train.py --yaml_config config/conus_5km_24hr_12var_small_v2.yaml

# Evaluate the best checkpoint on the config's test range
python run_eval.py config/conus_5km_24hr_12var_small_v2.yaml
```

## Installation

Install with [uv](https://docs.astral.sh/uv/), which reproduces the exact versions in `uv.lock`:

```bash
uv sync
```

Requirements:

- Python 3.11+
- PyTorch 2.10 (pinned in `pyproject.toml`). `torch.compile` is on by default, and with PyTorch 2.13.0 the compiled model crashes in the attention kernel; eager mode works. To use another version, set `parameters.torch_compile: false`.
- One or more CUDA GPUs for training and inference

### Tests

```bash
python -m unittest discover -s tests -t .
```

The tests use plain `unittest`, so there is nothing extra to install. They build their own fixtures in temporary directories and need no GPU, checkpoints or input data.

## Data

Hapi trains on daily fields regridded to a 512 × 1152 grid (about 5 km) over CONUS:

| Role | Variables | Source |
|---|---|---|
| Prognostic | River discharge, runoff water equivalent, snow water equivalent, soil wetness index | GloFAS reanalysis |
| Forcing | Total runoff, precipitation, evaporation, soil water in layer 1, solar radiation, 2 m air temperature | ERA5-Land |
| Static | Surface elevation, upstream drainage area | DEM; GloFAS v4.0 |

The paper's configs train on 2005 through 2022, validate on 2023 and test on 2024.

### Preparing the dataset

The ERA5-Land inputs are available from the [Copernicus Climate Change Service](https://cds.climate.copernicus.eu), and the GloFAS reanalysis from the [GloFAS portal](https://global-flood.emergency.copernicus.eu). The upstream drainage area is distributed with the GloFAS v4.0 auxiliary data.

1. Regrid the raw GRIB files into per-variable `.npy` arrays:

   ```bash
   export HAPI_DATA_ROOT=/path/to/processed   # output root
   export HAPI_ERA5_DIR=/path/to/ERA5-Land    # <var>/<var>_<year>.grib
   export HAPI_GLOFAS_DIR=/path/to/GloFAS     # <var>/<var>_<year>.grib

   python data/data_preprocess_512_1152.py --output_dir conus_5km --date_range 2005-2024
   ```

   Each path can also be passed as an argument (`--data_root`, `--era5_dir`, `--glofas_dir`). The static fields are read from the working directory: `USGS_5KM_DEM.csv` and `uparea_glofas_v4_0.nc`. Skip either with `--skip_dem` or `--skip_uparea`.

2. Build the land mask used by training and inference:

   ```bash
   python data/build_dataset_masks.py --inputdir $HAPI_DATA_ROOT/conus_5km
   ```

3. Optionally, add flood thresholds for the flood-detection metrics. These scripts download the GloFAS v4 return levels and cut them to the model grid:

   ```bash
   python data/download_glofas_flood_thresholds.py   # writes ./glofas_aux_data
   python data/preprocess_glofas_flood_thresholds.py --input-dir glofas_aux_data
   ```

   Without these files, evaluation still writes the continuous metrics and the forecast fields.

Point `inputdir` in your config at the processed folder.

## Training

```bash
# Single GPU
python train.py --yaml_config config/conus_5km_24hr_12var_small_v2.yaml

# One node, 8 GPUs
export HAPI_OPTIMIZE_DDP=0
torchrun --nproc_per_node=8 train.py --yaml_config config/conus_5km_24hr_12var_small_v2.yaml

# Multiple nodes
export HAPI_OPTIMIZE_DDP=0
torchrun --nnodes=2 --nproc_per_node=8 \
    --rdzv-id=$JOB_ID --rdzv-backend=c10d --rdzv-endpoint=$MASTER_NODE \
    train.py --yaml_config config/conus_5km_24hr_12var_small_v2.yaml
```

> [!IMPORTANT]
> Export `HAPI_OPTIMIZE_DDP=0` for every multi-GPU run while `torch_compile` is on (the default), at any node count. Without it, DDPOptimizer's graph split crashes inductor's partitioner.

`scripts/` has example batch jobs. `run_multigpu.sh` is a minimal single-node launcher for the pretraining config. The `run_lcrc*.sh` scripts are the PBS jobs we use on Argonne's LCRC cluster. They pick a config by `VARIANT`, count nodes from the PBS nodefile and launch `torchrun`; you will need to adapt them for your own cluster.

### Pretraining and fine-tuning

1. Pretrain single-step (`steps: 1`), for example with `config/conus_5km_24hr_12var_small_v2.yaml`.
2. Fine-tune that checkpoint on multi-step rollouts, for example with `config/conus_5km_24hr_12var_small_multistepfinetune.yaml`:

   ```yaml
   fine_tune: true
   pretraindir: ./path/to/pretrained/run
   steps: 3          # rollout depth drawn uniformly from 1 to 3
   ```

The learned loss scales are frozen during fine-tuning. Set `hot_start: true` to resume a run from the latest checkpoint in `outdir`. Resuming also restores the optimizer state, so the variable schema must not change.

## Evaluation

Evaluation needs a trained checkpoint. The pretrained weights and auxiliary data will be released separately; a link will be added here.

```bash
CUDA_VISIBLE_DEVICES=0 python run_eval.py config/conus_5km_24hr_12var_small_multistepfinetune.yaml
```

Or from Python:

```python
from config_utils import load_yaml_config, normalize_variable_config, validate_variable_config
from inference import inference

config = validate_variable_config(normalize_variable_config(
    load_yaml_config("config/conus_5km_24hr_12var_small_multistepfinetune.yaml")))
config["batch_size"] = 1

infer = inference(config, None)
infer.evaluate()   # uses splits.test_range from the config
```

`evaluate()` loads `model_best.pth.tar` from `outdir` and writes two files there:

- `evaluation_metrics.csv`: skill per variable and lead time, plus flood-detection scores when thresholds are available
- `daily_prognostics.nc`: daily fields at every lead, in physical units. Discharge is stored as `hapi_discharge`, `persistence_discharge` and `target_discharge` (plus `glofas_discharge` when the baseline is available), and the other prognostics as `{var}_pred` and `{var}_target`

`evaluate_splits.py` computes per-subset metrics from those NetCDFs. The notebooks in `notebooks/` contain analysis and case-study plots.

## Configuration

Each run is one YAML file in `config/`. Variables are declared with their role and normalization:

```yaml
variables:
  - name: river_discharge_in_the_last_24_hours
    role: prognostic
    norm: log1p
    target: true
    init_log_var: -4.24
    prior_weight: 1.0
  - name: runoff
    role: forcing
    norm: log1p
  - name: dem
    role: static
    norm: std

inputdir: /path/to/conus_5km
file_label: '2005-2024'
splits:
  train_range: ['2005-01-01', '2022-12-31']
  val_range:   ['2023-01-01', '2023-12-31']
  test_range:  ['2024-01-01', '2024-11-01']

batch_size: 6
steps: 1
history_size: 2
loss: wmae
uncertainty_loss: true

parameters:
  model: swinrope
  patch_size: 2
  embed_dim: 192
  window_size: 8
  depths: '1 2 4'
  gated_attn: true
  epochs: 6000
  base_lr: 5e-04
  lr_scheduler_name: cosine
```

Variables are reordered as prognostic, forcing, static, and the channel counts, normalization list and per-target loss settings are derived from the list. Only prognostic targets take `init_log_var` and `prior_weight`.

<details>
<summary><b>Variable roles</b></summary>

| Role | Predicted? | During rollout |
|---|---|---|
| `prognostic` | Yes | The prediction is fed back as the next input |
| `forcing` | No | The observed value is supplied at each step |
| `static` | No | A fixed spatial field (for example DEM or upstream area) |

The loss covers prognostic targets only.

</details>

<details>
<summary><b>Loss options</b></summary>

| Option | Description |
|---|---|
| `loss: wmae` | Weighted mean absolute error |
| `uncertainty_loss: true` | Learn a log-scale per variable that weights its loss term |
| `prior_weight` (per variable) | Fixed multiplier on that variable's loss term; 1 for every variable in the paper |

</details>

<details>
<summary><b>Model options</b></summary>

- `parameters.model: swinrope`: Swin Transformer V2 blocks with 2D rotary position embeddings
- `parameters.gated_attn: true`: gated attention

</details>

## Repository layout

```
├── train.py                  # Training loop (single- and multi-step)
├── inference.py              # Inference and evaluation
├── run_eval.py               # Evaluate a trained checkpoint
├── evaluate_splits.py        # Per-subset metrics from saved forecasts
├── loss.py                   # Weighted losses and uncertainty weighting
├── dataloader.py             # Dataset, normalization and physical bounds
├── input_data.py             # Loading the per-variable arrays
├── config_utils.py           # Config loading, normalization and validation
├── checkpointing.py          # Checkpoint files, rotation and resume
├── distributed.py            # DDP setup
├── lr_scheduler.py           # Learning-rate schedules
├── vis.py                    # Plotting helpers
├── train_sweep*.py           # Weights & Biases hyperparameter sweeps
├── models/                   # Swin Transformer V2 and RoPE variants
├── config/                   # Example YAML configs
├── data/                     # Preprocessing, masks and flood thresholds
├── scripts/                  # Example batch job scripts
├── notebooks/                # Analysis and case-study notebooks
└── tests/                    # CPU-only unit tests
```
