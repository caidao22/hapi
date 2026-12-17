# Hapi

A Swin Transformer V2 model for gridded hydrological forecasting. The current codebase supports metadata-first variable schemas, role-aware inputs (prognostic / forcing / static), role-aware patch embedding, and checkpoint remapping under variable-set evolution.

## Overview

Hapi adapts the [Swin Transformer V2](https://arxiv.org/abs/2111.09883) architecture for gridded hydrological forecasting. Given a short history of input fields (e.g., river discharge, precipitation, soil moisture, temperature, and static terrain features), the model predicts the next time step for all prognostic variables. Multi-step forecasts are produced by feeding predictions back as inputs autoregressively.

Key features:
- **Metadata-first variable schema**: configs define variables with explicit roles, normalization, and optional per-target loss metadata
- **Multi-variable**: jointly predicts hydrological and meteorological fields with configurable prognostic / forcing / static splits
- **Gated attention**: optional gated self-attention mechanism
- **Role-aware patch embedding**: optional role-aware patch embedding keeps prognostic / forcing / static branches separate before fusion
- **Flexible loss functions**: weighted MAE/MSE with prior weights, optional learnable uncertainty weighting, or any PyTorch built-in loss
- **Distributed training**: multi-GPU and multi-node training via PyTorch DDP and `torchrun`
- **Multi-step fine-tuning**: train single-step, then fine-tune for multi-step rollout
- **Checkpoint remapping**: baseline and role-aware paths can remap checkpoints when variables are added, removed, reordered, or reclassified

## Project Structure

```
├── train.py                 # Training loop (single- and multi-step)
├── inference.py             # Inference and evaluation
├── loss.py                  # Loss functions (weighted MAE/MSE, uncertainty, perceptual)
├── dataloader.py            # Dataset and DataLoader utilities
├── distributed.py           # Distributed training setup (DDP)
├── lr_scheduler.py          # Learning rate schedulers (cosine, step)
├── vis.py                   # Visualization utilities
├── models/
│   └── swin_transformer_v2.py   # Swin Transformer V2 model
├── config/                  # YAML configuration files
├── scripts/                 # Job submission examples
├── notebooks/               # Jupyter notebooks for analysis and case studies
├── environments/            # Conda environment files
└── data/                    # Preprocessing scripts (masks, flood thresholds)
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd hapi

# Create environment (option A: uv, reproduces the locked versions)
uv sync

# Create environment (option B: conda)
conda env create -f environments/env_cuda11_8.yml
```

### Requirements

- Python 3.11+
- PyTorch 2.10, pinned in `pyproject.toml` (`torch_compile` is on by default and requires it; 2.13 fails)
- CUDA-capable GPU(s)
- See `pyproject.toml` for the full dependency set; `uv.lock` pins exact versions

## Tests

```bash
python -m unittest discover -s tests -t .
```

The suite is plain `unittest`, so there is no test dependency to install. It
builds its own fixtures in temporary directories: no GPU, no checkpoints and
no input data are needed, and it finishes in about a second.

## Configuration

Training is configured via YAML files in `config/`. The preferred format is the metadata-first `variables:` schema:

```yaml
# Experiment
group: experiment_name
outdir: ./output_directory
hot_start: false
fine_tune: false

# Data
variables:
  - name: river_discharge_in_the_last_24_hours
    role: prognostic
    norm: log1p
    target: true
    init_log_var: -4.66
    prior_weight: 5.0
  - name: runoff
    role: forcing
    norm: log1p
  - name: dem
    role: static
    norm: std
inputdir: /path/to/data
file_label: '2005-2024'
batch_size: 6
steps: 1
history_size: 2

# Loss
loss: wmae
uncertainty_loss: true

# Model
parameters:
  model: swinrope
  role_aware_patch_embed: true
  patch_size: 2
  embed_dim: 192
  window_size: 8
  depths: '1 2 4'
  gated_attn: true
  epochs: 2000
  base_lr: 5e-04
  lr_scheduler_name: cosine
```

During config normalization, variables are reordered as `prognostic -> forcing -> static`, and the code derives:
- `in_variables`
- `num_prognostic`
- `num_forcing`
- `num_static`
- `out_variables`
- `custom_norm`
- `init_log_vars`
- `prior_weights`

Legacy flat configs are still readable by the code, but the repository configs have been migrated to `variables:`.

### Variable Roles

- `prognostic`: predicted by the model and fed back autoregressively during rollout
- `forcing`: input-only dynamic variables; ground truth is supplied at each step during rollout
- `static`: input-only static context fields (for example DEM or upstream area)

Only prognostic targets should define `init_log_var` and `prior_weight`.

### Loss Configuration

The loss function is applied only to prognostic target variables. Static inputs are excluded from the loss, and forcing variables are never predicted unless they are explicitly marked prognostic in the config.

When `uncertainty_loss` is enabled, the model learns per-variable log-variance parameters that adaptively scale each variable's contribution to the loss. Prior weights (`prior_weights`) can be combined with uncertainty weighting — they scale the entire per-variable loss term (data + regularizer) so they control gradient priority without shifting the learned variance equilibrium.

| Option | Description |
|--------|-------------|
| `loss: wmae` | Weighted mean absolute error |
| `loss: wmse` | Weighted mean squared error |
| `loss: HuberLoss` | Any `torch.nn` loss class name |
| `prior_weights` | Derived from per-target `prior_weight` metadata when using `variables:` |
| `num_static` | Derived from the number of `role: static` variables |
| `uncertainty_loss: true` | Learnable per-variable uncertainty weighting |
| `loss_step_decay` | Exponential decay factor across autoregressive steps |
| `dt` | Sampling stride in dataset steps (default 1); `dt: 3` makes each model step 3 days on daily data. Inference uses `inference_dt`, falling back to `dt` |

### Role-Aware Patch Embed

Set `parameters.role_aware_patch_embed: true` to enable the role-aware challenger. This frontend keeps prognostic, forcing, and static channels in separate branches until after role-specific patch projection, then fuses them before the Swin backbone.

This works for both:
- `parameters.model: swinv2`
- `parameters.model: swinrope`

## Usage

### Single-GPU Training

```bash
python train.py --yaml_config config/conus_5km_24hr_12var_small.yaml
```

### Multi-GPU Training (single node)

```bash
torchrun --nproc_per_node=8 train.py --yaml_config config/conus_5km_24hr_12var_small.yaml
```

### Multi-Node Training

```bash
torchrun --nnodes=2 --nproc_per_node=8 \
    --rdzv-id=$JOB_ID --rdzv-backend=c10d --rdzv-endpoint=$MASTER_NODE \
    train.py --yaml_config config/conus_5km_24hr_12var_small.yaml
```

Any launcher must export `HAPI_OPTIMIZE_DDP=0` — at any node count — when
`torch_compile` is on; DDPOptimizer's graph split crashes inductor's
partitioner. `scripts/run_multigpu.sh` is a minimal batch-scheduler example;
`scripts/run_lcrc.sh` is the PBS job script used for the runs in this repo.
It picks a config by `VARIANT`, derives the node count from the PBS
nodefile, and exports that variable before launching `torchrun`.

### Inference

```python
from config_utils import load_yaml_config, normalize_variable_config, validate_variable_config
from inference import inference

config = load_yaml_config('./config/conus_5km_24hr_12var_small.yaml')
config = validate_variable_config(normalize_variable_config(config))
config["batch_size"] = 1

# Test slice comes from splits.test_range in the YAML config.
infer = inference(config, None)
infer.evaluate()  # writes evaluation_metrics.csv + daily_prognostics.nc to outdir
```

`evaluate()` is the only inference entry point. It writes each prognostic as
`{var}_pred` / `{var}_target` at every rollout lead in physical units, plus the
persistence and GloFAS discharge baselines. If the GloFAS return-level files are
absent it skips the flood-detection metrics and still writes the continuous
metrics and the prediction fields.

See `notebooks/analysis.ipynb` and `notebooks/case_study.ipynb` for detailed examples.

### Resuming Training

Set `hot_start: true` in the config to resume from the latest checkpoint in `outdir`.

### Fine-Tuning

For multi-step fine-tuning from a single-step pretrained model:

```yaml
hot_start: false
fine_tune: true
pretraindir: ./path/to/pretrained/model
steps: 3  # fine-tune for 3-step rollout
```

When `modelonly=True` restore is used for fine-tuning, checkpoints can be remapped when variable schemas change.

Supported remapping today:
- baseline patch embed (`patch_embed.proj`): add / remove / reorder variables
- role-aware patch embed: add / remove / reorder / reclassify variables across prognostic / forcing / static

Output-side remapping is name-based for prognostic targets. If a variable becomes prognostic but was not prognostic in the old checkpoint, its output head is initialized from the old prognostic average.

## Variables

The repository now contains two main 12-variable schema families:
- legacy-baseline style: 10 prognostic + 2 static
- role-aware FM style: 4 prognostic + 6 forcing + 2 static

Some migrated configs changed both format and task definition. In particular, several `*_small`, `*_medium`, `*_large`, `*_sweep`, and role-aware configs now use the 4+6+2 role-aware setup rather than the older 10+0+2 setup. Those runs are valid head-to-head comparisons within the new schema family, but they are not directly comparable to older 10-target experiments without accounting for the task change.

The current foundation-model direction is the role-aware split:

| # | Variable | Type |
|---|----------|------|
| 0 | River discharge (24h) | Prognostic |
| 1 | Runoff water equivalent | Prognostic |
| 2 | Snow depth water equivalent | Prognostic |
| 3 | Soil wetness index | Prognostic |
| 4 | Runoff | Forcing |
| 5 | Total precipitation | Forcing |
| 6 | Total evaporation | Forcing |
| 7 | Volumetric soil water (layer 1) | Forcing |
| 8 | Surface solar radiation downwards | Forcing |
| 9 | 2m temperature | Forcing |
| 10 | DEM (elevation) | Static |
| 11 | Upstream area | Static |

## Checkpoints

Checkpoints are saved to `outdir` and contain:
- Model weights
- Optimizer state
- Variable schema metadata (`in_variables`, `num_prognostic`, `num_forcing`, `num_static`)
- Best validation metric

The best model is saved separately as `model_best.pth.tar`.

## License

Hapi is released under the MIT License; see [LICENSE](LICENSE). Copyright © 2026, UChicago Argonne, LLC.

## Acknowledgments

The Swin Transformer V2 implementation is based on the [official Microsoft implementation](https://github.com/microsoft/Swin-Transformer) by Ze Liu, licensed under the MIT License; see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
