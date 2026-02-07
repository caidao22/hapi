# Swin-Flood

A Swin Transformer V2 model for continental-scale flood forecasting over the contiguous United States (CONUS). The model predicts multiple hydrological and meteorological variables at 5 km resolution with 24-hour lead time, supporting autoregressive multi-step rollout for extended forecasts.

## Overview

Swin-Flood adapts the [Swin Transformer V2](https://arxiv.org/abs/2111.09883) architecture for gridded hydrological forecasting. Given a short history of input fields (e.g., river discharge, precipitation, soil moisture, temperature, and static terrain features), the model predicts the next time step for all prognostic variables. Multi-step forecasts are produced by feeding predictions back as inputs autoregressively.

Key features:
- **Multi-variable**: jointly predicts 10+ hydrological and meteorological fields
- **Gated attention**: optional gated self-attention mechanism
- **Flexible loss functions**: weighted MAE/MSE with prior weights, optional learnable uncertainty weighting, or any PyTorch built-in loss
- **Distributed training**: multi-GPU and multi-node training via PyTorch DDP and `torchrun`
- **Multi-step fine-tuning**: train single-step, then fine-tune for multi-step rollout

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
├── scripts/                 # PBS/job submission scripts
├── notebooks/               # Jupyter notebooks for analysis and case studies
├── environments/            # Conda environment files
└── data/                    # Auxiliary data (flood thresholds, etc.)
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd swin-flood

# Create environment (option A: pip)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Create environment (option B: conda)
conda env create -f environments/env_cuda11_8.yml
```

### Requirements

- Python 3.11+
- PyTorch 2.5+
- CUDA-capable GPU(s)
- See `requirements.txt` for full dependencies

## Configuration

Training is configured via YAML files in `config/`. Key fields:

```yaml
# Experiment
group: experiment_name
outdir: ./output_directory
hot_start: false          # Resume from checkpoint
fine_tune: false          # Fine-tune from a pretrained model

# Data
in_variables: [...]       # Input variable names
out_variables: [...]      # Output variable names
inputdir: /path/to/data
years: '2005-2024'
batch_size: 6
steps: 1                  # Number of autoregressive steps
history_size: 2           # Number of input time steps

# Loss
loss: wmae                # wmae, wmse, or PyTorch nn loss (e.g., HuberLoss)
num_static: 2             # Number of trailing static variables (e.g., DEM, upstream area)
prior_weights: [...]      # Per-variable prior weights (prognostic variables only)
# uncertainty_loss: true  # Optional: learnable per-variable uncertainty

# Model
parameters:
  model: swinv2
  patch_size: 2
  embed_dim: 132
  window_size: 8
  depths: '2 2 6'
  gated_attn: true
  epochs: 18000
  base_lr: 5e-05
  lr_scheduler_name: cosine
```

### Loss Configuration

The loss function excludes the last `num_static` variables (e.g., DEM, upstream area) from the loss computation. These are static fields that pass through unchanged during autoregressive rollout.

When `uncertainty_loss` is enabled, the model learns per-variable log-variance parameters that adaptively scale each variable's contribution to the loss. Prior weights (`prior_weights`) can be combined with uncertainty weighting — they scale the entire per-variable loss term (data + regularizer) so they control gradient priority without shifting the learned variance equilibrium.

| Option | Description |
|--------|-------------|
| `loss: wmae` | Weighted mean absolute error |
| `loss: wmse` | Weighted mean squared error |
| `loss: HuberLoss` | Any `torch.nn` loss class name |
| `prior_weights` | Per-variable prior weights (length = num prognostic variables) |
| `num_static` | Number of trailing static variables to exclude from loss |
| `uncertainty_loss: true` | Learnable per-variable uncertainty weighting |
| `loss_step_decay` | Exponential decay factor across autoregressive steps |

## Usage

### Single-GPU Training

```bash
python train.py --yaml_config config/singlestep_5km_24hr_12var.yaml
```

### Multi-GPU Training (single node)

```bash
torchrun --nproc_per_node=8 train.py --yaml_config config/singlestep_5km_24hr_12var.yaml
```

### Multi-Node Training

```bash
torchrun --nnodes=2 --nproc_per_node=8 \
    --rdzv-id=$JOB_ID --rdzv-backend=c10d --rdzv-endpoint=$MASTER_NODE \
    train.py --yaml_config config/singlestep_5km_24hr_12var.yaml
```

See `scripts/run_lcrc.sh` for a PBS job submission example.

### Inference

```python
from ruamel.yaml import YAML
from inference import inference

config_path = './config/singlestep_5km_24hr_12var.yaml'
with open(config_path) as f:
    config = YAML().load(f)
config["batch_size"] = 1

infer = inference(config, None, data_percentage_range=(90, 100))
predictions, targets, indices = infer.predict()
```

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

## Variables

The default 12-variable configuration. Note that variables 4–9 are atmospheric/land-surface forcing in the traditional hydrology sense, but are treated as prognostic here because the model predicts and autoregressively feeds them back:

| # | Variable | Type |
|---|----------|------|
| 0 | River discharge (24h) | Prognostic |
| 1 | Runoff water equivalent | Prognostic |
| 2 | Snow depth water equivalent | Prognostic |
| 3 | Soil wetness index | Prognostic |
| 4 | Runoff | Prognostic |
| 5 | Total precipitation | Prognostic |
| 6 | Total evaporation | Prognostic |
| 7 | Volumetric soil water (layer 1) | Prognostic |
| 8 | Surface solar radiation downwards | Prognostic |
| 9 | 2m temperature | Prognostic |
| 10 | DEM (elevation) | Static |
| 11 | Upstream area | Static |

## Checkpoints

Checkpoints are saved to `outdir` and contain:
- Model weights
- Optimizer state
- Normalization statistics (centers, scales)
- Best validation metric

The best model is saved separately as `model_best.pth.tar`.

## Acknowledgments

The Swin Transformer V2 implementation is based on the [official Microsoft implementation](https://github.com/microsoft/Swin-Transformer) by Ze Liu, licensed under the MIT License.