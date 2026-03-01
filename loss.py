import torch
import torch.nn as nn
import numpy as np


def build_loss(config, device):
    """
    Build the primary loss function from config.

    All output variables are prognostic (static variables are excluded from
    the model output).  ``prior_weights``, when provided, should have length
    equal to ``num_prognostic``.

    When ``uncertainty_loss`` is enabled, the loss combines prior weights
    (``prior_weights``) with learnable log-variance scaling.  The prior weights
    scale the entire per-variable loss (data term + regularizer), so they
    control gradient priority without shifting the learned variance equilibrium.

    Returns:
        criterion:   callable(output, target) -> (scalar_loss, per_var_loss_detached)
        log_vars:    nn.Parameter or None – learnable log-variance per prognostic
                     variable (non-None only when ``uncertainty_loss`` is enabled)
    """
    num_static = config.get("num_static", 0)
    num_forcing = config.get("num_forcing", 0)
    num_prognostic = config.get("num_prognostic", len(config["in_variables"]) - num_forcing - num_static)

    prior_weights = config.get("prior_weights", None)
    if prior_weights is not None:
        assert len(prior_weights) >= num_prognostic, (
            f"prior_weights length ({len(prior_weights)}) must be >= "
            f"num_prognostic ({num_prognostic})"
        )
        weights = torch.tensor(prior_weights[:num_prognostic], device=device)
    else:
        weights = torch.ones(num_prognostic, device=device)

    step_decay = None
    if "loss_step_decay" in config:
        step_decay = torch.tensor(
            [config["loss_step_decay"] ** i for i in range(config["steps"])],
            device=device,
        )

    uncertainty = config.get("uncertainty_loss", False)
    log_vars = None

    if uncertainty:
        init_log_vars = config.get("init_log_vars", None)
        if init_log_vars is not None:
            assert len(init_log_vars) >= num_prognostic, (
                f"init_log_vars length ({len(init_log_vars)}) must be >= "
                f"num_prognostic ({num_prognostic})"
            )
            log_vars = nn.Parameter(torch.tensor(init_log_vars[:num_prognostic], device=device, dtype=torch.get_default_dtype()))
        else:
            log_vars = nn.Parameter(torch.zeros(num_prognostic, device=device))

    loss_type = config["loss"]
    is_custom = loss_type in ("wmae", "wmse")

    if is_custom:
        def base_error(output, target):
            if loss_type == "wmae":
                return torch.abs(output - target)
            else:
                return torch.square(output - target)

        def criterion(output, target):
            err = base_error(output, target)

            if step_decay is not None:
                err = err * step_decay[:, None, None, None]

            # Per-variable loss: [C] (all output variables are prognostic)
            per_var = err.mean(dim=(0, 1, 3, 4))

            if uncertainty:
                precision = torch.exp(-log_vars)
                if loss_type == "wmse":
                    # Gaussian likelihood: 0.5 * (1/σ²) * err² + 0.5 * log(σ²)
                    # Prior weights scale the entire term to preserve
                    # the learned variance equilibrium (exp(s_i) = MSE_i).
                    scalar = (weights * (0.5 * precision * per_var + 0.5 * log_vars)).mean()
                else:
                    # Laplacian likelihood (MAE): (1/b) * |err| + log(b)
                    scalar = (weights * (precision * per_var + log_vars)).mean()
            else:
                scalar = (weights * per_var).sum()

            return scalar, per_var.detach()
    else:
        # PyTorch built-in loss (e.g., "HuberLoss", "SmoothL1Loss")
        loss_fn = getattr(nn, loss_type)(reduction="none")
        log_vars = None  # no learnable params for built-in losses

        def criterion(output, target):
            err = loss_fn(output, target)

            if step_decay is not None:
                err = err * step_decay[:, None, None, None]

            per_var = err.mean(dim=(0, 1, 3, 4))
            scalar = per_var.mean()

            return scalar, per_var.detach()

    return criterion, log_vars


def weighted_mse(output, target, weights):
    """Weighted MSE across variables. weights: [C] tensor."""
    w = weights[None, :, None, None]
    return (w * torch.square(output - target)).mean()


class PerceptualLoss(nn.Module):
    def __init__(self, num_layers, features, criterion):
        super().__init__()
        self.num_layers = num_layers
        self.features = features
        self.criterion = criterion

    def forward(self, pred, target):
        loss = 0.0
        _, pfeatures = self.features(pred)
        _, tfeatures = self.features(target)
        for pf, tf in zip(pfeatures, tfeatures):
            loss = loss + self.criterion(pf, tf)
        return loss
