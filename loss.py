import torch
import torch.nn as nn
import numpy as np


#: The loss forms whose criterion applies ``prior_weights``; the built-in-nn
#: branch below ignores them. The console table checks this before printing a
#: ``prior`` column.
CUSTOM_LOSSES = ("wmae", "wmse")


def prior_weight_array(config, num_prognostic):
    """Per-variable prior weights, as the criterion applies them.

    Absent means uniform. Never normalized, so they scale the objective as well
    as tilt it between variables. Single source: the criterion, the BSP term and
    the reported decomposition all read this.
    """
    prior_weights = config.get("prior_weights", None)
    if prior_weights is None:
        return np.ones(num_prognostic)
    assert len(prior_weights) >= num_prognostic, (
        f"prior_weights length ({len(prior_weights)}) must be >= "
        f"num_prognostic ({num_prognostic})"
    )
    return np.asarray(prior_weights[:num_prognostic], dtype=float)


def loss_total(parts):
    """The scalar a ``parts`` mapping adds up to.

    Callers sum through here rather than tracking the terms themselves, so a
    term added inside ``build_loss`` reaches the objective and the report
    together.
    """
    return sum(p.sum() for p in parts.values())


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
        criterion:   callable(output, target) -> (parts, per_var_detached).
                     ``parts`` maps a term name to its per-variable (C,)
                     contribution, already carrying every factor this criterion
                     applied -- prior weight, precision, the ``wmse`` ``0.5``,
                     and, on the branches that end in a mean over variables,
                     that mean's 1/C. (``wmae``/``wmse`` without uncertainty
                     ends in a *sum*, so no 1/C there -- see the branches
                     below.) The loss is ``loss_total(parts)``; callers may add
                     their own entries before summing.
                     ``per_var`` is the raw unweighted error, for reporting.
        log_vars:    nn.Parameter or None – learnable log-variance per prognostic
                     variable (non-None only when ``uncertainty_loss`` is enabled)
    """
    num_static = config.get("num_static", 0)
    num_forcing = config.get("num_forcing", 0)
    num_prognostic = config.get("num_prognostic", len(config["in_variables"]) - num_forcing - num_static)

    # dtype pinned: the array is float64, which would promote the loss scalar.
    weights = torch.tensor(
        prior_weight_array(config, num_prognostic),
        device=device, dtype=torch.get_default_dtype(),
    )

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
    is_custom = loss_type in CUSTOM_LOSSES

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
                # Gaussian (wmse): 0.5 * (1/σ²) * err² + 0.5 * log(σ²).
                # Laplacian (wmae): (1/b) * |err| + log(b) -- no halving.
                # Prior weights scale both terms, preserving the learned
                # variance equilibrium (exp(s_i) = MSE_i). The 1/C is the
                # criterion's mean over variables, folded in here so the parts
                # sum to the loss.
                half = 0.5 if loss_type == "wmse" else 1.0
                scale = weights * half / num_prognostic
                parts = {"data": scale * torch.exp(-log_vars) * per_var,
                         "reg": scale * log_vars}
            else:
                parts = {"data": weights * per_var}

            return parts, per_var.detach()
    else:
        # PyTorch built-in loss (e.g., "HuberLoss", "SmoothL1Loss")
        loss_fn = getattr(nn, loss_type)(reduction="none")
        log_vars = None  # no learnable params for built-in losses

        def criterion(output, target):
            err = loss_fn(output, target)

            if step_decay is not None:
                err = err * step_decay[:, None, None, None]

            per_var = err.mean(dim=(0, 1, 3, 4))

            return {"data": per_var / num_prognostic}, per_var.detach()

    return criterion, log_vars


def weighted_mse(output, target, weights):
    """Weighted MSE across variables. weights: [C] tensor."""
    w = weights[None, :, None, None]
    return (w * torch.square(output - target)).mean()


class BSPLoss(nn.Module):
    """Binned Spectral Power loss from Chakraborty & Akhtar (2025),
    "Binned Spectral Power Loss for Improved Prediction of Chaotic Systems"
    (https://arxiv.org/abs/2502.00472), Eq. 7:

        L_BSP(u, v) = (1 / (N_k C)) Σ_c Σ_i (1 - (E_u^bin(c,i)+ε)/(E_v^bin(c,i)+ε))²
        E_bin(c, i)  = (1/N_i) Σ_{k ∈ bin_i} λ_i · ½ |û_c(k)|²

    Computes a 2D rfft over (H, W), groups Fourier coefficients into ``n_bins``
    linearly-spaced isotropic bins by |k|, and penalises the relative energy
    gap per bin per channel. ``mask`` (H, W or C, H, W) is applied in physical
    space before the FFT so the spectrum reflects the in-domain field.
    """

    def __init__(self, H, W, n_bins=32, lambda_mode="ones", eps=1e-3, mask=None, form="ratio"):
        super().__init__()
        if lambda_mode not in ("ones", "k2"):
            raise ValueError(f"lambda_mode must be 'ones' or 'k2', got {lambda_mode!r}")
        if form not in ("ratio", "log"):
            raise ValueError(f"form must be 'ratio' or 'log', got {form!r}")
        # Full fft2 (not rfft2) so isotropic binning over |k| is symmetric
        # in kx — matches the reference impl at github.com/ISCLPurdue/bsp_chaos
        ky = torch.fft.fftfreq(H, d=1.0).abs()              # (H,)
        kx = torch.fft.fftfreq(W, d=1.0).abs()              # (W,)
        kmag = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)  # (H, W)

        kmax = float(kmag.max().item())
        edges = torch.linspace(0.0, kmax, n_bins + 1)
        bin_idx = torch.bucketize(kmag.flatten(), edges[1:-1].contiguous())
        bin_idx = bin_idx.clamp_(0, n_bins - 1)             # (H*W,)

        N_i = torch.zeros(n_bins, dtype=torch.float32)
        N_i.scatter_add_(0, bin_idx, torch.ones_like(bin_idx, dtype=torch.float32))
        N_i.clamp_(min=1.0)

        lam = torch.ones_like(kmag) if lambda_mode == "ones" else kmag ** 2

        self.register_buffer("bin_idx", bin_idx)            # (H*W,)
        self.register_buffer("N_i", N_i)                    # (n_bins,)
        self.register_buffer("lam", lam)                    # (H, W)
        if mask is not None:
            mask = mask.to(torch.get_default_dtype())
            if mask.dim() == 2:
                mask = mask[None, None, None]               # (1,1,1,H,W)
            elif mask.dim() == 3:
                mask = mask[None, None]                     # (1,1,C,H,W)
            self.register_buffer("mask", mask)
        else:
            self.mask = None
        self.n_bins = n_bins
        self.eps = eps
        self.form = form
        self._H = H
        self._W = W

    def _binned_power(self, x):
        # x: (B, T, C, H, W) — typically T=1 in train.py.
        if self.mask is not None:
            x = x * self.mask
        F = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")   # (B, T, C, H, W)
        E = 0.5 * (F.real ** 2 + F.imag ** 2) * self.lam
        B, T, C, H, Wf = E.shape
        E_flat = E.reshape(B * T * C, H * Wf)
        idx = self.bin_idx.unsqueeze(0).expand(B * T * C, -1)
        out = torch.zeros(B * T * C, self.n_bins, device=E.device, dtype=E.dtype)
        out.scatter_add_(1, idx, E_flat)
        return (out / self.N_i).view(B, T, C, self.n_bins)

    def forward(self, pred, target):
        """Returns per-prognostic-channel BSP loss, shape (C,). Train.py
        weights it by ``prior_weights`` and ``bsp_loss_weight`` before adding
        to the MSE/Huber term — keeps composition explicit."""
        Eu = self._binned_power(pred)
        Ev = self._binned_power(target)
        if self.form == "log":
            # Symmetric in pred/target — bounded gradient regardless of how
            # mismatched Eu/Ev are at the start of fine-tuning. The ratio form
            # below explodes when Eu >> Ev on near-empty target bins.
            term = (torch.log(Eu + self.eps) - torch.log(Ev + self.eps)) ** 2
        else:
            ratio = (Eu + self.eps) / (Ev + self.eps)
            term = (1.0 - ratio) ** 2
        return term.mean(dim=(0, 1, 3))                     # average over B, T, bins


def build_bsp_loss(config, device, mask=None, grid_size=None):
    """Construct a ``BSPLoss`` from config when ``fine_tune`` is on and
    ``bsp_loss_weight > 0``. Returns ``(module, weight)`` or ``(None, 0.0)``.

    ``mask`` should be the prognostic-channel mask tensor (C, H, W) or a
    single (H, W) CONUS mask. ``grid_size`` is ``(H, W)`` — required when
    ``mask`` is None.
    """
    if not config.get("fine_tune", False):
        return None, 0.0
    weight = float(config.get("bsp_loss_weight", 0.0))
    if weight <= 0.0:
        return None, 0.0
    if mask is not None:
        H, W = mask.shape[-2], mask.shape[-1]
    elif grid_size is not None:
        H, W = grid_size
    else:
        raise ValueError("build_bsp_loss requires mask or grid_size to determine H, W")
    module = BSPLoss(
        H, W,
        n_bins=int(config.get("bsp_n_bins", 32)),
        lambda_mode=config.get("bsp_lambda_mode", "ones"),
        eps=float(config.get("bsp_eps", 1e-3)),
        mask=mask,
        form=config.get("bsp_form", "ratio"),
    ).to(device)
    return module, weight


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
