#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.optim as optim
import timeit
import numpy as np
import argparse
import math
import os
import random
import wandb

import checkpointing as ckpt
from lr_scheduler import build_scheduler
from dataloader import (get_train_val_dataloaders, build_bound_params,
                        format_variable_summary, short_var_name,
                        VAR_NAME_W)
from input_data import load_input_data
from config_utils import (
    load_yaml_config,
    normalize_variable_config,
    parse_splits,
    save_yaml_config,
    validate_variable_config,
)

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from distributed import (
    DistributedSetup,
    ismain,
    barrier,
)

from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from models.swin_transformer_v2 import SwinTransformerV2
from loss import (build_loss, loss_total, PerceptualLoss, build_bsp_loss,
                  prior_weight_array, CUSTOM_LOSSES)

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32 = True

print_summary = True


def _schema_metadata(config):
    return {
        "in_variables": list(config["in_variables"]),
        "num_prognostic": int(config["num_prognostic"]),
        "num_forcing": int(config.get("num_forcing", 0)),
        "num_static": int(config.get("num_static", 0)),
    }


def _check_resume_schema(state, config, modelfile):
    """Raise unless ``state`` was written under ``config``'s variable schema.

    Resume path only. A migration (``modelonly=True``) remaps the checkpoint;
    a resume reuses the saved optimizer state and copies ``loss_params`` by
    position, so a mismatch is an error here, not a conversion.

    Shapes cannot stand in for this: swapping two same-role variables permutes
    channels while leaving every tensor the same size, so ``strict=True`` loads
    clean with each input channel, output head and log-variance bound to the
    wrong variable.

    A checkpoint with no schema metadata cannot be checked, and says so --
    ``_required_schema_metadata(fallback_config=...)`` would answer with the
    current config, making this a no-op on old files.
    """
    missing = [
        field for field in ("in_variables", "num_prognostic", "num_static") if field not in state
    ]
    if missing:
        if ismain():
            print(
                "  [schema] %s predates schema metadata (no %s); resuming "
                "without a variable-schema check"
                % (os.path.basename(modelfile), ", ".join(missing))
            )
        return
    old, new = _required_schema_metadata(state), _schema_metadata(config)
    if old == new:
        return
    lines = [
        "Checkpoint %s was written under a different variable schema, and a "
        "resume cannot remap it." % modelfile
    ]
    if old["in_variables"] != new["in_variables"]:
        lines.append("  checkpoint: %s" % ", ".join(old["in_variables"]))
        lines.append("  config:     %s" % ", ".join(new["in_variables"]))
    for field in ("num_prognostic", "num_forcing", "num_static"):
        if old[field] != new[field]:
            lines.append("  %s: %d -> %d" % (field, old[field], new[field]))
    lines.append(
        "To carry these weights into the new schema, load them as a migration "
        "instead: `fine_tune: true` with `pretraindir` pointing here. To "
        "resume, restore `variables:` to what the checkpoint was trained with."
    )
    raise ValueError("\n".join(lines))


def _required_schema_metadata(state, fallback_config=None):
    missing = [
        field for field in ("in_variables", "num_prognostic", "num_static") if field not in state
    ]
    if missing:
        if fallback_config is not None:
            return _schema_metadata(fallback_config)
        raise ValueError(
            "Checkpoint lacks schema metadata (%s). Re-save with current code or add metadata manually."
            % ", ".join(missing)
        )
    return {
        "in_variables": list(state["in_variables"]),
        "num_prognostic": int(state["num_prognostic"]),
        "num_forcing": int(state.get("num_forcing", 0)),
        "num_static": int(state["num_static"]),
    }


def _parse_num_heads(config, num_stages):
    if "num_heads" in config["parameters"]:
        num_heads = tuple(map(int, config["parameters"]["num_heads"].split()))
    else:
        num_heads = tuple(len(config["in_variables"]) * 2**i for i in range(num_stages))
    if len(num_heads) != num_stages:
        raise ValueError(
            f"num_heads length ({len(num_heads)}) must match number of stages ({num_stages})."
        )
    return num_heads


def _is_role_aware_enabled(config):
    return bool(config["parameters"].get("role_aware_patch_embed", False))


def _group_ranges(num_prognostic, num_forcing, total_variables):
    return {
        "prognostic": range(0, num_prognostic),
        "forcing": range(num_prognostic, num_prognostic + num_forcing),
        "static": range(num_prognostic + num_forcing, total_variables),
    }


def _variable_group(index, num_prognostic, num_forcing):
    if index < num_prognostic:
        return "prognostic"
    if index < num_prognostic + num_forcing:
        return "forcing"
    return "static"


def _group_variables(variables, num_prognostic, num_forcing):
    return {
        "prognostic": list(variables[:num_prognostic]),
        "forcing": list(variables[num_prognostic : num_prognostic + num_forcing]),
        "static": list(variables[num_prognostic + num_forcing :]),
    }


def _extract_role_aware_variable_kernels(old_state, old_groups):
    kernels = {}
    group_keys = {
        "prognostic": "patch_embed.prog_proj.weight",
        "forcing": "patch_embed.force_proj.weight",
        "static": "patch_embed.static_proj.weight",
    }
    for group, key in group_keys.items():
        if key not in old_state:
            continue
        weight = old_state[key]
        for idx, name in enumerate(old_groups[group]):
            kernels[name] = {
                "group": group,
                "weight": _normalize_role_aware_kernel_shape(weight[:, idx].clone(), group),
            }
    return kernels


def _normalize_role_aware_kernel_shape(weight, group):
    if group == "prognostic":
        if weight.ndim != 4:
            raise ValueError(
                f"Expected prognostic role-aware kernel to have 4 dims [E, T, Ph, Pw], got {tuple(weight.shape)}."
            )
        return weight
    if group == "forcing":
        if weight.ndim == 4:
            return weight
        if weight.ndim == 3:
            return weight.unsqueeze(1)
        raise ValueError(
            f"Expected forcing role-aware kernel to have 3 or 4 dims, got {tuple(weight.shape)}."
        )
    if group == "static":
        if weight.ndim == 3:
            return weight
        if weight.ndim == 4:
            if weight.shape[1] != 1:
                raise ValueError(
                    f"Cannot collapse static role-aware kernel with temporal dim {weight.shape[1]} to 2D."
                )
            return weight[:, 0]
        raise ValueError(
            f"Expected static role-aware kernel to have 3 or 4 dims, got {tuple(weight.shape)}."
        )
    raise ValueError(f"Unknown group {group}.")


def _adapt_kernel_for_group(weight, source_group, target_group, history_size):
    if source_group == target_group:
        return weight

    if target_group == "prognostic":
        if source_group in ("forcing", "static"):
            return weight.unsqueeze(1).repeat(1, history_size, 1, 1) / history_size
        raise ValueError(f"Unsupported role-aware remap from {source_group} to {target_group}.")

    if target_group in ("forcing", "static"):
        if source_group == "prognostic":
            return weight.mean(dim=1)
        if source_group in ("forcing", "static"):
            return weight
    raise ValueError(f"Unsupported role-aware remap from {source_group} to {target_group}.")


def _initialize_group_kernel_from_group_average(old_state, old_groups, target_group, history_size):
    group_keys = {
        "prognostic": "patch_embed.prog_proj.weight",
        "forcing": "patch_embed.force_proj.weight",
        "static": "patch_embed.static_proj.weight",
    }
    key = group_keys[target_group]
    if key in old_state and old_groups[target_group]:
        group_weight = old_state[key][:, : len(old_groups[target_group])]
        group_weight = torch.stack(
            [
                _normalize_role_aware_kernel_shape(group_weight[:, idx], target_group)
                for idx in range(group_weight.shape[1])
            ],
            dim=0,
        )
        return group_weight.mean(dim=0)

    all_candidates = []
    for source_group, source_key in group_keys.items():
        if source_key not in old_state:
            continue
        source_weight = old_state[source_key]
        count = len(old_groups[source_group])
        if count == 0:
            continue
        for idx in range(count):
            all_candidates.append(
                _adapt_kernel_for_group(source_weight[:, idx], source_group, target_group, history_size)
            )
    if not all_candidates:
        raise ValueError(f"Cannot initialize role-aware {target_group} branch: checkpoint has no source kernels.")
    return torch.stack(all_candidates, dim=0).mean(dim=0)


def remap_role_aware_checkpoint(
    old_state,
    old_variables,
    new_variables,
    old_num_prognostic,
    new_num_prognostic,
    old_num_forcing,
    new_num_forcing,
    history_size,
):
    new_state = dict(old_state)
    report = {"copied": [], "initialized": [], "dropped": []}

    old_groups = _group_variables(old_variables, old_num_prognostic, old_num_forcing)
    new_groups = _group_variables(new_variables, new_num_prognostic, new_num_forcing)
    old_var_kernels = _extract_role_aware_variable_kernels(old_state, old_groups)
    conv_keys = {
        "prognostic": "patch_embed.prog_proj.weight",
        "forcing": "patch_embed.force_proj.weight",
        "static": "patch_embed.static_proj.weight",
    }

    for group, key in conv_keys.items():
        old_names = old_groups[group]
        new_names = new_groups[group]
        old_has = key in old_state
        if not old_has:
            if new_names:
                raise ValueError(
                    f"Checkpoint is missing role-aware parameter {key}; cannot remap {group} inputs."
                )
            continue
        if not new_names:
            new_state.pop(key, None)
            continue
        template = old_state[key]
        new_weight = template.new_empty((template.shape[0], len(new_names), *template.shape[2:]))
        old_name_set = set(old_names)
        new_name_set = set(new_names)
        for new_idx, name in enumerate(new_names):
            if name in old_var_kernels:
                source = old_var_kernels[name]
                new_weight[:, new_idx] = _adapt_kernel_for_group(
                    source["weight"], source["group"], group, history_size
                )
                if source["group"] == group:
                    report["copied"].append(name)
                else:
                    report["initialized"].append((name, f"{source['group']}->{group}"))
            else:
                new_weight[:, new_idx] = _initialize_group_kernel_from_group_average(
                    old_state, old_groups, group, history_size
                )
                report["initialized"].append((name, group))
        new_state[key] = new_weight
        for old_group, old_group_names in old_groups.items():
            for name in old_group_names:
                if name not in new_name_set and old_group == group:
                    report["dropped"].append(name)

    unembed_key = "unembed.proj.weight"
    old_unembed = old_state[unembed_key]
    new_unembed = old_unembed.new_empty(new_num_prognostic, old_unembed.shape[1], old_unembed.shape[2], old_unembed.shape[3])
    old_prog_vars = old_groups["prognostic"]
    old_prog_to_idx = {name: idx for idx, name in enumerate(old_prog_vars)}
    for new_idx, var in enumerate(new_groups["prognostic"]):
        if var in old_prog_to_idx:
            new_unembed[new_idx] = old_unembed[old_prog_to_idx[var]]
        elif old_prog_vars:
            new_unembed[new_idx] = old_unembed[: len(old_prog_vars)].mean(dim=0)
        else:
            new_unembed[new_idx] = old_unembed.mean(dim=0)
    new_state[unembed_key] = new_unembed
    return new_state, report


def remap_checkpoint(
    old_state,
    old_variables,
    new_variables,
    old_num_prognostic,
    new_num_prognostic,
    old_num_forcing,
    new_num_forcing,
):
    new_state = dict(old_state)
    report = {"copied": [], "initialized": [], "dropped": []}
    old_var_to_idx = {name: idx for idx, name in enumerate(old_variables)}
    old_total = len(old_variables)
    old_group_ranges = _group_ranges(old_num_prognostic, old_num_forcing, old_total)

    patch_key = "patch_embed.proj.weight"
    old_patch = old_state[patch_key]
    new_patch = old_patch.new_empty(
        old_patch.shape[0], len(new_variables), old_patch.shape[2], old_patch.shape[3], old_patch.shape[4]
    )
    for new_idx, var in enumerate(new_variables):
        if var in old_var_to_idx:
            old_idx = old_var_to_idx[var]
            new_patch[:, new_idx] = old_patch[:, old_idx]
            report["copied"].append(var)
            continue
        group = _variable_group(new_idx, new_num_prognostic, new_num_forcing)
        source_indices = list(old_group_ranges[group])
        if source_indices:
            new_patch[:, new_idx] = old_patch[:, source_indices].mean(dim=1)
        else:
            new_patch[:, new_idx] = old_patch.mean(dim=1)
        report["initialized"].append((var, group))
    new_state[patch_key] = new_patch

    unembed_key = "unembed.proj.weight"
    old_unembed = old_state[unembed_key]
    new_unembed = old_unembed.new_empty(new_num_prognostic, old_unembed.shape[1], old_unembed.shape[2], old_unembed.shape[3])
    old_prog_vars = old_variables[:old_num_prognostic]
    old_prog_to_idx = {name: idx for idx, name in enumerate(old_prog_vars)}
    for new_idx, var in enumerate(new_variables[:new_num_prognostic]):
        if var in old_prog_to_idx:
            new_unembed[new_idx] = old_unembed[old_prog_to_idx[var]]
        else:
            if old_num_prognostic > 0:
                new_unembed[new_idx] = old_unembed[:old_num_prognostic].mean(dim=0)
            else:
                new_unembed[new_idx] = old_unembed.mean(dim=0)
    new_state[unembed_key] = new_unembed

    report["dropped"] = [var for var in old_variables if var not in new_variables]
    return new_state, report


def remap_loss_params(loss_params, old_variables, new_variables, old_num_prognostic, new_num_prognostic):
    if loss_params is None:
        return None
    old_prog_vars = old_variables[:old_num_prognostic]
    old_prog_to_idx = {name: idx for idx, name in enumerate(old_prog_vars)}
    new_loss_params = loss_params.new_empty(new_num_prognostic)
    for new_idx, var in enumerate(new_variables[:new_num_prognostic]):
        if var in old_prog_to_idx:
            new_loss_params[new_idx] = loss_params[old_prog_to_idx[var]]
        else:
            new_loss_params[new_idx] = loss_params.mean()
    return new_loss_params


def _print_migration_report(report):
    copied = ", ".join(report["copied"]) if report["copied"] else "(none)"
    initialized = (
        ", ".join(f"{var} ({group})" for var, group in report["initialized"])
        if report["initialized"]
        else "(none)"
    )
    dropped = ", ".join(report["dropped"]) if report["dropped"] else "(none)"
    print("Channel migration:")
    print(f"  Copied: {copied}")
    print(f"  Initialized: {initialized}")
    print(f"  Dropped: {dropped}")



def _to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _col(title, fmt):
    """A column: header text, cell format, and the width the format prints.

    The width is *derived* from the format, so a header, a rule and a cell
    cannot disagree about it. ``fmt`` must therefore take one float.
    """
    return title, fmt, len(fmt % 0.0)


def _span(cols):
    """Printed width of a group of columns joined by single spaces."""
    return sum(c[2] for c in cols) + max(0, len(cols) - 1)


def _epoch_columns(n_k, n_rmse, prior=True, precision=True, in_loss=True):
    """``(left, right, n_objective)`` -- which columns the epoch table has.

    Single source: ``format_epoch_table`` renders these, ``epoch_block_width``
    measures them before the epoch runs.
    """
    left = [_col("k=%d" % (s + 1), "%10.2e") for s in range(n_k)]
    right = [_col("per_var", "%10.2e")]
    if prior:
        right.append(_col("prior", "%6.2f"))
    if precision:
        # %e: `_col` derives the width from `fmt % 0.0`, which only binds a
        # format of fixed printed width. exp(-log σ²) is unbounded -- nothing
        # floors log_vars -- and "%8.1f" % 1e6 overruns its own column.
        right.append(_col("1/σ²", "%8.2e"))
    if in_loss:
        right += [_col("in_loss", "%9.3f"), _col("share", "%5.1f%%")]
    n_obj = len(right)
    right += [_col("rmse@%d" % (s + 1), "%10.2e") for s in range(n_rmse)]
    return left, right, n_obj


def epoch_block_width(n_k, n_rmse, prior=True, precision=True, in_loss=True,
                      indent=2):
    """Printed width of the epoch table, for sizing the rule above it.

    Rendered through ``_row`` rather than re-derived from it: the separator
    and the padding are stated once, in the function that prints them.
    """
    left, right, _ = _epoch_columns(n_k, n_rmse, prior, precision, in_loss)
    return len(_row(" " * indent, "─" * VAR_NAME_W, left, right,
                    lambda c: "─" * c[2]))


def _row(pad, name, left, right, cell):
    """One line, so headers, rules and data cannot drift apart."""
    lhs = " ".join(cell(c) for c in left)
    rhs = " ".join(cell(c) for c in right)
    out = pad + name.ljust(VAR_NAME_W)
    if lhs:
        out += " " + lhs
    return out + " │ " + rhs


def format_epoch_table(var_names, val_per_var, val_rmse_phy, cols,
                       train_by_k=None, prior_wt=None, precision=None,
                       in_loss=None, footer=None, indent=2):
    """The per-epoch table: train loss by rollout k on the left, validation on
    the right. Both halves are epoch-level and all-reduced.

    ``cols`` is ``trainer._cols``, the same dict ``epoch_block_width`` was sized
    from, so the rule and the table cannot disagree about which optional columns
    exist. The column *count* is still derived twice -- from ``config["steps"]``
    there, from ``len(train_by_k)`` / ``len(val_rmse_phy)`` here -- and matches
    on the only path that prints, after validation.

    A value passed for a column ``cols`` excludes is simply not rendered.
    """
    pad = " " * indent
    names = [short_var_name(n) for n in var_names]
    per_var = _to_numpy(val_per_var)
    rmse = [_to_numpy(r) for r in val_rmse_phy]
    tk = [_to_numpy(t) for t in train_by_k] if train_by_k is not None else None
    pw = _to_numpy(prior_wt) if prior_wt is not None else None
    pr = _to_numpy(precision) if precision is not None else None
    il = _to_numpy(in_loss) if in_loss is not None else None
    total = float(il.sum()) if il is not None and il.sum() != 0 else None

    left, right, obj_cols = _epoch_columns(len(tk) if tk else 0, len(rmse),
                                           **cols)
    # Keyed by column title: a KeyError here is a column _epoch_columns added
    # with nothing to put in it.
    vals = {"per_var": per_var, "prior": pw, "1/σ²": pr, "in_loss": il,
            "share": (100 * il / total) if total else None}
    vals.update(("k=%d" % (s + 1), v) for s, v in enumerate(tk or []))
    vals.update(("rmse@%d" % (s + 1), v) for s, v in enumerate(rmse))

    def cell(col, i):
        v = vals[col[0]]
        return " " * col[2] if v is None else col[1] % v[i]

    # Every group is at least 10 wide, so these always fit and the header text
    # does not change with `steps`.
    head = pad + " " * VAR_NAME_W
    if left:
        head += " " + "train loss".ljust(_span(left))
    head += " │ " + "valid loss".ljust(_span(right[:obj_cols])) + " valid rmse"
    lines = [head]
    lines.append(_row(pad, "variable", left, right,
                      lambda c: c[0].rjust(c[2])))
    rule = _row(pad, "─" * VAR_NAME_W, left, right,
                lambda c: "─" * c[2])
    lines.append(rule)
    for i, name in enumerate(names):
        lines.append(_row(pad, name, left, right, lambda c, i=i: cell(c, i)))
    lines.append(rule)
    if footer:
        lines.append(pad + footer)
    return "\n".join(lines)


class trainer:
    def __init__(self, config, args, defaultgpu=0):
        """Train slice = ``splits.train_range``; val slice = ``splits.val_range``.

        Both ranges come from the YAML config (see ``config_utils.parse_splits``).
        """
        self.config = config
        self.args = args
        self.conn = DistributedSetup(defaultgpu=defaultgpu)
        self.device = self.conn.device
        self.num_static = config.get("num_static", 0)
        self.num_forcing = config.get("num_forcing", 0)
        self.num_prognostic = config.get("num_prognostic", len(config["in_variables"]) - self.num_forcing - self.num_static)
        self.out_variables = config["in_variables"][:self.num_prognostic]
        # Persistence forcing: channel indices held at their analysis-time value
        # through the rollout instead of injected from ground truth (see
        # `forcing_mode: persistence` in the config). Empty by default.
        # Restricted to the forcing block and raising on no match, to stay in
        # step with inference.configure_persistence_forcing(): persisting a
        # prognostic channel would silently break autoregressive feedback, and
        # a name that matches nothing would silently train an un-ablated model.
        persist_names = set(config.get("persist_forcing_variables") or [])
        forcing_vars = config["in_variables"][
            self.num_prognostic:self.num_prognostic + self.num_forcing]
        self._persist_ch = [
            self.num_prognostic + j for j, name in enumerate(forcing_vars)
            if name in persist_names
        ]
        if persist_names and not self._persist_ch:
            raise ValueError(
                f"persist_forcing_variables={sorted(persist_names)} matched no "
                f"forcing variable; available: {forcing_vars}")
        if self._persist_ch and ismain():
            persisted = [config["in_variables"][c] for c in self._persist_ch]
            print(f"Persistence forcing enabled for: {persisted} "
                  f"(held at last-observed value through rollout)")
        if ismain():
            os.makedirs(config["outdir"], exist_ok=True)
        self.config["checkpoint_path"] = config["outdir"]  # add a new entry

        splits = parse_splits(config)
        self.train_range = splits["train_range"]
        self.val_range = splits["val_range"]
        # Load the union of train + val so the bundle covers both slices.
        bundle = load_input_data(
            config,
            date_range=(self.train_range[0], self.val_range[1]),
            device=self.device,
        )
        load_variables = bundle.variables
        data_array = bundle.data_array
        static_fields = bundle.static_fields
        self.grid_size = bundle.grid_size
        self.masks = torch.from_numpy(bundle.masks).to(device=self.device)
        self._masks_prognostic = self.masks[:self.num_prognostic]

        # set up normalization method for each variable
        custom_norm = config.get("custom_norm") or []
        self.history_size = config.get("history_size", 2)
        if ismain():
            tr_start = timeit.default_timer()

        # validate model checkpoints for hot start or loading petrained model
        if self.config["hot_start"] and not self.checkpoint_exists(
            load_best=False, filepath=self.config["outdir"]
        ):
            self.config["hot_start"] = False
            if ismain():
                print(f"Hot start disabled: checkpoint not found.")
        if not self.config["hot_start"] and self.config["fine_tune"]:
            if os.path.samefile(self.config["pretraindir"], self.config["outdir"]):
                raise FileExistsError(
                    f"Pretraindir is the same with outdir: {self.config['pretraindir']}"
                )
            if not self.checkpoint_exists(
                load_best=False, filepath=self.config["pretraindir"]
            ):
                self.config["fine_tune"] = False
                if ismain():
                    print(f"Fine-tuning disabled: checkpoint not found.")

        # Written on the first run, reused by every later one -- and by
        # inference, which fails rather than recompute on the test slice.
        stats_path = f"{config['inputdir']}/normalization_stats.npz"
        self.train_dataloader, self.val_dataloader = get_train_val_dataloaders(
            config["batch_size"],
            data_array,
            variables=load_variables,
            num_prognostic=self.num_prognostic,
            num_forcing=self.num_forcing,
            static_fields=static_fields if self.num_static > 0 else None,
            custom_norm=custom_norm,
            distributed=self.conn.isdistributed,
            device=self.conn.device,
            steps=config["steps"],
            dt=1,  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
            train_range=self.train_range,
            val_range=self.val_range,
            dates=bundle.dates,
            history_size=self.history_size,
            masks=self.masks.to("cpu"),
            stats_path=stats_path,
        )
        # Physical-bound clip constants. Built before the summary table so the
        # bounds can be a column in it. See dataloader.build_bound_params.
        self._bounds = build_bound_params(
            self.train_dataloader.dataset,
            self.num_prognostic,
            self.device,
            config["variables"],
        )
        if ismain():
            elapsed = timeit.default_timer() - tr_start
            print("  dataloaders  %.1fs   train %d batches   val %d batches"
                  % (elapsed, len(self.train_dataloader),
                     len(self.val_dataloader) if self.val_dataloader else 0))
            if print_summary:
                print(format_variable_summary(
                    config, self.train_dataloader.dataset, self._bounds,
                    stats_path=stats_path))
        self.print_rate = max(
            1, len(self.train_dataloader) // 4
        )  # frequency of printing the details
        self.train_w = len(str(len(self.train_dataloader)))
        # Set per epoch, consumed by train(). Kept off `logs`, which flows into
        # wandb, the checkpoint and metrics.csv and must stay scalar.
        self._train_by_k = None   # (steps, C) mean per-variable train loss
        self._k_loss_ref = None   # (steps,) last epoch's mean loss per cohort
        self._val_table = None    # (per_var, [rmse per lead], parts)
        # Choose variables for loss calculations
        self.criterion, self.loss_params = build_loss(config, self.device)
        self._prior_wt = prior_weight_array(config, self.num_prognostic)
        # Decided once: the rule is sized before the table exists, so both are
        # built from this. Only the `wmae` / `wmse` criterion applies prior
        # weights, so `prior` is dropped for a built-in loss.
        self._cols = dict(prior=config["loss"] in CUSTOM_LOSSES,
                          precision=self.loss_params is not None,
                          in_loss=True)
        self._block_w = epoch_block_width(
            n_k=config["steps"], n_rmse=config["steps"], **self._cols)
        # Freeze uncertainty weights during finetuning: forces the model to
        # reduce multi-step rollout error rather than inflating σ² to absorb it.
        # `freeze_log_vars` overrides explicitly, so the loss-form ablation can
        # pin the log-scales at fixed values during single-step pretraining too
        # (fixed-precision arm: same weighting as the learned equilibrium, but
        # not learned). Defaults to the fine_tune behaviour when unset.
        if self.loss_params is not None and config.get(
            "freeze_log_vars", config.get("fine_tune", False)
        ):
            self.loss_params.requires_grad_(False)
        # DDP's reducer covers only what the wrapped *model* owns; the
        # log-variances are not module parameters, so their gradient arrives
        # unreduced. Registering them on the model would let the existing
        # buckets carry it, but would also move them into `model_state` and past
        # the remapping that handles `loss_params` by prognostic name.
        # Unreduced, each rank steps them on its own shard: W-fold gradient
        # noise, and a `1/σ²` column and checkpoint holding rank 0's copy alone.
        #
        # Gated on config, never on tensor state -- a collective that some ranks
        # skip is a hang.
        self._reduce_loss_grad = (
            self.conn.isdistributed
            and self.loss_params is not None
            and self.loss_params.requires_grad
        )
        # Optional Binned Spectral Power loss for fine-tuning (arXiv:2502.00472).
        # Mask is applied in physical space before the FFT so the spectrum
        # reflects the in-domain field.
        self.bsp_module, self.bsp_weight = build_bsp_loss(
            config, self.device, mask=self._masks_prognostic
        )
        if self.bsp_module is not None:
            self._bsp_var_weight = torch.tensor(
                self._prior_wt, device=self.device,
                dtype=torch.get_default_dtype(),
            )
            # Linear weight warmup from 0 -> bsp_weight over the first
            # `bsp_warmup_epochs`. Mitigates the huge first-batch shock
            # observed at fine-tune start (bsp_raw can be >10^4 × the data
            # term before the model's output spectrum matches the target).
            self.bsp_warmup_epochs = int(config.get("bsp_warmup_epochs", 0))
            if ismain():
                print(
                    f"[bsp] enabled  weight={self.bsp_weight}  n_bins={self.bsp_module.n_bins}  "
                    f"lambda_mode={config.get('bsp_lambda_mode', 'ones')}  "
                    f"form={self.bsp_module.form}  eps={self.bsp_module.eps}  "
                    f"warmup_epochs={self.bsp_warmup_epochs}",
                    flush=True,
                )
        # save learning rates that need to scaled with effective batch size
        self.base_lr = self.config["parameters"]["base_lr"]
        self.warmup_lr = self.config["parameters"]["warmup_lr"]
        self.min_lr = self.config["parameters"]["min_lr"]
        self.use_amp = config.get("amp", False)

    def get_model(self):
        if "embed_dim" in self.config["parameters"]:
            embed_dim = self.config["parameters"]["embed_dim"]
        else:
            embed_dim = (
                len(self.config["in_variables"])
                * self.config["parameters"]["patch_size"] ** 2
            )
        if "use_checkpoint" in self.config["parameters"]:
            use_checkpoint = self.config["parameters"]["use_checkpoint"]
        else:
            use_checkpoint = False
        if "gated_attn" in self.config["parameters"]:
            gated_attn = self.config["parameters"]["gated_attn"]
        else:
            gated_attn = False
        if "use_skip_connections" in self.config["parameters"]:
            use_skip_connections = self.config["parameters"]["use_skip_connections"]
        else:
            use_skip_connections = True
        if "use_fused_attn" in self.config["parameters"]:
            use_fused_attn = self.config["parameters"]["use_fused_attn"]
        else:
            use_fused_attn = False
        role_aware_patch_embed = _is_role_aware_enabled(self.config)
        num_stages = len(self.config["parameters"]["depths"].split())
        num_heads = _parse_num_heads(self.config, num_stages)
        if embed_dim % num_heads[0] != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads[0] ({num_heads[0]}).")
        if self.config["parameters"]["model"] == "swinv2":
            model = SwinTransformerV2(
                img_size=self.grid_size,
                in_chans=len(self.config["in_variables"]),
                out_chans=self.num_prognostic,
                history_size=self.history_size,
                patch_size=self.config["parameters"]["patch_size"],
                embed_dim=embed_dim,
                window_size=self.config["parameters"]["window_size"],
                patch_norm=False,
                drop_path_rate=0.1,
                ape=True,  # Combine absolute PE with relative PE
                depths=tuple(map(int, self.config["parameters"]["depths"].split())),
                num_heads=num_heads,
                use_checkpoint=use_checkpoint,
                gated_attn=gated_attn,
                use_skip_connections=use_skip_connections,
                use_fused_attn=use_fused_attn,
                num_prognostic=self.num_prognostic,
                num_forcing=self.num_forcing,
                num_static=self.num_static,
                role_aware_patch_embed=role_aware_patch_embed,
            ).to(self.device, dtype=torch.get_default_dtype())
        elif self.config["parameters"]["model"] == "swinrope":
            from models.swin_transformer_rope import RoPESwinTransformer

            model = RoPESwinTransformer(
                img_size=self.grid_size,
                in_chans=len(self.config["in_variables"]),
                out_chans=self.num_prognostic,
                history_size=self.history_size,
                patch_size=self.config["parameters"]["patch_size"],
                embed_dim=embed_dim,
                window_size=self.config["parameters"]["window_size"],
                patch_norm=False,
                drop_path_rate=0.1,
                depths=tuple(map(int, self.config["parameters"]["depths"].split())),
                num_heads=num_heads,
                use_checkpoint=use_checkpoint,
                gated_attn=gated_attn,
                use_skip_connections=use_skip_connections,
                use_fused_attn=use_fused_attn,
                num_prognostic=self.num_prognostic,
                num_forcing=self.num_forcing,
                num_static=self.num_static,
                role_aware_patch_embed=role_aware_patch_embed,
                rope_theta=10.0,
                rope_mixed=True,
            ).to(self.device, dtype=torch.get_default_dtype())
        else:
            raise NotImplementedError(
                f"Unkown model: {self.config['parameters']['model']}"
            )

        # Summarize before compiling: torchinfo's hooks guard on id(module)
        # (layer_info.py:37), so tracing them forces a recompile per submodule
        # and exhausts the recompile limit before training even starts.
        if print_summary and ismain():
            from torchinfo import summary

            tr_start = timeit.default_timer()
            summary(
                model,
                (
                    self.config["batch_size"],
                    self.history_size,
                    len(self.config["in_variables"]),
                    self.grid_size[0],
                    self.grid_size[1],
                ),
                device=self.device,
            )
            elapsed = timeit.default_timer() - tr_start
            torch.cuda.empty_cache()
            print(f"Printing model summary takes {elapsed:.3f}s")

        # Module.compile(), not torch.compile(model): the latter prefixes every
        # state_dict key with `_orig_mod.` and breaks hot_start. Before the DDP
        # wrap, so DDP wraps the compiled module. 1.66x on 8x A100-40GB.
        if self.config["parameters"].get("torch_compile", True):
            compile_mode = self.config["parameters"].get("torch_compile_mode", "default")
            # Every launcher sets this: DDPOptimizer's graph split breaks
            # inductor's partitioner, at any node count.
            if os.environ.get("HAPI_OPTIMIZE_DDP") == "0":
                torch._dynamo.config.optimize_ddp = False
            # Every (stage resolution, shifted-or-not) pair is a distinct graph,
            # so the default 8 is exhausted and dynamo silently falls back to
            # eager for the rest.
            torch._dynamo.config.recompile_limit = 64
            if ismain():
                print(f"[compile] torch.compile enabled (mode={compile_mode})", flush=True)
            model.compile(mode=compile_mode)

        if self.conn.isdistributed:
            # broadcast_buffers=False: DDP's default re-broadcasts every buffer
            # in place on *every* forward, so a steps>1 rollout bumps a buffer's
            # version counter once per step while the compiled graph holds it
            # saved, and AOTAutograd rejects the backward ("[192] is at version
            # 4; expected version 3" -- [192] is attn.k_bias).  Safe here: no
            # BatchNorm, every buffer a rank-identical constant.  Guard that.
            _bn = [n for n, mod in model.named_modules()
                   if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)]
            if _bn:
                raise RuntimeError(
                    "broadcast_buffers=False needs every buffer to be a "
                    f"rank-identical constant, but found BatchNorm: {_bn[:3]}. "
                    "Use SyncBatchNorm, or restore broadcast_buffers=True and "
                    "set torch_compile: false wherever steps > 1."
                )
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.conn.gpu],
                output_device=self.conn.gpu,
                static_graph=True,
                broadcast_buffers=False,
            )
        return model

    def _epoch_footer(self, parts, total):
        """``val_loss`` reconciled against the criterion's own terms.

        The criterion returns the addends and the caller sums them, so this
        only reports. ``other`` is whatever is not per-variable -- a scalar
        perceptual term, say -- not a discrepancy.
        """
        named = "  +  ".join("%s %+.4f" % (k, v.sum()) for k, v in parts.items())
        resid = total - sum(float(v.sum()) for v in parts.values())
        if abs(resid) > 1e-4 * max(1.0, abs(total)):
            named += "  +  other %+.4f" % resid
        footer = "val_loss %+.4f  =  %s" % (total, named)
        if self.loss_params is not None and not self.loss_params.requires_grad:
            footer += "   (reg constant, log σ² frozen)"
        return footer

    def _print_epoch_table(self, val_logs):
        """This epoch's table, printed after the selection line."""
        if self._val_table is None:
            return
        per_var, rmse_rows, parts = self._val_table
        footer = self._epoch_footer(parts, val_logs["val_loss"])
        precision = (torch.exp(-self.loss_params.detach())
                     if self.loss_params is not None else None)
        print()
        print(format_epoch_table(
            self.out_variables[:self.num_prognostic], per_var, rmse_rows,
            self._cols,
            train_by_k=self._train_by_k,
            prior_wt=self._prior_wt,
            precision=precision,
            in_loss=parts.get("data"),
            footer=footer,
        ), flush=True)

    def train(self):
        # Rank 0 only: metrics are all-reduced, so other ranks would duplicate.
        if self.config["wandblogger"] and ismain():
            if wandb.run is not None:
                # Already initialized (e.g. by sweep agent), reuse existing run
                run = wandb.run
            elif self.conn.isdistributed:
                run = wandb.init(
                    dir=self.config["outdir"],
                    project="hapi",
                    group=self.config["group"],
                    id=self.config["group"] + "_rank0",
                    resume=("allow" if self.config["hot_start"] else None),
                    # config=self.config["parameters"], # buggy init() changes entry type to string
                )
            else:
                run = wandb.init(
                    dir=self.config["outdir"],
                    project=self.config.get("wandb_project", "hapi"),
                )
            self.config["parameters"].update(
                run.config
            )  # wandb sweep config may override run.config
        # scale the learning rate for DDP (sqrt scaling for AdamW)
        lr_scale = math.sqrt(self.config["batch_size"] * self.conn.world_size)
        self.config["parameters"]["base_lr"] = lr_scale * self.base_lr
        self.config["parameters"]["warmup_lr"] = lr_scale * self.warmup_lr
        self.config["parameters"]["min_lr"] = lr_scale * self.min_lr
        self.current_epoch = 0
        self.best_val_metric = float("inf")
        # Per-run, like the two above: train_sweep builds one trainer and calls
        # train() once per sweep run, so a stale k-cohort reference would have
        # the next run's first epoch printing deltas against the last one's model.
        self._train_by_k = None
        self._k_loss_ref = None
        self._val_table = None
        self.model = self.get_model()
        self.ploss_model = None
        if "perceptual_loss" in self.config and self.config["perceptual_loss"] != 0:
            self.ploss_model = PerceptualLoss(
                self.model.num_layers - 1, self.model.forward_features, nn.L1Loss()
            ).to(self.device, dtype=torch.get_default_dtype())
        if self.config["wandblogger"] and not self.conn.isdistributed and self.config.get("wandb_watch", False):
            # track gradients
            wandb.watch(self.model)
        # All parameters (model + uncertainty log-variances) share the same optimizer and learning-rate schedule.
        # We use two param groups only to disable weight_decay on log_vars.
        param_groups = [
            {
                "params": list(self.model.parameters()),
                "lr": self.config["parameters"]["base_lr"],
                "weight_decay": self.config["parameters"]["weight_decay"],
            },
        ]
        if self.loss_params is not None:
            self.uncertainty_lr = self.config.get("uncertainty_lr", 1e-3)
            param_groups.append(
                {
                    "params": [self.loss_params],
                    "lr": self.uncertainty_lr,
                    "weight_decay": 0.0,
                },
            )
        self.optimizer = optim.AdamW(
            param_groups,
            amsgrad=False,
            betas=(0.9, 0.999),
            eps=1e-14,
            fused=True,
        )
        self.lr_scheduler = build_scheduler(
            self.config,
            self.optimizer,
            len(self.train_dataloader),
        )
        # prioritize hot start over loading pretrained model
        if self.config["hot_start"]:
            self.restore_checkpoint(
                load_best=False,
                filepath=self.config["outdir"],
                honor_resume_from=True,
            )
        elif self.config["fine_tune"]:
            self.restore_checkpoint(
                load_best=False, filepath=self.config["pretraindir"], modelonly=True
            )
            self.best_val_metric = float("inf")  # reset the best metric
        # training loop
        for epoch in range(self.current_epoch, self.config["parameters"]["epochs"]):
            if self.conn.isdistributed:
                # Sampler is DistributedSampler only in distributed mode; the
                # isinstance check guards against single-GPU runs where it is None
                # or a plain RandomSampler with no set_epoch.
                if isinstance(self.train_dataloader.sampler, DistributedSampler):
                    self.train_dataloader.sampler.set_epoch(epoch)
                if not self.config["no_validation"] and isinstance(
                    self.val_dataloader.sampler, DistributedSampler
                ):
                    self.val_dataloader.sampler.set_epoch(epoch)
            if ismain():
                # Ahead of the epoch's output, so no line is orphaned from it.
                head = "━━ Epoch %d / %d " % (
                    epoch + 1, self.config["parameters"]["epochs"])
                print("\n" + head + "━" * max(4, self._block_w - len(head)),
                      flush=True)
            tr_time, tr_logs = self.train_one_epoch(epoch)
            if not self.config["no_validation"]:
                val_time, val_logs = self.validate_one_epoch(epoch)
            if self.config["wandblogger"] and ismain():
                if not self.config["no_validation"]:
                    wandb.log(
                        dict(val_logs, train_loss=tr_logs["loss"]), step=epoch
                    )
                else:
                    wandb.log({"train_loss": tr_logs["loss"]}, step=epoch)
            if ismain() and not self.config["no_validation"]:
                # Lower is better; val_loss runs negative.
                select_metric = self.config.get("select_metric", "val_loss")
                metric_value = val_logs[select_metric]
                if metric_value < self.best_val_metric:
                    self.best_val_metric = metric_value
                    is_best = True
                else:
                    is_best = False
                print(
                    "  select %s %+.6g   best %+.6g%s"
                    % (
                        select_metric,
                        metric_value,
                        self.best_val_metric,
                        "   ← new best" if is_best else "",
                    )
                )
                state = {
                    "epoch": epoch + 1,
                    # Both files are resumable, so both carry the running best
                    # (best_val_metric) as well as this epoch's score.
                    "select_metric": select_metric,
                    "val_metric": metric_value,
                    "val_metrics": dict(val_logs),
                    "best_val_metric": self.best_val_metric,
                    # Reference for next epoch's batch lines; without it the
                    # first epoch of every chain segment prints a bare k.
                    "k_loss_ref": (None if self._k_loss_ref is None
                                   else self._k_loss_ref.tolist()),
                    "model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "loss_params": self.loss_params.detach().cpu() if self.loss_params is not None else None,
                }
                state.update(_schema_metadata(self.config))
                def _fmt(key):
                    return "%.6g" % val_logs[key] if key in val_logs else ""

                row = {
                    "job": os.environ.get("PBS_JOBID", "").split(".")[0],
                    "epoch": epoch + 1,
                    "train_loss": "%.6g" % tr_logs["loss"],
                    "val_loss": _fmt("val_loss"),
                    "val_discharge_rmse": _fmt("val_discharge_rmse"),
                }
                for k in range(1, self.config["steps"] + 1):
                    row["val_discharge_rmse_step%d" % k] = _fmt(
                        "val_discharge_rmse_step%d" % k
                    )
                row.update(
                    {
                        "val_discharge_rmse_worst": _fmt("val_discharge_rmse_worst"),
                        "best_so_far": "%.6g" % self.best_val_metric,
                        "is_best": int(is_best),
                        "lr": "%.6g" % self.optimizer.param_groups[0]["lr"],
                    }
                )
                # Both writes fail on the same full disk, so the table prints
                # from `finally`. It stays after the save, not before: a
                # formatter bug must not be able to cost a checkpoint.
                try:
                    self.append_metrics_row(
                        row, filepath=self.config["checkpoint_path"]
                    )
                    if self.config.get("save_checkpoint", True):
                        saved = self.save_checkpoint(
                            state, is_best, filepath=self.config["checkpoint_path"]
                        )
                        best_ep = ckpt.ckpt_epoch(saved["best"] or "")
                        note = ("" if best_ep in (None, epoch + 1)
                                else "   best %d" % best_ep)
                        print("  ckpt   epoch %d%s   keeping %s"
                              % (epoch + 1, note,
                                 ", ".join(str(e) for e in saved["kept"])))
                finally:
                    self._print_epoch_table(val_logs)
            barrier()
        if self.config["wandblogger"] and ismain():
            wandb.finish()

    def save_checkpoint(self, state, is_best, filepath=".", filename="checkpoint"):
        return ckpt.save_checkpoint(
            filepath, state, is_best, save_last=self.config.get("save_last", 2)
        )

    def append_metrics_row(self, row, filepath="."):
        ckpt.append_metrics_row(filepath, row)

    def checkpoint_exists(self, load_best, filepath=".", filename="checkpoint"):
        return ckpt.checkpoint_exists(filepath, load_best)

    def restore_checkpoint(
        self,
        load_best,
        filepath=".",
        filename="checkpoint",
        modelonly=False,
        honor_resume_from=False,
    ):
        # honor_resume_from only for our own outdir: a pretraindir load must not
        # be redirected by this run's resume_from.
        if honor_resume_from:
            modelfile = ckpt.resolve_resume_target(
                filepath, load_best, self.config.get("resume_from", "latest")
            )
        else:
            modelfile = ckpt.link_path(filepath, load_best)
        try:
            state = torch.load(modelfile, map_location="cpu", weights_only=False)
        except Exception as e:
            raise RuntimeError(
                "Failed to load %s (%s). Other checkpoints in %s: %s. Point "
                "resume_from at one of them to recover."
                % (modelfile, e, filepath, ckpt.list_checkpoints(filepath))
            )
        if "best_val_metric" in state:
            want = self.config.get("select_metric", "val_loss")
            had = state.get("select_metric", "val_discharge_rmse")
            if had != want:
                # Bars on different metrics share no scale.
                self.best_val_metric = float("inf")
                if ismain():
                    print(
                        "Selection metric changed (%s -> %s); best-so-far reset"
                        % (had, want)
                    )
            else:
                self.best_val_metric = state["best_val_metric"]
            if had == want and "val_metric" not in state and not modelonly and ismain():
                # Legacy checkpoints stored this epoch's score under
                # best_val_metric, so recover the real bar from the pinned best.
                self.best_val_metric = min(
                    self.best_val_metric, ckpt.pinned_best_metric(filepath)
                )
            if ismain():
                own = state.get("val_metric")
                print(
                    "Restoring checkpoint at Epoch %d (best so far %1.2e%s)"
                    % (
                        state["epoch"],
                        self.best_val_metric,
                        "" if own is None else ", this epoch %1.2e" % own,
                    )
                    + (" (best)" if load_best else "")
                )
        nn.modules.utils.consume_prefix_in_state_dict_if_present(
            state["model_state"], "module."
        )
        schema_changed = False
        if modelonly:
            old_schema = _required_schema_metadata(state, fallback_config=self.config)
            new_schema = _schema_metadata(self.config)
            if old_schema != new_schema:
                if _is_role_aware_enabled(self.config):
                    state["model_state"], report = remap_role_aware_checkpoint(
                        state["model_state"],
                        old_schema["in_variables"],
                        new_schema["in_variables"],
                        old_schema["num_prognostic"],
                        new_schema["num_prognostic"],
                        old_schema["num_forcing"],
                        new_schema["num_forcing"],
                        self.history_size,
                    )
                else:
                    state["model_state"], report = remap_checkpoint(
                        state["model_state"],
                        old_schema["in_variables"],
                        new_schema["in_variables"],
                        old_schema["num_prognostic"],
                        new_schema["num_prognostic"],
                        old_schema["num_forcing"],
                        new_schema["num_forcing"],
                    )
                schema_changed = True
                if ismain():
                    _print_migration_report(report)
        else:
            _check_resume_schema(state, self.config, modelfile)
        # Load model and optimizer with strict=True.  On a migration, variable
        # schema changes (add / remove / reclassify) have been handled by
        # remap_checkpoint / remap_role_aware_checkpoint above, which produce a
        # state dict that already matches the new model's shapes; on a resume
        # they have been rejected.  Architecture changes (e.g. Conv2d -> Conv3d,
        # different depths) will raise here — intentionally, because retraining
        # is required.
        model_to_load = self.model if self.conn.world_size == 1 else self.model.module
        model_to_load.load_state_dict(state["model_state"])
        if not modelonly:
            # Optimizer state is always compatible after variable-only schema
            # changes: the remap functions produce tensors with correct shapes,
            # so the parameter count and order are unchanged.
            self.optimizer.load_state_dict(state["optimizer_state"])

            self.current_epoch = state["epoch"]
            # Length-gated: a fine-tune that changes `steps` must not inherit
            # cohort means from a different rollout schedule.
            ref = state.get("k_loss_ref")
            if ref is not None and len(ref) == self.config["steps"]:
                self._k_loss_ref = np.asarray(ref, dtype=float)
        if "loss_params" in state and self.loss_params is not None:
            saved_lp = state["loss_params"]
            # Handle old checkpoint format where loss_params was a list
            if isinstance(saved_lp, list):
                saved_lp = saved_lp[0] if saved_lp else None
            if schema_changed and saved_lp is not None:
                old_schema = _required_schema_metadata(state)
                saved_lp = remap_loss_params(
                    saved_lp,
                    old_schema["in_variables"],
                    self.config["in_variables"],
                    old_schema["num_prognostic"],
                    self.num_prognostic,
                )
            if saved_lp is not None and saved_lp.shape == self.loss_params.shape:
                self.loss_params.data.copy_(saved_lp.to(self.loss_params.device))
            else:
                if ismain():
                    print("Warning: loss_params shape mismatch; resetting learned weights.")
                if self.loss_params in self.optimizer.state:
                    del self.optimizer.state[self.loss_params]

    def train_one_epoch(self, epoch):
        epoch_start = timeit.default_timer()
        tr_loss_sum = torch.tensor(0.0, device=self.device)
        tr_loss_count = 0
        track_gpu = getattr(self.args, "gpu_prof", False)
        gpu_events = [] if track_gpu else None
        steps = self.config["steps"]
        # Random-K rollout: sample k ~ Uniform{1, steps} per batch so every
        # rollout length gets gradient coverage. Seed by epoch so all DDP
        # ranks pick the same k sequence — otherwise slow ranks straggle.
        k_rng = random.Random(epoch)
        # Accumulated on GPU and all-reduced at the end of the epoch, so no
        # per-batch .item() sync.
        k_var_sum = torch.zeros(steps, self.num_prognostic, device=self.device)
        k_loss_sum = torch.zeros(steps, device=self.device)
        k_cnt = torch.zeros(steps, device=self.device)
        for i, (input, target, _) in enumerate(self.train_dataloader):
            if track_gpu:
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_start.record()
            input, target = input.to(self.device), target.to(self.device)
            if self._masks_prognostic is not None:
                target[:, :, :self.num_prognostic] = target[:, :, :self.num_prognostic] * self._masks_prognostic
            # Snapshot analysis-time value of any persistence-forced channels
            persist_vals = (input[:, -1, self._persist_ch].clone()
                            if self._persist_ch else None)
            self.optimizer.zero_grad()
            amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp)
            amp_ctx.__enter__()
            # Full BPTT through the rollout, so memory grows with rollout
            # length; the pushforward detach that would bound it is below, off.
            # The first `steps` batches walk k down from the full horizon to 1,
            # so each k gets its own inductor compile while memory is cold
            # enough to load its cubin.
            k_eff = steps - i if i < steps else k_rng.randint(1, steps)
            for j in range(k_eff):  # multistep rollout (k_eff <= steps)
                is_last_step = (j == k_eff - 1)
                output = self.model(input)  # input [B T C H W]
                if self._masks_prognostic is not None:
                    output = output * self._masks_prognostic
                if is_last_step:
                    # Loss on the final rollout step only.  No denoising here:
                    # the loss sees raw output for full gradient signal, and
                    # there is no feed-back after the last step.
                    parts, per_var = self.criterion(output, target[:, j : j + 1, :self.num_prognostic])
                    k_var_sum[k_eff - 1] += per_var
                    k_cnt[k_eff - 1] += 1
                    if self.ploss_model is not None:
                        input_target = torch.cat(
                            (input[:, :-1], target[:, j : j + 1, :self.num_prognostic]), dim=1
                        )
                        parts["perceptual"] = (
                            self.ploss_model(input, input_target)
                            * self.config["perceptual_loss"]
                        )
                    if self.bsp_module is not None:
                        bsp_per_var = self.bsp_module(
                            output, target[:, j : j + 1, :self.num_prognostic]
                        )
                        bsp_term = (self._bsp_var_weight * bsp_per_var).mean()
                        if self.bsp_warmup_epochs > 0:
                            warmup_frac = min(1.0, (epoch + 1) / self.bsp_warmup_epochs)
                        else:
                            warmup_frac = 1.0
                        bsp_weight_eff = self.bsp_weight * warmup_frac
                        if i == 0 and ismain():
                            base = loss_total(parts).detach().item()
                            bsp_raw = bsp_term.detach().item()
                            bsp_scaled = bsp_weight_eff * bsp_raw
                            print(
                                f"[bsp diag] epoch first batch  "
                                f"{self.config['loss']}={base:.4e}  "
                                f"bsp_raw={bsp_raw:.4e}  "
                                f"bsp_scaled={bsp_scaled:.4e}  "
                                f"warmup={warmup_frac:.3f}  "
                                f"ratio={bsp_scaled/max(base,1e-12):.3f}",
                                flush=True,
                            )
                        # A scalar part, like `perceptual`: nothing reads the
                        # training-side `parts` but `loss_total`, and the table
                        # is built from `per_var` and from validation.
                        parts["bsp"] = bsp_weight_eff * bsp_term
                    loss = loss_total(parts)
                else:
                    # Detach rather than no_grad(): no_grad corrupts the
                    # autocast weight cache gradient checkpointing recomputes from.
                    # output = output.detach()  # pushforward disabled: full BPTT
                    # Clip before feeding back so training matches inference.
                    # Gradient flows through every step here (the detach above
                    # is off), so this zeros it on clipped cells -- accepted.
                    # Not on the final step, where the loss is taken.
                    output = self._bounds.apply(output)
                    if self._masks_prognostic is not None:
                        output = output * self._masks_prognostic
                    input = torch.cat(
                        (input[:, 1:], input[:, 0:1]), dim=1
                    )  # shift the input
                    input[:, -1, :self.num_prognostic] = output[:, 0]
                    if self.num_forcing > 0:
                        input[:, -1, self.num_prognostic:self.num_prognostic + self.num_forcing] = target[:, j, self.num_prognostic:]
                        if self._persist_ch:  # override with held analysis-time value
                            input[:, -1, self._persist_ch] = persist_vals
            # backward must run inside autocast so that gradient checkpointing
            # recomputes activations under the same dtype context as forward
            loss.backward()
            amp_ctx.__exit__(None, None, None)
            if self._reduce_loss_grad:
                # AVG, matching what DDP hands the model: shards are padded to
                # equal size, so the mean over ranks is the full-batch gradient.
                dist.all_reduce(self.loss_params.grad, op=dist.ReduceOp.AVG)
            self.optimizer.step()
            tr_loss_sum += loss.detach()
            k_loss_sum[k_eff - 1] += loss.detach()
            tr_loss_count += 1
            if track_gpu:
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_end.record()
                gpu_events.append((ev_start, ev_end))
            if ismain() and (i == 0 or (i + 1) % self.print_rate == 0):
                lr_info = "lr %.2e" % self.optimizer.param_groups[0]["lr"]
                if self.loss_params is not None:
                    lr_info += "  ulr %.2e" % self.optimizer.param_groups[1]["lr"]
                # Against its own k-cohort from last epoch: a bare batch loss
                # mostly reports which k was drawn.
                batch_loss = loss.item()
                ref = self._k_loss_ref
                if steps == 1:
                    cohort = ""
                elif ref is not None and np.isfinite(ref[k_eff - 1]):
                    cohort = "  (k=%d mean %+.2f, %+.2f)" % (
                        k_eff, ref[k_eff - 1], batch_loss - ref[k_eff - 1])
                else:
                    cohort = "  (k=%d)" % k_eff
                print(
                    "  train  [%*d/%d]  loss %+.3e%s   %s"
                    % (self.train_w, i + 1, len(self.train_dataloader),
                       batch_loss, cohort, lr_info)
                )
            if hasattr(self, "lr_scheduler"):
                self.lr_scheduler.step_update(epoch * len(self.train_dataloader) + i)
                # Restore fixed LR for loss params — scheduler overwrites all
                # param groups, but uncertainty weights should not follow the
                # cosine/warmup schedule or scale with batch size / world size.
                if self.loss_params is not None:
                    self.optimizer.param_groups[1]["lr"] = self.uncertainty_lr
        epoch_time = timeit.default_timer() - epoch_start
        loss_mean = tr_loss_sum / tr_loss_count  # over this rank's batches
        if self.conn.isdistributed:
            # DistributedSampler pads to equal batch counts, so a plain average
            # is the mean over all of train. k_cnt needs no reduce: k_rng is
            # seeded by epoch, so every rank drew the same k sequence.
            dist.all_reduce(loss_mean, op=dist.ReduceOp.AVG)
            dist.all_reduce(k_var_sum, op=dist.ReduceOp.AVG)
            dist.all_reduce(k_loss_sum, op=dist.ReduceOp.AVG)
        train_loss = loss_mean.item()
        logs = {"loss": train_loss}
        cnt = k_cnt.cpu().numpy()
        safe = np.where(cnt > 0, cnt, 1.0)
        self._train_by_k = np.where(
            cnt[:, None] > 0, k_var_sum.cpu().numpy() / safe[:, None], np.nan)
        self._k_loss_ref = np.where(
            cnt > 0, k_loss_sum.cpu().numpy() / safe, np.nan)
        if ismain():
            gpu = ""
            if track_gpu:
                # .item() above syncs CUDA; now the event times are readable.
                gpu = "  (gpu %.1fs)" % (
                    sum(a.elapsed_time(b) for a, b in gpu_events) / 1000.0)
            print(
                "  train  time %7.1fs%s   train_loss %+.4e   [all ranks]"
                % (epoch_time, gpu, train_loss)
            )
        return epoch_time, logs

    def _all_reduce_np(self, value, op=dist.ReduceOp.AVG):
        """All-reduce a scalar or small array across ranks, returning like-for-like.

        all_reduce rather than reduce-to-0: wandb is initialised on every
        rank % 8 == 0, so those ranks must hold the real value too, not the
        partial that dist.reduce would leave them with.
        """
        t = torch.as_tensor(
            np.ascontiguousarray(value), device=self.device, dtype=torch.float64
        )
        dist.all_reduce(t, op=op)
        out = t.cpu().numpy()
        # ascontiguousarray makes a 0-d input shape (1,), so test the input's
        # rank; .item() because float() on a shape-(1,) array is deprecated.
        return out.item() if np.ndim(value) == 0 else out.reshape(np.shape(value))

    def validate_one_epoch(self, epoch):
        val_time = 0
        val_loss = []
        val_n = []
        val_per_var = []
        val_parts = []          # per-variable loss terms, for the table footer
        val_per_var_rmse_phy = []
        steps = self.config["steps"]
        denorm = self.val_dataloader.dataset._custom_denormalize
        prognostic_channels = self.val_dataloader.dataset._prognostic_channels
        # Without this, DropPath / Dropout stay active and the reported
        # val_discharge_rmse diverges from inference.py (which runs in
        # eval mode). On apr12_small_v2 the train-mode value was ~32 vs
        # ~27 in eval mode on the same 2023 data.
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for i, (input, target, _) in enumerate(self.val_dataloader):
                val_start = timeit.default_timer()
                input, target = input.to(self.device), target.to(self.device)
                if self._masks_prognostic is not None:
                    target[:, :, :self.num_prognostic] = target[:, :, :self.num_prognostic] * self._masks_prognostic
                # Snapshot analysis-time value of any persistence-forced channels
                persist_vals = (input[:, -1, self._persist_ch].clone()
                                if self._persist_ch else None)
                amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp)
                amp_ctx.__enter__()
                per_var_accum = 0
                parts_accum = {}
                per_step_mse_phy = []  # per-step MSE for each rollout step
                for j in range(steps):  # multistep rollout
                    output = self.model(input)
                    if self._masks_prognostic is not None:
                        output = output * self._masks_prognostic
                    parts, per_var = self.criterion(output, target[:, j : j + 1, :self.num_prognostic])
                    per_var_accum = per_var_accum + per_var
                    for key, term in parts.items():
                        parts_accum[key] = parts_accum.get(key, 0) + term
                    # Clip after the loss above but before the physical metrics
                    # and feed-back: the loss stays comparable with training,
                    # the metrics with inference. Re-mask after — see inference.py.
                    output = self._bounds.apply(output)
                    if self._masks_prognostic is not None:
                        output = output * self._masks_prognostic
                    # Physical-scale MSE (denormalized) — prognostic variables only
                    output_phy = denorm(output[:, 0], prognostic_channels).unsqueeze(1)
                    target_phy = denorm(target[:, j, :self.num_prognostic], prognostic_channels).unsqueeze(1)
                    if self._masks_prognostic is not None:
                        # Average only over unmasked (valid CONUS) pixels
                        pmask = self._masks_prognostic  # (C, H, W)
                        n_valid = pmask.sum(dim=(1, 2)).float()  # (C,)
                        sq_err = torch.square(output_phy - target_phy) * pmask
                        per_step_mse_phy.append(sq_err.sum(dim=(0, 1, 3, 4)) / (output_phy.shape[0] * n_valid))
                    else:
                        per_step_mse_phy.append(torch.square(output_phy - target_phy).mean(dim=(0, 1, 3, 4)))
                    input = torch.cat(
                        (input[:, 1:], input[:, 0:1]), dim=1
                    )  # shift the input
                    input[:, -1, :self.num_prognostic] = output[:, 0]
                    if self.num_forcing > 0:
                        input[:, -1, self.num_prognostic:self.num_prognostic + self.num_forcing] = target[:, j, self.num_prognostic:]
                        if self._persist_ch:  # override with held analysis-time value
                            input[:, -1, self._persist_ch] = persist_vals
                    if self.ploss_model is not None:
                        ploss = 0.0
                        input_target = torch.cat(
                            (input[:, :-1], target[:, j : j + 1, :self.num_prognostic]), dim=1
                        )
                        ploss = (
                            ploss
                            + self.ploss_model(input, input_target)
                            * self.config["perceptual_loss"]
                        )
                # Mean over leads: matches the training objective in expectation
                # (k ~ U{1, steps}). The last iteration alone scores only lead N.
                per_var_accum = per_var_accum / steps
                parts_accum = {k: v / steps for k, v in parts_accum.items()}
                if self.ploss_model is not None:
                    parts_accum["perceptual"] = ploss  # scalar, and last lead only
                loss = loss_total(parts_accum)
                amp_ctx.__exit__(None, None, None)
                val_loss.append(loss.item())
                val_n.append(input.shape[0])
                val_per_var.append(per_var_accum.cpu().numpy())
                val_parts.append({
                    k: v.detach().float().cpu().numpy()
                    for k, v in parts_accum.items() if v.dim() > 0
                })
                val_per_var_rmse_phy.append([m.cpu().numpy() for m in per_step_mse_phy])
                val_end = timeit.default_timer()
                val_time += val_end - val_start
        if was_training:
            self.model.train()
        # Weighted by batch size so each sample counts equally -- the final
        # batch may be smaller.
        n = np.array(val_n)
        loss_local = np.average(val_loss, weights=n)
        per_var_local = np.average(val_per_var, axis=0, weights=n)
        parts_local = {k: np.average([p[k] for p in val_parts], axis=0, weights=n)
                       for k in val_parts[0]}
        # val_per_var_rmse_phy: list of (steps, num_prognostic) arrays
        mse_phy_local = np.average(val_per_var_rmse_phy, axis=0, weights=n)
        # Worst single batch: a lone blown-up date barely shifts the pooled
        # figure. Diagnostic; never selected on.
        rmse_batches = np.sqrt(np.array(val_per_var_rmse_phy).mean(axis=1)[:, 0])
        rmse_worst_local = float(rmse_batches.max())
        # Reduce before anything reads these, so print, wandb and selection
        # agree. MSE crosses the wire, root taken once below: averaging
        # per-rank RMSEs is biased low by Jensen.
        if self.conn.isdistributed:
            loss_full = self._all_reduce_np(loss_local)
            per_var_full = self._all_reduce_np(per_var_local)
            parts_full = {k: self._all_reduce_np(v)
                          for k, v in parts_local.items()}
            mse_phy_full = self._all_reduce_np(mse_phy_local)
        else:
            loss_full, per_var_full = loss_local, per_var_local
            parts_full = parts_local
            mse_phy_full = mse_phy_local
        per_step_rmse_phy = np.sqrt(mse_phy_full)  # (steps, num_prognostic)
        # Mean MSE across leads, one root -- not a mean of per-lead RMSEs.
        rmse_phy_pooled = np.sqrt(mse_phy_full.mean(axis=0))  # (num_prognostic,)
        discharge_rmse = float(rmse_phy_pooled[0])
        logs = {"val_loss": loss_full, "val_discharge_rmse": discharge_rmse}
        if steps > 1:
            for k in range(steps):
                logs["val_discharge_rmse_step%d" % (k + 1)] = float(
                    per_step_rmse_phy[k, 0]
                )
        logs["val_discharge_rmse_worst"] = (
            self._all_reduce_np(rmse_worst_local, op=dist.ReduceOp.MAX)
            if self.conn.isdistributed
            else rmse_worst_local
        )
        self._val_table = (per_var_full, list(per_step_rmse_phy), parts_full)
        if ismain():
            print(
                "  valid  time %7.1fs   val_loss %+.4e   discharge_rmse %.4e"
                "   worst %.2e   [all ranks]"
                % (val_time, loss_full, discharge_rmse,
                   logs["val_discharge_rmse_worst"])
            )
        return val_time, logs

    def mem_prof(self):
        torch.cuda.memory._record_memory_history(max_entries=100000)
        self.model = self.get_model()
        self.ploss_model = None
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=1e-5,
            amsgrad=False,
            betas=(0.9, 0.999),
            eps=1e-14,
            weight_decay=self.config["parameters"]["weight_decay"],
            fused=True,
        )
        torch.cuda.reset_peak_memory_stats()
        _, _ = self.train_one_epoch(0)
        peak = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.max_memory_reserved() / 1024**3
        print(f"peak GPU memory: allocated={peak:.2f} GB, reserved={reserved:.2f} GB", flush=True)
        torch.cuda.memory._dump_snapshot(f"memory_prof.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    parser.add_argument("--mem_prof", action="store_true", help="memory profiling mode")
    parser.add_argument("--gpu_prof", action="store_true", help="track per-epoch GPU compute time")
    args = parser.parse_args()

    # Environment banner -- every benchmark log should say which toolchain and
    # which silicon produced its timings. Backfill hands out mixed A100 40GB /
    # 80GB nodes, so the GPU name is not a constant across jobs.
    if os.environ.get("RANK", "0") == "0":
        _gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print(
            f"[env] torch={torch.__version__} cuda={torch.version.cuda} "
            f"cudnn={torch.backends.cudnn.version()} gpu={_gpu} "
            f"world_size={os.environ.get('WORLD_SIZE', '1')}",
            flush=True,
        )

    config = load_yaml_config(args.yaml_config)
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    os.makedirs(config["outdir"], exist_ok=True)
    save_yaml_config(config, os.path.join(config["outdir"], "config.resolved.yaml"))
    if not args.mem_prof:
        tr = trainer(config, args)
        tr.train()
    else:
        # Memory profiling only needs enough samples to run a single epoch.
        def _iso(d):
            return str(np.datetime64(d, "D"))
        tr_start = config["splits"]["train_range"][0]
        train_end = _iso(np.datetime64(str(tr_start)) + np.timedelta64(60, "D"))
        val_start = _iso(np.datetime64(train_end) + np.timedelta64(1, "D"))
        val_end = _iso(np.datetime64(val_start) + np.timedelta64(6, "D"))
        test_start = _iso(np.datetime64(val_end) + np.timedelta64(1, "D"))
        test_end = _iso(np.datetime64(test_start) + np.timedelta64(6, "D"))
        config["splits"]["train_range"] = [_iso(tr_start), train_end]
        config["splits"]["val_range"] = [val_start, val_end]
        config["splits"]["test_range"] = [test_start, test_end]
        tr = trainer(config, args)
        tr.mem_prof()
