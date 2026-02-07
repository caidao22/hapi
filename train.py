#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.optim as optim
import timeit
import numpy as np
import shutil
import argparse
from ruamel.yaml import YAML
import os
import wandb

from lr_scheduler import build_scheduler
from dataloader import get_dataloaders

import torch.distributed as dist
from distributed import (
    DistributedSetup,
    ismain,
    islocalmain,
    barrier,
    reduce_scalar,
    all_reduce_scalar,
)

from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from models.swin_transformer_v2 import SwinTransformerV2
from loss import build_loss, weighted_mse, PerceptualLoss

torch.backends.cudnn.allow_tf32 = False  # default is true
torch.backends.cuda.matmul.allow_tf32 = True  # default is false

print_summary = True


def _format_var_table(var_names, per_var_losses, prior_wt=None, unc_wt=None, indent=8):
    """Return a formatted vertical table of per-variable losses and weights.

    Args:
        var_names:      list of variable names (all output variables).
        per_var_losses: per-variable loss values (all output variables).
        prior_wt:       prior weights from config (prognostic variables only), or None.
        unc_wt:         learned uncertainty weights, i.e. exp(-log_vars)
                        (prognostic variables only), or None.
        indent:         number of leading spaces for centering.
    """
    losses = per_var_losses.cpu().numpy() if hasattr(per_var_losses, 'cpu') else per_var_losses
    p_vals = None
    if prior_wt is not None:
        p_vals = prior_wt.detach().cpu().numpy() if hasattr(prior_wt, 'cpu') else prior_wt
    u_vals = None
    if unc_wt is not None:
        u_vals = unc_wt.detach().cpu().numpy() if hasattr(unc_wt, 'cpu') else unc_wt

    name_w = max(len(n) for n in var_names)
    pad = ' ' * indent

    # Build header
    header = f"{pad}{'Variable':<{name_w}}  {'Per-Var Loss':>12}"
    sep_parts = [pad + '─' * name_w, '─' * 12]
    if p_vals is not None:
        header += f"  {'Prior Wt':>12}"
        sep_parts.append('─' * 12)
    if u_vals is not None:
        header += f"  {'Unc. Wt':>12}"
        sep_parts.append('─' * 12)
    sep = '  '.join(sep_parts)

    lines = [header, sep]
    for i, (name, loss) in enumerate(zip(var_names, losses)):
        row = f"{pad}{name:<{name_w}}  {loss:>12.2e}"
        if p_vals is not None:
            row += f"  {p_vals[i]:>12.2e}" if i < len(p_vals) else f"  {'':>12}"
        if u_vals is not None:
            row += f"  {u_vals[i]:>12.2e}" if i < len(u_vals) else f"  {'':>12}"
        lines.append(row)
    lines.append(sep)
    return '\n'.join(lines)


class trainer:
    def __init__(self, config, args, data_percentage_range=(0, 100)):
        """
        data_percentage_range: [0,100] corresponds to all the data; [0,50] the first half; [50, 100] the second half
        """
        self.config = config
        self.args = args
        self.conn = DistributedSetup()
        self.device = self.conn.device
        load_variables = config["in_variables"]
        fv = np.load(
            f"{config['inputdir']}/{load_variables[0]}_{config['step_interval_tag']}_{config['years']}.npy",
            mmap_mode="r",
        )
        # read shape without loading the file
        fvshape = list(fv.shape)
        self.grid_size = (fvshape[-2], fvshape[-1])
        start_idx, end_idx = [fvshape[0] * i // 100 for i in data_percentage_range]
        fvshape[0] = end_idx - start_idx

        if ismain() and not os.path.exists(config["outdir"]):
            os.makedirs(config["outdir"])
        self.config["checkpoint_path"] = config["outdir"]  # add a new entry
        if "mmapdir" in config and config["mmapdir"]:
            if ismain():
                tr_start = timeit.default_timer()
            # when using mmap, only one process from each node needs to write into the file
            if islocalmain():
                for var in load_variables:
                    src_file = f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy"
                    dst_file = f"{config['mmapdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy"
                    if not os.path.exists(dst_file):
                        shutil.copy(src_file, dst_file)
                    else:
                        src_size = os.path.getsize(src_file)
                        dst_size = os.path.getsize(dst_file)
                        if dst_size != src_size:
                            shutil.copy(src_file, dst_file)
            dummy = all_reduce_scalar(
                0, self.device
            )  # barrier() does not work as expected, using all_reduce as a workaround
            barrier(self.device)
            if ismain():
                elapsed = timeit.default_timer() - tr_start
                print(
                    f"Prepraring memory-mapped data files takes {elapsed:.3f}s. This may be slow if the files do not exist in {config['mmapdir']}."
                )
            data_array = []
            for var in load_variables:
                onevar = np.load(
                    f"{config['mmapdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy",
                    mmap_mode="r",
                )
                data_array.append(onevar[start_idx:end_idx])
        else:
            data_array = np.empty([len(load_variables), *fvshape], dtype=np.float32)
            for k, var in enumerate(load_variables):
                fv = np.load(
                    f"{config['inputdir']}/{var}_{config['step_interval_tag']}_{config['years']}.npy"
                )
                fv = fv[start_idx:end_idx]
                data_array[k, :] = fv[:]
        # set up mask on every process
        if ismain():
            tr_start = timeit.default_timer()
        masks = np.empty([len(load_variables), fvshape[-2], fvshape[-1]], dtype=bool)
        for k in range(len(load_variables)):
            masks[k] = np.all(data_array[k][:] == 0, axis=0)
        masks = np.invert(masks)
        self.masks = torch.from_numpy(masks).to(device=self.device)
        if ismain():
            elapsed = timeit.default_timer() - tr_start
            print(f"Computing physical masks takes {elapsed:.3f}s.")

        # set up normalization method for each variable
        if "custom_norm" in config and config["custom_norm"]:
            custom_norm = config["custom_norm"]
        else:
            custom_norm = []
        if "history_size" in config:
            self.history_size = config["history_size"]
        else:
            self.history_size = 2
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
                    f"Pretraindir is the same with outdir: {filepath}"
                )
            if not self.checkpoint_exists(
                load_best=False, filepath=self.config["pretraindir"]
            ):
                self.config["fine_tune"] = False
                if ismain():
                    print(f"Fine-tuning disabled: checkpoint not found.")

        if self.config["hot_start"] or self.config["fine_tune"]:
            compute_stats = False
        else:
            compute_stats = True
        (
            self.train_dataloader,
            self.val_dataloader,
            self.train_sampler,
            self.val_sampler,
        ) = get_dataloaders(
            config["batch_size"],
            data_array,
            in_channels=[*range(len(config["in_variables"]))],
            out_channels=[*range(len(config["out_variables"]))],
            custom_norm=custom_norm,
            distributed=self.conn.isdistributed,
            device=self.conn.device,
            steps=config["steps"],
            dt=1,  # 3 corresponds to 6hr interval for 2-hourly data; 1 corresponds to 24hr interval for daily data
            split=(0.9, 0.1),
            history_size=self.history_size,
            masks=self.masks.to("cpu"),
            stats_path=f"{config['inputdir']}/normalization_stats.npz",  # save stats to file so that they can be reused in following runs
        )
        if ismain():
            elapsed = timeit.default_timer() - tr_start
            print(f"Creating dataloaders takes {elapsed:.3f}s.")
            if print_summary and compute_stats:
                print("===========================================================")
                print("Variable             Center        Scale        Nonzeromins")
                print("===========================================================")
                ds = self.train_dataloader.dataset
                for i, var in enumerate(config["in_variables"]):
                    print(
                        "%-16.16s    %10.3e    %10.3e    %10.3e"
                        % (var, ds.centers[i], ds.scales[i], ds.nonzeromins[i])
                    )
                print("===========================================================")
        self.print_rate = max(
            1, len(self.train_dataloader) // 4
        )  # frequency of printing the details
        # Choose variables for loss calculations
        self.num_static = config.get("num_static", 0)
        self.criterion, self.loss_params = build_loss(config, self.device)
        # validation metric (weighted MSE) — prognostic variables only
        num_prognostic = len(config["out_variables"]) - self.num_static
        if "prior_weights" in config:
            val_w = config["prior_weights"] + [0.0] * self.num_static
            self._val_weight = torch.tensor(val_w, device=self.device)
        else:
            self._val_weight = torch.tensor(
                [1.0] * num_prognostic + [0.0] * self.num_static, device=self.device
            )
        # save learning rates that need to scaled with effective batch size
        self.base_lr = self.config["parameters"]["base_lr"]
        self.warmup_lr = self.config["parameters"]["warmup_lr"]
        self.min_lr = self.config["parameters"]["min_lr"]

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
        if self.config["parameters"]["model"] == "swinv2":
            model = SwinTransformerV2(
                img_size=self.grid_size,
                in_chans=len(self.config["in_variables"]),
                out_chans=len(self.config["out_variables"]),
                history_size=self.history_size,
                patch_size=self.config["parameters"]["patch_size"],
                embed_dim=embed_dim,
                window_size=self.config["parameters"]["window_size"],
                patch_norm=False,
                drop_path_rate=0.1,
                ape=True,  # Combine absolute PE with relative PE
                depths=tuple(map(int, self.config["parameters"]["depths"].split())),
                num_heads=tuple(
                    len(self.config["in_variables"]) * 2**i for i in range(4)
                ),
                use_checkpoint=use_checkpoint,
                gated_attn=gated_attn,
                use_skip_connections=use_skip_connections,
                use_fused_attn=use_fused_attn,
            ).to(self.device, dtype=torch.get_default_dtype())
        elif self.config["parameters"]["model"] == "swinrope":  # TODO: add history_size
            from models.swin_transformer_rope import RoPESwinTransformer

            model = RoPESwinTransformer(
                img_size=self.grid_size,
                in_chans=len(self.config["in_variables"]),
                out_chans=len(self.config["out_variables"]),
                patch_size=self.config["parameters"]["patch_size"],
                embed_dim=embed_dim,
                window_size=self.config["parameters"]["window_size"],
                patch_norm=False,
                drop_path_rate=0.1,
                ape=False,  # absolute position embedding
                depths=tuple(map(int, self.config["parameters"]["depths"].split())),
                num_heads=tuple(
                    len(self.config["in_variables"]) * 2**i for i in range(4)
                ),
                rope_theta=10.0,
                rope_mixed=True,
                use_rpb=False,
            ).to(self.device, dtype=torch.get_default_dtype())
        else:
            raise NotImplementedError(
                f"Unkown model: {self.config['parameters']['model']}"
            )

        if self.conn.isdistributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.conn.gpu],
                output_device=self.conn.gpu,
                static_graph=True,
            )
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
        return model

    def train(self):
        if self.config["wandblogger"]:
            if (
                self.conn.isdistributed and self.conn.rank % 8 == 0
            ):  # culprit: wandb sweep does not work for multi-rank training since config parameters do not exist on some ranks
                run = wandb.init(
                    dir=self.config["outdir"],
                    project="swin-flood",
                    group=self.config["group"],
                    id=self.config["group"] + "_rank" + str(self.conn.rank),
                    resume=("allow" if self.config["hot_start"] else None),
                    # config=self.config["parameters"], # buggy init() changes entry type to string
                )
            else:
                run = wandb.init(
                    dir=self.config["outdir"],
                    project="swin-flood",  # config=self.config # buggy init() changes entry type to string
                )
            self.config["parameters"].update(
                run.config
            )  # wandb sweep config may override run.config
        # scale the learning rate for DDP
        self.config["parameters"]["base_lr"] = (
            self.config["batch_size"] * self.conn.world_size * self.base_lr
        )
        self.config["parameters"]["warmup_lr"] = (
            self.config["batch_size"] * self.conn.world_size * self.warmup_lr
        )
        self.config["parameters"]["min_lr"] = (
            self.config["batch_size"] * self.conn.world_size * self.min_lr
        )
        self.current_epoch = 0
        self.best_val_metric = float("inf")
        self.model = self.get_model()
        self.ploss_model = None
        if "perceptual_loss" in self.config and self.config["perceptual_loss"] != 0:
            self.ploss_model = PerceptualLoss(
                self.model.num_layers - 1, self.model.forward_features, nn.L1Loss()
            ).to(self.device, dtype=torch.get_default_dtype())
        if self.config["wandblogger"] and not self.conn.isdistributed:
            # track gradients
            wandb.watch(self.model)
        param_groups = [
            {
                "params": list(self.model.parameters()),
                "lr": self.config["parameters"]["base_lr"],
                "weight_decay": self.config["parameters"]["weight_decay"],
            },
        ]
        if self.loss_params is not None:
            param_groups.append(
                {
                    "params": [self.loss_params],
                    "lr": 1e-3,  # higher LR for scalar uncertainty params
                    "weight_decay": 0.0,  # no decay — let them move freely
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
            self.restore_checkpoint(load_best=False, filepath=self.config["outdir"])
        elif self.config["fine_tune"]:
            self.restore_checkpoint(
                load_best=False, filepath=self.config["pretraindir"], modelonly=True
            )
            self.best_val_metric = float("inf")  # reset the best metric
        # training loop
        for epoch in range(self.current_epoch, self.config["parameters"]["epochs"]):
            if self.conn.isdistributed:
                self.train_sampler.set_epoch(epoch)
                if not self.config["no_validation"]:
                    self.val_sampler.set_epoch(epoch)
            tr_time, tr_logs = self.train_one_epoch(epoch)
            if not self.config["no_validation"]:
                val_time, val_logs = self.validate_one_epoch(epoch)
            if self.config["wandblogger"]:
                if not self.config["no_validation"]:
                    wandb.log(
                        {
                            "train_loss": tr_logs["loss"],
                            "val_loss": val_logs["val_loss"],
                        },
                        step=epoch,
                    )
                else:
                    wandb.log({"train_loss": tr_logs["loss"]}, step=epoch)
            if self.conn.isdistributed and not self.config["no_validation"]:
                val_logs["val_loss"] = reduce_scalar(
                    val_logs["val_loss"], self.device, op=dist.ReduceOp.AVG
                )  # reduce to rank 0 by default
            if ismain() and not self.config["no_validation"]:
                if val_logs["val_loss"] < self.best_val_metric:
                    self.best_val_metric = val_logs["val_loss"]
                    is_best = True
                else:
                    is_best = False
                state = {
                    "epoch": epoch + 1,
                    "best_val_metric": val_logs["val_loss"],
                    "model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "train_centers": self.train_dataloader.dataset.centers,
                    "train_scales": self.train_dataloader.dataset.scales,
                    "train_nonzeromins": self.train_dataloader.dataset.nonzeromins,
                    "loss_params": self.loss_params.detach().cpu() if self.loss_params is not None else None,
                }
                self.save_checkpoint(
                    state, is_best, filepath=self.config["checkpoint_path"]
                )
            barrier()
        if self.config["wandblogger"] and self.conn.isdistributed:
            wandb.finish()

    def save_checkpoint(self, state, is_best, filepath=".", filename="checkpoint"):
        modelfile = filepath + "/" + filename + ".pth.tar"
        torch.save(state, modelfile)
        if is_best:
            shutil.copy(modelfile, filepath + "/model_best.pth.tar")

    def checkpoint_exists(self, load_best, filepath=".", filename="checkpoint"):
        modelfile = filepath + (
            "/model_best.pth.tar" if load_best else "/" + filename + ".pth.tar"
        )
        if not os.path.exists(modelfile):
            return False
        else:
            return True

    def restore_checkpoint(
        self,
        load_best,
        filepath=".",
        filename="checkpoint",
        modelonly=False,
    ):
        modelfile = filepath + (
            "/model_best.pth.tar" if load_best else "/" + filename + ".pth.tar"
        )
        state = torch.load(modelfile, map_location="cpu", weights_only=False)
        if "best_val_metric" in state:
            self.best_val_metric = state["best_val_metric"]
            if ismain():
                print(
                    "Restoring checkpoint at Epoch %d with the metric %1.2e (global)"
                    % (state["epoch"], self.best_val_metric)
                    + (" (best)" if load_best else "")
                )
        nn.modules.utils.consume_prefix_in_state_dict_if_present(
            state["model_state"], "module."
        )
        if self.conn.world_size == 1:
            self.model.load_state_dict(state["model_state"])
        else:
            self.model.module.load_state_dict(state["model_state"])
        if not modelonly:
            # Handle optimizer state dict that may have fewer parameters
            # (e.g. checkpoints saved before adding learnable loss params)
            saved_opt = state["optimizer_state"]
            try:
                self.optimizer.load_state_dict(saved_opt)
            except (ValueError, RuntimeError) as e:
                if ismain():
                    print(
                        "Warning: cannot restore optimizer state (%s). "
                        "Optimizer starts fresh." % e
                    )
            
            self.current_epoch = state["epoch"]
        if "train_centers" in state and "train_scales" in state:
            if hasattr(self, "train_dataloader"):
                self.train_dataloader.dataset.set_centers_scales(
                    state["train_centers"], state["train_scales"]
                )
            if hasattr(self, "val_dataloader"):
                self.val_dataloader.dataset.set_centers_scales(
                    state["train_centers"], state["train_scales"]
                )
            if hasattr(self, "test_dataloader"):
                self.test_dataloader.dataset.set_centers_scales(
                    state["train_centers"], state["train_scales"]
                )
        if "train_nonzeromins" in state:
            if hasattr(self, "train_dataloader"):
                self.train_dataloader.dataset.set_nonzeromins(
                    state["train_nonzeromins"]
                )
            if hasattr(self, "val_dataloader"):
                self.val_dataloader.dataset.set_nonzeromins(state["train_nonzeromins"])
            if hasattr(self, "test_dataloader"):
                self.test_dataloader.dataset.set_nonzeromins(state["train_nonzeromins"])
        if "loss_params" in state and self.loss_params is not None:
            saved_lp = state["loss_params"]
            # Handle old checkpoint format where loss_params was a list
            if isinstance(saved_lp, list):
                saved_lp = saved_lp[0] if saved_lp else None
            if saved_lp is not None and saved_lp.shape == self.loss_params.shape:
                self.loss_params.data.copy_(saved_lp.to(self.loss_params.device))
            else:
                if ismain():
                    print("Warning: loss_params shape mismatch; resetting learned weights.")
                if self.loss_params in self.optimizer.state:
                    del self.optimizer.state[self.loss_params]

    def train_one_epoch(self, epoch):
        tr_time = 0
        tr_loss = []
        steps = self.config["steps"]
        for i, (input, target, _) in enumerate(self.train_dataloader):
            tr_start = timeit.default_timer()
            input, target = input.to(self.device), target.to(self.device)
            if self.masks is not None:
                target = target * self.masks[: target.shape[-3]]
            self.optimizer.zero_grad()
            loss = 0
            for j in range(steps):  # multistep rollout
                output = self.model(input)  # input [B T C H W]
                if self.masks is not None:
                    output = output * self.masks[: output.shape[-3]]
                if self.train_dataloader.dataset.nonzeromins is not None:
                    # denoising
                    for k in range(output.shape[-3] - self.num_static):
                        nzmin, center, scale = (
                            self.train_dataloader.dataset.nonzeromins[k].to(
                                self.device
                            ),
                            self.train_dataloader.dataset.centers[k].to(self.device),
                            self.train_dataloader.dataset.scales[k].to(self.device),
                        )
                        if nzmin > 0:
                            scaled_threshold = (nzmin - center) / scale
                            kvar = output[..., k, :, :]
                            kvar = torch.where(
                                kvar < 0.5 * scaled_threshold, -center / scale, kvar
                            )
                            output[..., k, :, :] = kvar
                loss_scalar, per_var = self.criterion(output, target[:, j : j + 1])
                loss = loss + loss_scalar
                if ismain() and (i == 0 or (i + 1) % self.print_rate == 0):
                    if i == 0:
                        # Full table at first step of each epoch
                        prior_wt = torch.tensor(self.config["prior_weights"]) if "prior_weights" in self.config else None
                        unc_wt = torch.exp(-self.loss_params).detach() if self.loss_params is not None else None
                        print('\n' + _format_var_table(
                            self.config["out_variables"], per_var,
                            prior_wt=prior_wt, unc_wt=unc_wt,
                        ))
                input = torch.cat(
                    (input[:, 1:], input[:, 0:1]), dim=1
                )  # shift the input
                input[:, -1, : output.shape[-3] - self.num_static] = output[
                    :, 0, : output.shape[-3] - self.num_static
                ]  # exclude static variables, which are assumed to be the last variables
                if self.ploss_model is not None:
                    ploss = 0.0
                    input_target = torch.cat(
                        (input[:, :-1], target[:, j : j + 1]), dim=1
                    )
                    ploss = (
                        ploss
                        + self.ploss_model(input, input_target)
                        * self.config["perceptual_loss"]
                    )
            loss = loss / steps
            if self.ploss_model is not None:
                loss = loss + ploss
            loss.backward()
            self.optimizer.step()
            tr_loss.append(loss.item())
            tr_end = timeit.default_timer()
            tr_time += tr_end - tr_start
            if ismain() and (i == 0 or (i + 1) % self.print_rate == 0):
                wt_info = ""
                if self.loss_params is not None:
                    wt = torch.exp(-self.loss_params).detach()
                    wt_info = "  unc_wt:[%.2e,%.2e]" % (wt.min().item(), wt.max().item())
                step_w = len(str(len(self.train_dataloader)))
                print(
                    "  [%5d/%*d]  loss: %.2e  lr: %.2e%s"
                    % (
                        epoch + 1,
                        step_w,
                        i + 1,
                        loss.item(),
                        self.optimizer.param_groups[0]["lr"],
                        wt_info,
                    )
                )
            if hasattr(self, "lr_scheduler"):
                self.lr_scheduler.step_update(epoch * len(self.train_dataloader) + i)
                # Restore fixed LR for loss params (scheduler overwrites all groups)
                if self.loss_params is not None and len(self.optimizer.param_groups) > 1:
                    self.optimizer.param_groups[-1]["lr"] = 1e-3
        logs = {"loss": np.mean(tr_loss)}
        if ismain():
            print(
                "── Train Epoch %5d  │  time: %7.1fs  │  avg loss: %.2e"
                % (epoch + 1, tr_time, np.mean(tr_loss))
            )
        return tr_time, logs

    def validate_one_epoch(self, epoch):
        val_time = 0
        val_loss = []
        val_wmse = []
        steps = self.config["steps"]
        with torch.no_grad():
            for i, (input, target, _) in enumerate(self.val_dataloader):
                val_start = timeit.default_timer()
                input, target = input.to(self.device), target.to(self.device)
                if self.masks is not None:
                    target = target * self.masks[: target.shape[-3]]
                loss = 0
                wmse_accum = 0
                for j in range(steps):  # multistep rollout
                    output = self.model(input)
                    if self.masks is not None:
                        output = output * self.masks[: output.shape[-3]]
                    if self.train_dataloader.dataset.nonzeromins is not None:
                        # denoising
                        for k in range(output.shape[-3] - self.num_static):
                            nzmin, center, scale = (
                                self.val_dataloader.dataset.nonzeromins[k].to(
                                    self.device
                                ),
                                self.val_dataloader.dataset.centers[k].to(self.device),
                                self.val_dataloader.dataset.scales[k].to(self.device),
                            )
                            if nzmin > 0:
                                scaled_threshold = (nzmin - center) / scale
                                kvar = output[..., k, :, :]
                                kvar = torch.where(
                                    kvar < 0.5 * scaled_threshold, -center / scale, kvar
                                )
                                output[..., k, :, :] = kvar
                    loss_scalar, per_var = self.criterion(output, target[:, j : j + 1])
                    loss = loss + loss_scalar
                    wmse_accum = wmse_accum + weighted_mse(
                        output, target[:, j : j + 1], self._val_weight
                    )
                    input = torch.cat(
                        (input[:, 1:], input[:, 0:1]), dim=1
                    )  # shift the input
                    input[:, -1, : output.shape[-3] - self.num_static] = output[
                        :, 0, : output.shape[-3] - self.num_static
                    ]  # exclude static variables, which are assumed to be the last variables
                    if self.ploss_model is not None:
                        ploss = 0.0
                        input_target = torch.cat(
                            (input[:, :-1], target[:, j : j + 1]), dim=1
                        )
                        ploss = (
                            ploss
                            + self.ploss_model(input, input_target)
                            * self.config["perceptual_loss"]
                        )
                loss = loss / steps
                wmse_accum = wmse_accum / steps
                if self.ploss_model is not None:
                    loss = loss + ploss
                val_loss.append(loss.item())
                val_wmse.append(wmse_accum.item())
                val_end = timeit.default_timer()
                val_time += val_end - val_start
                if ismain() and (i == 0 or (i + 1) % self.print_rate == 0):
                    if i == 0:
                        # Full table at first validation step
                        prior_wt = torch.tensor(self.config["prior_weights"]) if "prior_weights" in self.config else None
                        print('\n' + _format_var_table(
                            self.config["out_variables"], per_var,
                            prior_wt=prior_wt,
                        ))
                    step_w = len(str(len(self.val_dataloader)))
                    print(
                        "  [%5d/%*d]  val_loss: %.2e"
                        % (epoch + 1, step_w, i + 1, loss.item())
                    )
        logs = {"val_loss": np.mean(val_loss), "val_wmse": np.mean(val_wmse)}
        if ismain():
            print(
                "── Valid Epoch %5d  │  time: %7.1fs  │  avg loss: %.2e  │  avg wmse: %.2e"
                % (epoch + 1, val_time, np.mean(val_loss), np.mean(val_wmse))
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
        _, _ = self.train_one_epoch(0)
        torch.cuda.memory._dump_snapshot(f"memory_prof.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml_config", default="./config/singlestep.yaml", type=str)
    parser.add_argument("--mem_prof", action="store_true", help="memory profiling mode")
    args = parser.parse_args()

    with open(os.path.abspath(args.yaml_config)) as stream:
        yaml = YAML()
        config = yaml.load(stream)
    if not args.mem_prof:
        tr = trainer(config, args)
        tr.train()
    else:
        tr = trainer(
            config, args, data_percentage_range=(0, 1)
        )  # use a small subset for memory profiling
        tr.mem_prof()
