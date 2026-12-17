import argparse
import os
import wandb

# Sweep over input history length (`history_size`, in days of input window).
# Unlike train_sweep.py (which only varies model architecture), this sweep
# changes a dataloader-side parameter, so the trainer must be rebuilt per run.
#
# Usage:
#   Create sweep:  python train_sweep_history.py --create_sweep
#   Run agent:     python train_sweep_history.py --sweep_id <ID> --gpu 0

parser = argparse.ArgumentParser()
parser.add_argument(
    "--yaml_config", default="./config/singlestep_5km_24hr_12var_sweep.yaml", type=str
)
parser.add_argument("--gpu", type=int, default=0, help="GPU device index")
parser.add_argument("--create_sweep", action="store_true", help="Create sweep and print ID, then exit")
parser.add_argument("--sweep_id", type=str, default=None, help="Existing sweep ID to join")
parser.add_argument("--inputdir", type=str, default=None, help="Override the YAML inputdir")
parser.add_argument("--file_label", type=str, default=None, help="Override the YAML file_label")
args = parser.parse_args()

WANDB_PROJECT = "hapi-history-sweep"

sweep_configuration = {
    "method": "grid",
    "name": "history-sweep",
    "metric": {
        "goal": "minimize",
        "name": "val_discharge_rmse",
    },
    # Hyperband is dropped for this 3-point grid: with so few configs, culling
    # weak runs doesn't free GPUs for promising ones (no spare configs to swap
    # in), and the epoch-5 comparison was unfair because models are still near
    # peak LR. Let all three runs finish.
    "parameters": {
        "history_size": {"values": [2, 3, 4]},
        "epochs": {"value": 150},
    },
}

if args.create_sweep:
    sweep_id = wandb.sweep(sweep=sweep_configuration, project=WANDB_PROJECT)
    print(f"SWEEP_ID={sweep_id}")
else:
    import torch
    from train import trainer
    from config_utils import (
        load_yaml_config,
        normalize_variable_config,
        save_yaml_config,
        validate_variable_config,
    )

    if args.sweep_id is None:
        sweep_id = wandb.sweep(sweep=sweep_configuration, project=WANDB_PROJECT)
    else:
        sweep_id = args.sweep_id
        if '/' not in sweep_id:
            api = wandb.Api()
            entity = api.default_entity
            sweep_id = f"{entity}/{WANDB_PROJECT}/{sweep_id}"

    base_config = load_yaml_config(args.yaml_config)
    base_config = normalize_variable_config(base_config)
    base_config = validate_variable_config(base_config)
    if args.inputdir:
        base_config["inputdir"] = args.inputdir
    if args.file_label:
        base_config["file_label"] = args.file_label
    base_config["outdir"] = "./sweep_workspace_history"
    base_config["hot_start"] = False
    base_config["save_checkpoint"] = False
    base_config["wandblogger"] = True
    base_config["wandb_project"] = WANDB_PROJECT
    os.makedirs(base_config["outdir"], exist_ok=True)
    save_yaml_config(base_config, os.path.join(base_config["outdir"], "config.resolved.yaml"))
    # Disable mmapdir to avoid read-write conflicts between parallel agents
    # sharing the same scratch files.
    base_config.pop("mmapdir", None)

    def safe_train():
        tr = None
        try:
            run = wandb.init(
                dir=base_config["outdir"],
                project=base_config.get("wandb_project", WANDB_PROJECT),
            )
            # Build a fresh config + trainer per run: history_size is consumed by
            # the dataloader at trainer construction, so it cannot be swapped in
            # afterwards the way model-arch params can.
            config = {**base_config, "parameters": dict(base_config["parameters"])}
            sweep_params = dict(run.config)
            if "history_size" in sweep_params:
                config["history_size"] = int(sweep_params.pop("history_size"))
            config["parameters"].update(sweep_params)
            tr = trainer(config, args, defaultgpu=args.gpu)
            tr.train()
        except KeyboardInterrupt:
            print("Run stopped by wandb early termination (KeyboardInterrupt).")
        except Exception as e:
            # See train_sweep.py: SIGINT inside PyTorch C++ becomes a bare
            # Exception with empty message instead of KeyboardInterrupt.
            if type(e) is Exception and str(e) == "":
                print("Run stopped by wandb early termination.")
            else:
                import traceback
                is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or (
                    "out of memory" in str(e).lower()
                ) or isinstance(getattr(e, "__cause__", None), torch.cuda.OutOfMemoryError)
                err_name = type(e).__name__
                print(f"{'OOM' if is_oom else err_name}: skipping this config.")
                traceback.print_exc()
                # Tag the failure mode accurately. Don't reuse `oom` for non-OOM
                # errors — that misled past sweep analysis. OOM still corrupts the
                # CUDA context, so we exit non-zero to let the wrapper restart with
                # a fresh process. Non-OOM failures (e.g. missing files, bad
                # config) are config-level: log and let the agent move on, but
                # signal exit 1 too so a missing-data crash doesn't silently end
                # the PBS job by exhausting the grid with failed runs.
                if is_oom:
                    wandb.log({"oom": True})
                else:
                    wandb.log({"failed": True, "error_type": err_name, "error": str(e)[:500]})
                wandb.finish()
                os._exit(1)
        finally:
            if tr is not None:
                tr.model = None
                tr.optimizer = None
                tr.lr_scheduler = None
                tr.train_dataloader = None
                tr.val_dataloader = None
            torch.cuda.empty_cache()
            import gc; gc.collect()
            wandb.finish()

    wandb.agent(sweep_id, function=safe_train)
