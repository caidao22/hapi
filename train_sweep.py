import argparse
from ruamel.yaml import YAML
import os
import torch
import wandb
from train import trainer

# Supports running multiple wandb agents in parallel on a multi-GPU node.
# Usage:
#   Create sweep:  python train_sweep.py --create_sweep
#   Run agent:     python train_sweep.py --sweep_id <ID> --gpu 0
#   Run 8 agents:  see scripts/run_lcrc_sweep.sh

parser = argparse.ArgumentParser()
parser.add_argument(
    "--yaml_config", default="./config/singlestep_5km_24hr_12var_small.yaml", type=str
)
parser.add_argument("--gpu", type=int, default=0, help="GPU device index")
parser.add_argument("--create_sweep", action="store_true", help="Create sweep and print ID, then exit")
parser.add_argument("--sweep_id", type=str, default=None, help="Existing sweep ID to join")
args = parser.parse_args()

sweep_configuration = {
    "method": "bayes",
    "name": "arch-sweep",
    "metric": {
        "goal": "minimize",
        "name": "val_discharge_rmse",
    },
    "early_terminate": {"type": "hyperband", "min_iter": 5, "eta": 3},
    "parameters": {
        "epochs": {"value": 20},
        "patch_size": {"values": [1, 2, 4]},
        "window_size": {"values": [4, 8]},
        "depths": {
            "values": ["1 2", "1 3", "2 3", "3 3", "1 1 4", "1 2 4", "1 2 8", "2 2 4", "2 2 8", "2 3 8", "3 3 8"]
        },
        "embed_dim": {"values": [48, 96, 144, 192]},
    },
}

if args.create_sweep:
    sweep_id = wandb.sweep(sweep=sweep_configuration, project="swin-flood-arch-sweep")
    print(f"SWEEP_ID={sweep_id}")
else:
    if args.sweep_id is None:
        # Create a new sweep and immediately run an agent
        sweep_id = wandb.sweep(sweep=sweep_configuration, project="swin-flood-arch-sweep")
    else:
        sweep_id = args.sweep_id
        # If sweep_id doesn't contain '/', add entity/project prefix
        if '/' not in sweep_id:
            api = wandb.Api()
            entity = api.default_entity
            sweep_id = f"{entity}/swin-flood-arch-sweep/{sweep_id}"

    with open(os.path.abspath(args.yaml_config)) as stream:
        yaml = YAML()
        config = yaml.load(stream)
    config["inputdir"] = "/lcrc/project/generative_hydrology/hongzh/5km_small"
    config["date_range"] = "202302-202304"
    config["batch_size"] = 12
    config["hot_start"] = False
    config["wandblogger"] = True
    config["wandb_project"] = "swin-flood-arch-sweep"
    # Disable mmapdir to avoid read-write conflicts between parallel agents
    # sharing the same scratch files. The sweep dataset is small enough to
    # fit in memory.
    config.pop("mmapdir", None)
    tr = trainer(config, args, defaultgpu=args.gpu)

    # Wrap tr.train() to gracefully handle OOM errors during sweep.
    # Some hyperparameter combinations (e.g. small patch_size + large embed_dim)
    # exceed GPU memory. Instead of crashing the agent, we catch OOM, report
    # infinite loss so the Bayesian optimizer learns to avoid that region, and
    # free GPU memory before the next trial.
    def safe_train():
        try:
            tr.train()
        except Exception as e:
            import traceback
            # Check if OOM-related (direct or wrapped in another exception)
            is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or (
                "out of memory" in str(e)
            ) or isinstance(getattr(e, "__cause__", None), torch.cuda.OutOfMemoryError)
            print(f"{'OOM' if is_oom else type(e).__name__}: skipping this config.")
            traceback.print_exc()
            wandb.log({"oom": True, "train_loss": float("inf"), "val_discharge_rmse": float("inf")})
        finally:
            tr.model = None
            tr.optimizer = None
            tr.lr_scheduler = None
            # Synchronize to clear any pending CUDA errors, then free memory.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            # wandb.finish() is called in train() on success, but on OOM
            # train() exits early, so finalize the run here.
            wandb.finish()

    wandb.agent(sweep_id, function=safe_train)
