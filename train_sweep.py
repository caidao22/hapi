import argparse
import os
import wandb

# Supports running multiple wandb agents in parallel on a multi-GPU node.
# Usage:
#   Create sweep:  python train_sweep.py --create_sweep
#   Run agent:     python train_sweep.py --sweep_id <ID> --gpu 0
#   Run 8 agents:  see scripts/run_lcrc_sweep.sh

parser = argparse.ArgumentParser()
parser.add_argument(
    "--yaml_config", default="./config/singlestep_5km_24hr_12var_sweep.yaml", type=str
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
    "run_cap": 224,
    "early_terminate": {"type": "hyperband", "min_iter": 5, "eta": 3},
    "parameters": {
        "epochs": {"value": 20},
        "patch_size": {"values": [2, 4]},
        "window_size": {"values": [4, 8]},
        "depths": {
            "values": ["1 1 4", "1 2 4", "1 2 8", "2 2 4", "2 2 8", "2 3 8", "3 3 8"]
        },
        "embed_dim": {"values": [48, 96, 192, 240]},
        # "model": {"values": ["swinv2", "swinrope"]},
    },
}

if args.create_sweep:
    sweep_id = wandb.sweep(sweep=sweep_configuration, project="hapi-arch-sweep")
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
        # Create a new sweep and immediately run an agent
        sweep_id = wandb.sweep(sweep=sweep_configuration, project="hapi-arch-sweep")
    else:
        sweep_id = args.sweep_id
        # If sweep_id doesn't contain '/', add entity/project prefix
        if '/' not in sweep_id:
            api = wandb.Api()
            entity = api.default_entity
            sweep_id = f"{entity}/hapi-arch-sweep/{sweep_id}"

    config = load_yaml_config(args.yaml_config)
    config = normalize_variable_config(config)
    config = validate_variable_config(config)
    config["inputdir"] = "/lcrc/project/generative_hydrology/hongzh/5km_small"
    config["outdir"] = "./sweep_workspace"
    config["file_label"] = "202302-202304"
    # Use batch_size from config (default 8); 12 causes OOM for patch_size=2
    config["hot_start"] = False
    config["save_checkpoint"] = False
    config["wandblogger"] = True
    config["wandb_project"] = "hapi-arch-sweep"
    os.makedirs(config["outdir"], exist_ok=True)
    save_yaml_config(config, os.path.join(config["outdir"], "config.resolved.yaml"))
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
    # Configs that will OOM on a 40GB GPU based on prior sweep data.
    # Skip them immediately to avoid wasting time.
    _OOM_CONSTRAINTS = [
        lambda c: c["patch_size"] == 2 and c["embed_dim"] >= 256,
    ]

    def safe_train():
        try:
            # Init wandb run so sweep config is available for constraint check.
            # tr.train() will skip its own init when it sees wandb.run is set.
            run = wandb.init(
                dir=config["outdir"],
                project=config.get("wandb_project", "hapi"),
            )
            config["parameters"].update(run.config)

            # Check for known-OOM configs before training
            params = config["parameters"]
            for constraint in _OOM_CONSTRAINTS:
                if constraint(params):
                    print(f"Skipping known-OOM config: patch={params['patch_size']} embed={params['embed_dim']}")
                    wandb.log({"oom": True, "train_loss": float("inf"), "val_discharge_rmse": float("inf")})
                    return
            tr.train()
        except KeyboardInterrupt:
            # wandb hyperband early termination sends SIGINT to stop the run.
            # Treat this as a normal completion — metrics already logged.
            print("Run stopped by wandb early termination (KeyboardInterrupt).")
        except Exception as e:
            # wandb hyperband sends SIGINT which, when it arrives inside
            # PyTorch C++ code (e.g. torch.log1p), gets converted to a bare
            # Exception with no message instead of KeyboardInterrupt.
            # Detect this and treat it as early termination, not an error.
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
                # Tag the failure mode accurately. `oom` was previously used for
                # every non-KB-interrupt failure, which polluted past sweep data.
                if is_oom:
                    wandb.log({"oom": True})
                else:
                    wandb.log({"failed": True, "error_type": err_name, "error": str(e)[:500]})
                wandb.finish()
                # OOM corrupts the CUDA context — must kill the process so the
                # wrapper script can restart with a fresh CUDA context. Must use
                # os._exit() because wandb.agent() runs safe_train in a
                # multiprocessing.Process; sys.exit() may not suffice.
                os._exit(1)
        finally:
            # Cleanup for non-OOM cases (OOM exits above).
            tr.model = None
            tr.optimizer = None
            tr.lr_scheduler = None
            torch.cuda.empty_cache()
            import gc; gc.collect()
            wandb.finish()

    wandb.agent(sweep_id, function=safe_train)
