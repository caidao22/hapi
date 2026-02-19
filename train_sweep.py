import argparse
from ruamel.yaml import YAML
import os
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
        "name": "train_loss",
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
    config["hot_start"] = False
    config["wandblogger"] = True
    tr = trainer(config, args, defaultgpu=args.gpu)

    wandb.agent(sweep_id, function=tr.train)
