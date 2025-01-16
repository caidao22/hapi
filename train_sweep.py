import argparse
from ruamel.yaml import YAML
import os
import wandb
from train import trainer

parser = argparse.ArgumentParser()
parser.add_argument(
    "--yaml_config", default="./config/singlestep_univariate.yaml", type=str
)
args = parser.parse_args()

with open(os.path.abspath(args.yaml_config)) as stream:
    yaml = YAML()
    config = yaml.load(stream)
tr = trainer(config, args)

sweep_configuration = {
    "method": "grid",  # random, grid or bayes
    "name": "sweep-grid",
    "metric": {
        "goal": "minimize",
        "name": "train_loss", # train_loss or val_loss
    },
    "parameters": {
        "epochs": {"value": 2},
        "patch_size": {"values": [1, 2, 4, 8]},
        "window_size": {"values": [8, 4, 2]},
        "depths": {
            "values": ["4", "8", "12", "2 4", "2 8", "2 12", "2 2 4", "2 2 8", "2 2 12", "2 2 4 2", "2 2 8 2", "2 2 12 2"]
        },
    },
}

# Initialize sweep by passing in config.
sweep_id = wandb.sweep(sweep=sweep_configuration, project="swin-flood-sweep")

# Start sweep job.
wandb.agent(sweep_id, function=tr.train)
