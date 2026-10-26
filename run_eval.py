"""Evaluate a trained Hapi checkpoint on its config's test_range.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 run_eval.py [config.yaml]

Defaults to the multistep-finetune config. Loads model_best.pth.tar from the
config's outdir and writes evaluation_metrics.csv + daily_prognostics.nc there.

Persistence forcing (holding a forcing variable at its last-observed value
through the rollout, e.g. for the discharge-only ablation) is declared in the
config via `forcing_mode: persistence` on the variable; nothing extra is needed
here — both training and evaluation honor it.
"""
import sys

from config_utils import (
    load_yaml_config,
    normalize_variable_config,
    validate_variable_config,
)
from inference import inference

yaml_path = sys.argv[1] if len(sys.argv) > 1 else (
    "config/conus_5km_24hr_12var_small_multistepfinetune.yaml"
)

cfg = validate_variable_config(normalize_variable_config(load_yaml_config(yaml_path)))
print("config  :", yaml_path)
print("outdir  :", cfg["outdir"])
print("inputdir:", cfg["inputdir"])
print("steps   :", cfg["steps"], " test:", cfg["splits"]["test_range"])
if cfg.get("persist_forcing_variables"):
    print("persist :", cfg["persist_forcing_variables"])

infer = inference(cfg, None)
infer.evaluate(
    output_path=cfg["outdir"] + "/evaluation_metrics.csv",
    daily_output_path=cfg["outdir"] + "/daily_prognostics.nc",
)
