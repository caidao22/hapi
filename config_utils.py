import copy
import os

from ruamel.yaml import YAML


def _deep_merge_dicts(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml_config(path):
    yaml = YAML()
    abs_path = os.path.abspath(path)
    with open(abs_path) as stream:
        config = yaml.load(stream)

    base = config.pop("base", None)
    if base:
        base_path = os.path.abspath(os.path.join(os.path.dirname(abs_path), base))
        if base_path == abs_path:
            raise ValueError(f"Config base cannot reference itself: {path}")
        base_config = load_yaml_config(base_path)
        config = _deep_merge_dicts(base_config, config)

    return config


def save_yaml_config(config, path):
    yaml = YAML()
    yaml.default_flow_style = False
    with open(path, "w") as stream:
        yaml.dump(config, stream)


def normalize_variable_config(config):
    outdir = config.get("outdir")
    if outdir and "group" not in config:
        config["group"] = os.path.basename(os.path.normpath(str(outdir)))

    if "variables" not in config:
        return config

    variables = list(config["variables"])
    prognostic = [v for v in variables if v["role"] == "prognostic"]
    forcing = [v for v in variables if v["role"] == "forcing"]
    static = [v for v in variables if v["role"] == "static"]
    ordered = prognostic + forcing + static

    config["variables"] = ordered
    config["in_variables"] = [v["name"] for v in ordered]
    config["num_prognostic"] = len(prognostic)
    config["num_forcing"] = len(forcing)
    config["num_static"] = len(static)
    if any("norm" in v for v in ordered):
        config["custom_norm"] = [v.get("norm", "std") for v in ordered]

    target_prognostic = [v for v in prognostic if v.get("target", True)]
    if "out_variables" not in config:
        config["out_variables"] = [v["name"] for v in target_prognostic]
    if "init_log_vars" not in config and any("init_log_var" in v for v in target_prognostic):
        config["init_log_vars"] = [v.get("init_log_var", 0.0) for v in target_prognostic]
    if "prior_weights" not in config and any("prior_weight" in v for v in target_prognostic):
        config["prior_weights"] = [v.get("prior_weight", 1.0) for v in target_prognostic]
    return config


def validate_variable_config(config):
    if "variables" not in config:
        return config

    variables = list(config["variables"])
    valid_roles = {"prognostic", "forcing", "static"}
    names = []
    seen = set()
    for var in variables:
        name = var["name"]
        role = var["role"]
        if role not in valid_roles:
            raise ValueError(f"Variable {name!r} has unsupported role {role!r}.")
        if name in seen:
            raise ValueError(f"Duplicate variable name {name!r} in variables config.")
        seen.add(name)
        names.append(name)

        has_target = "target" in var
        has_output_metadata = "init_log_var" in var or "prior_weight" in var
        if role != "prognostic":
            if has_target and var.get("target"):
                raise ValueError(f"Only prognostic variables can set target=true; got {name!r}.")
            if has_output_metadata:
                raise ValueError(
                    f"Only prognostic target variables can define init_log_var/prior_weight; got {name!r}."
                )
        elif not var.get("target", True) and has_output_metadata:
            raise ValueError(
                f"Non-target prognostic variable {name!r} cannot define init_log_var/prior_weight."
            )

    prognostic = [v for v in variables if v["role"] == "prognostic"]
    target_prognostic = [v for v in prognostic if v.get("target", True)]
    if not target_prognostic:
        raise ValueError("Config must define at least one prognostic target variable.")

    if "out_variables" in config:
        expected_out_variables = [v["name"] for v in target_prognostic]
        if list(config["out_variables"]) != expected_out_variables:
            raise ValueError(
                "out_variables does not match prognostic target variables in the variables schema."
            )

    if "init_log_vars" in config and len(config["init_log_vars"]) != len(target_prognostic):
        raise ValueError(
            f"init_log_vars length ({len(config['init_log_vars'])}) must match the number of prognostic targets ({len(target_prognostic)})."
        )
    if "prior_weights" in config and len(config["prior_weights"]) != len(target_prognostic):
        raise ValueError(
            f"prior_weights length ({len(config['prior_weights'])}) must match the number of prognostic targets ({len(target_prognostic)})."
        )

    target_with_logvar = {v["name"] for v in target_prognostic if "init_log_var" in v}
    if target_with_logvar and len(target_with_logvar) != len(target_prognostic):
        missing = [v["name"] for v in target_prognostic if "init_log_var" not in v]
        raise ValueError(
            "If any prognostic target defines init_log_var, all prognostic targets must define it. Missing: "
            + ", ".join(missing)
        )

    target_with_prior = {v["name"] for v in target_prognostic if "prior_weight" in v}
    if target_with_prior and len(target_with_prior) != len(target_prognostic):
        missing = [v["name"] for v in target_prognostic if "prior_weight" not in v]
        raise ValueError(
            "If any prognostic target defines prior_weight, all prognostic targets must define it. Missing: "
            + ", ".join(missing)
        )
    return config
