import copy
import os

import numpy as np
from ruamel.yaml import YAML


def _parse_iso_date(s, field_name):
    if isinstance(s, np.datetime64):
        return s
    try:
        return np.datetime64(str(s))
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{field_name} must be an ISO date string (e.g. '2005-01-01'); got {s!r}"
        ) from exc


def parse_test_range(config):
    """Return ``test_range`` as a ``(np.datetime64, np.datetime64)`` tuple.

    Inference only needs the test window — not train/val. This skips the
    train < val < test ordering check that ``parse_splits`` enforces, so an
    inference-only config can omit ``train_range`` and ``val_range`` and
    callers can evaluate on any date window without fabricating dummy splits.
    """
    splits = config.get("splits")
    if splits is None or "test_range" not in splits:
        raise ValueError(
            "config['splits']['test_range'] is required for inference."
        )
    rng = splits["test_range"]
    if not (hasattr(rng, "__len__") and len(rng) == 2):
        raise ValueError(
            f"splits.test_range must be a 2-element [start, end] list; got {rng!r}"
        )
    start = _parse_iso_date(rng[0], "splits.test_range[0]")
    end = _parse_iso_date(rng[1], "splits.test_range[1]")
    if end < start:
        raise ValueError(
            f"splits.test_range: end ({end}) is before start ({start})."
        )
    return (start, end)


def parse_splits(config):
    """Return ``{train_range, val_range, test_range}`` as ``(np.datetime64, np.datetime64)`` tuples.

    Both endpoints are inclusive (matches WeatherBench convention). Raises
    ``ValueError`` if any range is missing, malformed, or if train/val/test
    overlap on the calendar.
    """
    splits = config.get("splits")
    if splits is None:
        raise ValueError(
            "config['splits'] is required. Add a splits block with "
            "train_range, val_range, test_range as ['YYYY-MM-DD', 'YYYY-MM-DD']."
        )
    parsed = {}
    for field in ("train_range", "val_range", "test_range"):
        if field not in splits:
            raise ValueError(f"splits.{field} is required.")
        rng = splits[field]
        if not (hasattr(rng, "__len__") and len(rng) == 2):
            raise ValueError(
                f"splits.{field} must be a 2-element [start, end] list; got {rng!r}"
            )
        start = _parse_iso_date(rng[0], f"splits.{field}[0]")
        end = _parse_iso_date(rng[1], f"splits.{field}[1]")
        if end < start:
            raise ValueError(
                f"splits.{field}: end ({end}) is before start ({start})."
            )
        parsed[field] = (start, end)

    # Disjointness: train < val < test on calendar.
    tr, vl, te = parsed["train_range"], parsed["val_range"], parsed["test_range"]
    if vl[0] <= tr[1]:
        raise ValueError(
            f"splits.val_range start ({vl[0]}) must be after train_range end ({tr[1]})."
        )
    if te[0] <= vl[1]:
        raise ValueError(
            f"splits.test_range start ({te[0]}) must be after val_range end ({vl[1]})."
        )
    return parsed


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

    # Forcing variables default to ground-truth injection during rollout.
    # `forcing_mode: persistence` holds a variable at its last-observed value
    # instead — used for the discharge-only ablation, where the demoted
    # land-surface variables have no operational future source. Derived into a
    # single list that both train.py and inference.py honor.
    persist = [v["name"] for v in forcing if v.get("forcing_mode") == "persistence"]
    if persist:
        config["persist_forcing_variables"] = persist

    # No derivation for physical_min / physical_max: consumers read them off
    # config["variables"], already in canonical order. Keeping the bound on the
    # variable dict rather than a positional list is what makes it survive
    # reordering and role changes -- SWI is prognostic in the v2 lineage and
    # forcing in the discharge-only ablation. Validated below.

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

        forcing_mode = var.get("forcing_mode")
        if forcing_mode is not None:
            if forcing_mode not in {"ground_truth", "persistence"}:
                raise ValueError(
                    f"Variable {name!r} has unsupported forcing_mode {forcing_mode!r}; "
                    "expected 'ground_truth' or 'persistence'."
                )
            if role != "forcing":
                raise ValueError(
                    f"Only forcing variables can set forcing_mode; got role {role!r} for {name!r}."
                )

        for key in ("physical_min", "physical_max"):
            if key in var and var[key] is not None:
                if isinstance(var[key], bool) or not isinstance(var[key], (int, float)):
                    raise ValueError(
                        f"Variable {name!r} has non-numeric {key}={var[key]!r}; "
                        "expected a number, or null for unbounded."
                    )
        lo, hi = var.get("physical_min"), var.get("physical_max")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(
                f"Variable {name!r} has physical_min ({lo}) > physical_max ({hi})."
            )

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
