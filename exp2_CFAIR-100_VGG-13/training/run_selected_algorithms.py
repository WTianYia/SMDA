import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_all_algorithms import (
    DEFAULT_CONFIGS,
    RUN_SETTINGS,
    add_common_args,
    parse_overrides,
    run_configs,
)


# =========================
# PyCharm 直接运行时改这里
# =========================
# 只会运行这个字典里保留的配置。
# 想跑单个算法：只保留一个条目。
# 想跑多个算法：保留多个条目。
# 想跑同一算法不同参数：复制一份配置，改名字和参数。
SELECTED_CONFIGS = {
    # "SMDA": {
    #     "class": "SMDA",
    #     "lr": 1.0,
    #     "alpha": 0.2,
    #     "gamma": 0.2,
    #     "beta_scale": 1.0,
    #     "weight_decay": 0.0003,
    #     "milestones": [150, 185],
    # },
    # "AdamW": {
    #     "class": "AdamW",
    #     "lr": 0.001,
    #     "betas": [0.9, 0.999],
    #     "eps": 1e-8,
    #     "weight_decay": 0.01,
    #     "milestones": [150, 185],
    # },
    # "SMDA_alpha0.2_gamma0.1": {
    #     "class": "SMDA",
    #     "lr": 1.0,
    #     "alpha": 0.2,
    #     "gamma": 0.1,
    #     "beta_scale": 1.0,
    #     "weight_decay": 0.0003,
    #     "milestones": [150, 185],
    # },
    "SGDM": {
        "class": "SGDM",
        "lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "milestones": [150, 185],
    },
    # "MADGRAD": {
    #     "class": "MADGRAD",
    #     "lr": 0.00025,
    #     "momentum": 0.9,
    #     "weight_decay": 0.0003,
    #     "eps": 1e-6,
    #     "decouple_decay": False,
    #     "milestones": [150, 185],
    # },
    # "DMAdam": {
    #     "class": "DMAdam",
    #     "lr": 0.001,
    #     "ct": 2.1,
    #     "beta": 0.999,
    #     "eps": 1e-8,
    #     "weight_decay": 0.0005,
    #     "amsgrad": False,
    #     "milestones": [150, 185],
    # },
}


SELECTED_RUN_SETTINGS = {
    **RUN_SETTINGS,
    "epochs": 200,
    "batch_size": 128,
    "num_workers": 4,
    "seeds": [1],
}


def load_config_json(value):
    candidate = Path(value)
    if not candidate.exists() and not candidate.is_absolute():
        candidate = PROJECT_ROOT / value
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def normalize_json_configs(raw):
    configs = {}
    if isinstance(raw, dict):
        iterable = raw.items()
        for name, config in iterable:
            base = DEFAULT_CONFIGS.get(config.get("algorithm", name), {})
            merged = copy.deepcopy(base)
            merged.update({k: v for k, v in config.items() if k not in {"name", "algorithm"}})
            configs[name] = merged
        return configs
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Each JSON config item must be an object.")
            algorithm = item.get("algorithm")
            if algorithm not in DEFAULT_CONFIGS:
                raise ValueError(f"Unknown algorithm in JSON config: {algorithm}")
            name = item.get("name") or algorithm
            merged = copy.deepcopy(DEFAULT_CONFIGS[algorithm])
            merged.update({k: v for k, v in item.items() if k not in {"name", "algorithm"}})
            configs[name] = merged
        return configs
    raise ValueError("JSON config must be a list or object.")


def apply_selected_run_settings(args):
    args.epochs = SELECTED_RUN_SETTINGS["epochs"]
    args.batch_size = SELECTED_RUN_SETTINGS["batch_size"]
    args.num_workers = SELECTED_RUN_SETTINGS["num_workers"]
    args.seeds = SELECTED_RUN_SETTINGS["seeds"]
    args.data_dir = SELECTED_RUN_SETTINGS["data_dir"]
    args.results_dir = SELECTED_RUN_SETTINGS["results_dir"]
    args.no_cuda = SELECTED_RUN_SETTINGS["no_cuda"]
    args.download = SELECTED_RUN_SETTINGS["download"]
    args.no_save_model = SELECTED_RUN_SETTINGS["no_save_model"]
    args.log_interval = SELECTED_RUN_SETTINGS["log_interval"]
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run selected VGG-13/CIFAR-100 optimizer experiments.")
    add_common_args(parser)
    parser.add_argument("--algorithms", nargs="+", default=None, help="Selected algorithms, e.g. SMDA AdamW.")
    parser.add_argument("--set", nargs="*", default=[], help="Apply key=value override to selected configs.")
    parser.add_argument(
        "--config-json",
        default=None,
        help="JSON string or JSON file for parameter variants. Supports list items with name and algorithm.",
    )
    args = parser.parse_args(argv)

    click_run_without_args = argv is None and len(sys.argv) == 1
    if click_run_without_args:
        args = apply_selected_run_settings(args)
        configs = copy.deepcopy(SELECTED_CONFIGS)
    elif args.config_json:
        configs = normalize_json_configs(load_config_json(args.config_json))
    else:
        selected = args.algorithms or ["SMDA"]
        unknown = [name for name in selected if name not in DEFAULT_CONFIGS]
        if unknown:
            raise ValueError(f"Unknown algorithms: {unknown}. Available: {list(DEFAULT_CONFIGS)}")
        configs = {name: copy.deepcopy(DEFAULT_CONFIGS[name]) for name in selected}

    overrides = parse_overrides(args.set)
    for config in configs.values():
        config.update(overrides)

    run_configs(configs, args)


if __name__ == "__main__":
    main()
