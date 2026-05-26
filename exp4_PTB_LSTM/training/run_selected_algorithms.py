"""
只跑选定的算法/参数组合 (PTB + LSTM)。

复用 run_all_algorithms.py 的训练逻辑。
默认: 5 算法 × seed=[1], LSTM-2 (DMAdam paper 主表配置)。
要换层数: 改 SELECTED_RUN_SETTINGS["num_layers"] 为 1 / 2 / 3。
"""

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from run_all_algorithms import (
    DMADAM_CT_BY_LAYERS,
    RUN_SETTINGS,
    _default_configs,
    add_common_args,
    parse_overrides,
    run_configs,
)


# =========================
# PyCharm 直接运行时改这里
# =========================
NUM_LAYERS = 3   # 1 / 2 / 3 (切换 LSTM 层数, DMAdam ct 会自动跟随下面这一行)
_DMADAM_CT = DMADAM_CT_BY_LAYERS[NUM_LAYERS]   # LSTM-1: 0.8 / LSTM-2: 1.9 / LSTM-3: 2.5


# 想跑单个算法: 注释掉其他条目。想改参数: 直接改下面字典里的值。
SELECTED_CONFIGS = {
    "AdamW": {
        "class": "AdamW",
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 1.2e-6,
        "milestones": [20, 30],
    },
    "SGDM": {
        "class": "SGDM",
        "lr": 1.0,
        "momentum": 0.9,
        "weight_decay": 1.2e-6,
        "milestones": [20, 30],
    },
    "MADGRAD": {
        "class": "MADGRAD",
        "lr": 0.001,
        "momentum": 0.9,
        "weight_decay": 1.2e-6,
        "eps": 1e-6,
        "decouple_decay": False,
        "milestones": [20, 30],
    },
    "DMAdam": {
        "class": "DMAdam",
        "lr": 0.1,
        "ct": _DMADAM_CT,           # 跟随 NUM_LAYERS 自动设置 (DMAdam 原文 Table 5)
        "beta": 0.999,
        "eps": 1e-8,
        "weight_decay": 1.2e-6,
        "amsgrad": False,
        "milestones": [20, 30],
    },
    "SMDA": {
        "class": "SMDA",
        "lr": 30,
        "alpha": 0.2,
        "gamma": 0.2,
        "beta_scale": 1.0,
        "weight_decay": 1.2e-6,
        "milestones": [20, 30],
    },
}


SELECTED_RUN_SETTINGS = {
    **RUN_SETTINGS,
    "epochs": 40,
    "batch_size": 20,
    "bptt": 35,
    "clip": 0.25,
    "seeds": [1],
    "num_layers": NUM_LAYERS,
}


def load_config_json(value):
    candidate = Path(value)
    if not candidate.exists() and not candidate.is_absolute():
        candidate = PROJECT_ROOT / value
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(value)


def normalize_json_configs(raw, defaults):
    configs = {}
    if isinstance(raw, dict):
        for name, config in raw.items():
            base = defaults.get(config.get("algorithm", name), {})
            merged = copy.deepcopy(base)
            merged.update({k: v for k, v in config.items() if k not in {"name", "algorithm"}})
            configs[name] = merged
        return configs
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Each JSON config item must be an object.")
            algorithm = item.get("algorithm")
            if algorithm not in defaults:
                raise ValueError(f"Unknown algorithm in JSON config: {algorithm}")
            name = item.get("name") or algorithm
            merged = copy.deepcopy(defaults[algorithm])
            merged.update({k: v for k, v in item.items() if k not in {"name", "algorithm"}})
            configs[name] = merged
        return configs
    raise ValueError("JSON config must be a list or object.")


def apply_selected_run_settings(args):
    for key, value in SELECTED_RUN_SETTINGS.items():
        setattr(args, key, value)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run selected optimizer experiments on PTB + LSTM.")
    add_common_args(parser)
    parser.add_argument("--algorithms", nargs="+", default=None, help="Selected algorithms, e.g. SMDA AdamW.")
    parser.add_argument("--set", nargs="*", default=[], help="Apply key=value override to selected configs.")
    parser.add_argument(
        "--config-json",
        default=None,
        help="JSON string or JSON file for parameter variants.",
    )
    args = parser.parse_args(argv)

    click_run_without_args = argv is None and len(sys.argv) == 1
    if click_run_without_args:
        args = apply_selected_run_settings(args)
        configs = copy.deepcopy(SELECTED_CONFIGS)
    elif args.config_json:
        defaults = _default_configs(args.num_layers)
        configs = normalize_json_configs(load_config_json(args.config_json), defaults)
    else:
        defaults = _default_configs(args.num_layers)
        selected = args.algorithms or list(defaults.keys())
        unknown = [name for name in selected if name not in defaults]
        if unknown:
            raise ValueError(f"Unknown algorithms: {unknown}. Available: {list(defaults)}")
        configs = {name: copy.deepcopy(defaults[name]) for name in selected}

    overrides = parse_overrides(args.set)
    for config in configs.values():
        config.update(overrides)

    print(f"NUM_LAYERS = {args.num_layers}  (DMAdam ct = {DMADAM_CT_BY_LAYERS.get(args.num_layers, 1.9)})")
    run_configs(configs, args)


if __name__ == "__main__":
    main()
