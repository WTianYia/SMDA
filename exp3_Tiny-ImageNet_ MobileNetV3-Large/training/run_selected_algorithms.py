"""
只跑选定的算法/参数组合 (Tiny-ImageNet + MobileNetV3-Large)。

复用 run_all_algorithms.py 的训练逻辑。改 SELECTED_CONFIGS / SELECTED_RUN_SETTINGS
即可。直接点 Run 默认跑 5 个算法 + seed [1] (单 seed 验证用)。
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
    DEFAULT_CONFIGS,
    RUN_SETTINGS,
    add_common_args,
    parse_overrides,
    run_configs,
)


# =========================
# PyCharm 直接运行时改这里
# =========================
SELECTED_CONFIGS = {
    # AdamW 已跑完 (val_acc=50.34%, results/AdamW/ 下已有 json/png/pth), 注释掉避免重复
    # "AdamW": {
    #     "class": "AdamW",
    #     "lr": 0.001,
    #     "betas": [0.9, 0.999],
    #     "eps": 1e-8,
    #     "weight_decay": 0.0001,
    #     "milestones": [75],
    # },
    # "SGDM": {
    #     "class": "SGDM",
    #     "lr": 0.1,                      # ★ 改回 0.1 (lr=1.0 在 MobileNetV3 上立刻发散)
    #     "momentum": 0.9,
    #     "weight_decay": 0.0001,
    #     "milestones": [75],
    # },
    # "MADGRAD": {
    #     "class": "MADGRAD",
    #     "lr": 0.00025,
    #     "momentum": 0.9,
    #     "weight_decay": 0.0001,
    #     "eps": 1e-6,
    #     "decouple_decay": False,
    #     "milestones": [75],
    # },
    # "DMAdam": {
    #     "class": "DMAdam",
    #     "lr": 0.005,
    #     "ct": 1.5,
    #     "beta": 0.999,
    #     "eps": 1e-8,
    #     "weight_decay": 0.0001,
    #     "amsgrad": False,
    #     "milestones": [75],
    # },
    # 与 exp2 跑出 74.42% 的 SMDA 参数对齐 (gamma=0.1)
    "SMDA": {
        "class": "SMDA",
        "lr": 1.0,
        "alpha": 0.2,
        "gamma": 0.2,
        "beta_scale": 1.0,
        "weight_decay": 0.0001,
        "milestones": [75],
    },
}


SELECTED_RUN_SETTINGS = {
    **RUN_SETTINGS,
    "epochs": 100,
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
        for name, config in raw.items():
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
    for key, value in SELECTED_RUN_SETTINGS.items():
        setattr(args, key, value)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run selected optimizer experiments on Tiny-ImageNet + MobileNetV3-Large.")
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
