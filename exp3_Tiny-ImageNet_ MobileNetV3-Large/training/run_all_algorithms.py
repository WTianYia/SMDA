"""
实验 3: Tiny-ImageNet + MobileNetV3-Large 优化器对比。

5 个算法: AdamW, SGDM, MADGRAD, DMAdam, SMDA (5 个 = 与 exp1/exp2 对齐)。

参数主要参考 DMAdam 原文 Table 2:
    DMAdam: ct=1.5, lr=0.005, beta=0.999, eps=1e-8, weight_decay=1e-4
    所有算法: weight_decay=1e-4 (Tiny-ImageNet 推荐)
"""

import argparse
import copy
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from optimizers.AdamW_optimizer import create_adamw
from optimizers.DMAdam_optimizer import DMAdam
from optimizers.MADGRAD_optimizer import MADGRAD
from optimizers.SGDM_optimizer import create_sgdm
from optimizers.SMDA_optimizer import SMDA


# ========================
# PyCharm 直接运行时改这里
# ========================
RUN_SETTINGS = {
    "epochs": 100,
    "batch_size": 128,
    "num_workers": 4,
    "seeds": [1, 42, 152],
    "data_dir": str(PROJECT_ROOT / "data"),
    "results_dir": str(PROJECT_ROOT / "results"),
    "no_cuda": False,
    "download": False,                # Tiny-ImageNet 不在 torchvision 自动下载里, 需要手动下载
    "no_save_model": False,
    "log_interval": 10,
    "image_size": 64,                 # Tiny-ImageNet 原生分辨率
    "num_classes": 200,
}


DEFAULT_CONFIGS = {
    "AdamW": {
        "class": "AdamW",
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.0001,
        "milestones": [75],
    },
    "SGDM": {
        "class": "SGDM",
        "lr": 0.1,                      # ★ 0.1 (lr=1.0 在 MobileNetV3-Large 上立刻发散)
        "momentum": 0.9,
        "weight_decay": 0.0001,
        "milestones": [75],
    },
    "MADGRAD": {
        "class": "MADGRAD",
        "lr": 0.00025,
        "momentum": 0.9,
        "weight_decay": 0.0001,
        "eps": 1e-6,
        "decouple_decay": False,
        "milestones": [75],
    },
    "DMAdam": {
        "class": "DMAdam",
        "lr": 0.005,
        "ct": 1.5,
        "beta": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.0001,
        "amsgrad": False,
        "milestones": [75],
    },
    "SMDA": {
        "class": "SMDA",
        "lr": 1.0,
        "alpha": 0.2,
        "gamma": 0.1,                  # 与 exp2 SMDA 74.42% 配置对齐
        "beta_scale": 1.0,
        "weight_decay": 0.0001,
        "milestones": [75],
    },
}


# =========================================================================
# MobileNetV3-Large (torchvision)
# =========================================================================
def build_model(num_classes=200):
    """
    使用 torchvision 自带的 mobilenet_v3_large, 无预训练权重 (from scratch).

    输入 64x64 (Tiny-ImageNet 原生分辨率)。

    ★ 关键 Tiny-ImageNet 适配:
        torchvision 的 mobilenet_v3_large 默认 stem stride=2 (为 ImageNet 224x224
        设计)。在 64x64 输入上, 5 次 stride=2 下采样后特征图只剩 2x2, 严重欠拟合。

        把 stem stride 改为 1, 总下采样从 32x → 16x,
        特征图路径 64 → 64 → 32 → 16 → 8 → 4, AvgPool 4x4 → 1x1。
    """
    from torchvision.models import mobilenet_v3_large

    model = mobilenet_v3_large(weights=None, num_classes=num_classes)
    # ★ stem stride 2 → 1, 保留特征图分辨率
    model.features[0][0].stride = (1, 1)
    return model


# =========================================================================
# Tiny-ImageNet 数据处理
# =========================================================================
def prepare_tiny_imagenet(data_root):
    """
    把原始 Tiny-ImageNet 整理成 ImageFolder 兼容格式 (幂等, 重跑不报错):

        train/<wnid>/*.JPEG       (从 train/<wnid>/images/ 移出)
        val/<wnid>/*.JPEG         (按 val_annotations.txt 重新分类)

    用户需要先手动下载 tiny-imagenet-200.zip 并解压, 让 `data_root` 指向
    解压后的 `tiny-imagenet-200/` 目录。
    """
    data_root = Path(data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "val"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Tiny-ImageNet 训练目录不存在: {train_dir}\n"
            f"请先下载: http://cs231n.stanford.edu/tiny-imagenet-200.zip\n"
            f"解压后让 --data-dir 指向 tiny-imagenet-200/"
        )

    # 1. train: 把 train/<wnid>/images/*.JPEG 移到 train/<wnid>/
    for wnid_dir in sorted(train_dir.iterdir()):
        if not wnid_dir.is_dir():
            continue
        images_subdir = wnid_dir / "images"
        if images_subdir.exists() and images_subdir.is_dir():
            for img in list(images_subdir.iterdir()):
                target = wnid_dir / img.name
                if not target.exists():
                    img.rename(target)
            try:
                images_subdir.rmdir()
            except OSError:
                pass

    # 2. val: 按 val_annotations.txt 把 val/images/*.JPEG 移到 val/<wnid>/
    val_anno = val_dir / "val_annotations.txt"
    val_images = val_dir / "images"
    if val_anno.exists() and val_images.exists():
        with val_anno.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                img_name, wnid = parts[0], parts[1]
                target_dir = val_dir / wnid
                target_dir.mkdir(parents=True, exist_ok=True)
                src = val_images / img_name
                target = target_dir / img_name
                if src.exists() and not target.exists():
                    src.rename(target)
        try:
            for leftover in list(val_images.iterdir()):
                leftover.unlink()
            val_images.rmdir()
        except OSError:
            pass


def build_loaders(args):
    import torchvision
    import torchvision.transforms as transforms

    # 数据目录优先级:
    #  - args.data_dir/tiny-imagenet-200/   (zip 解压默认目录)
    #  - args.data_dir/                     (直接是 tiny-imagenet-200 内容)
    data_root = Path(args.data_dir)
    candidate = data_root / "tiny-imagenet-200"
    if candidate.exists() and candidate.is_dir():
        data_root = candidate

    prepare_tiny_imagenet(data_root)

    # Tiny-ImageNet 统计量
    mean = (0.4802, 0.4481, 0.3975)
    std = (0.2770, 0.2691, 0.2821)
    image_size = getattr(args, "image_size", 64)

    transform_train = transforms.Compose([
        transforms.RandomCrop(image_size, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    trainset = torchvision.datasets.ImageFolder(
        root=str(data_root / "train"), transform=transform_train
    )
    valset = torchvision.datasets.ImageFolder(
        root=str(data_root / "val"), transform=transform_val
    )
    train_loader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        valset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


# =========================================================================
# 共用训练辅助
# =========================================================================
def add_common_args(parser):
    parser.add_argument("--epochs", type=int, default=RUN_SETTINGS["epochs"])
    parser.add_argument("--batch-size", type=int, default=RUN_SETTINGS["batch_size"])
    parser.add_argument("--num-workers", type=int, default=RUN_SETTINGS["num_workers"])
    parser.add_argument("--seeds", type=int, nargs="+", default=RUN_SETTINGS["seeds"])
    parser.add_argument("--data-dir", type=str, default=RUN_SETTINGS["data_dir"])
    parser.add_argument("--results-dir", type=str, default=RUN_SETTINGS["results_dir"])
    parser.add_argument("--no-cuda", action="store_true", default=RUN_SETTINGS["no_cuda"])
    parser.add_argument("--download", dest="download", action="store_true", default=RUN_SETTINGS["download"])
    parser.add_argument("--no-download", dest="download", action="store_false")
    parser.add_argument("--no-save-model", action="store_true", default=RUN_SETTINGS["no_save_model"])
    parser.add_argument("--log-interval", type=int, default=RUN_SETTINGS["log_interval"])
    parser.add_argument("--image-size", type=int, default=RUN_SETTINGS["image_size"])
    parser.add_argument("--num-classes", type=int, default=RUN_SETTINGS["num_classes"])
    return parser


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_scalar(value):
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if "," in value:
        return [parse_scalar(part.strip()) for part in value.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_overrides(items):
    overrides = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override must use key=value format: {item}")
        key, value = item.split("=", 1)
        overrides[key.strip()] = parse_scalar(value.strip())
    return overrides


def slugify(value):
    value = str(value)
    value = re.sub(r"[^0-9A-Za-z._-]+", "-", value)
    value = value.strip("-")
    return value or "run"


def config_signature(config):
    keys = [key for key in sorted(config) if key not in {"class", "milestones"}]
    parts = []
    for key in keys:
        value = config[key]
        if isinstance(value, float):
            rendered = f"{value:g}"
        elif isinstance(value, (list, tuple)):
            rendered = "-".join(f"{item:g}" if isinstance(item, float) else str(item) for item in value)
        else:
            rendered = str(value)
        parts.append(f"{key}-{rendered}")
    return slugify("__".join(parts))


def output_stem(exp_name, config, seed, timestamp):
    return f"{slugify(exp_name)}__{config_signature(config)}__seed-{seed}__{timestamp}"


def create_optimizer(model, config):
    opt_class = config["class"]
    params = model.parameters()
    if opt_class == "AdamW":
        return create_adamw(params, **config)
    if opt_class == "SGDM":
        return create_sgdm(params, **config)
    if opt_class == "MADGRAD":
        return MADGRAD(
            params,
            lr=config["lr"],
            momentum=config.get("momentum", 0.9),
            weight_decay=config.get("weight_decay", 0.0),
            eps=config.get("eps", 1e-6),
            decouple_decay=config.get("decouple_decay", False),
        )
    if opt_class == "DMAdam":
        return DMAdam(
            params,
            lr=config["lr"],
            ct=config.get("ct", 0.9),
            beta=config.get("beta", 0.999),
            eps=config.get("eps", 1e-8),
            weight_decay=config.get("weight_decay", 0.0),
            amsgrad=config.get("amsgrad", False),
        )
    if opt_class == "SMDA":
        return SMDA(
            params,
            lr=config.get("lr", 1.0),
            alpha=config.get("alpha", 0.2),
            gamma=config.get("gamma", 0.2),
            beta_scale=config.get("beta_scale", 1.0),
            weight_decay=config.get("weight_decay", 0.0),
        )
    raise ValueError(f"Unknown optimizer class: {opt_class}")


def adjust_learning_rate(optimizer, epoch, config):
    base_lr = config.get("lr", 1.0)
    decay_factor = 1.0
    for milestone in sorted(config.get("milestones", [])):
        if epoch >= milestone:
            decay_factor *= 0.1
    lr = base_lr * decay_factor
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def train_one_epoch(model, device, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
    return total_loss / len(loader), 100.0 * correct / total


def evaluate(model, device, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return total_loss / len(loader), 100.0 * correct / total


def plot_run(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skip figure because matplotlib is unavailable: {exc}")
        return

    epochs = range(1, len(results["test_acc"]) + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, results["train_loss"], label="train")
    plt.plot(epochs, results["test_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, results["train_acc"], label="train")
    plt.plot(epochs, results["test_acc"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_single_config(exp_name, config, seed, args, device, train_loader, test_loader, timestamp):
    print(f"\n{'=' * 80}")
    print(f"Experiment: {exp_name} | Seed: {seed}")
    print(f"Config: {config}")
    print(f"{'=' * 80}")
    set_seed(seed)
    model = build_model(num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, config)
    stem = output_stem(exp_name, config, seed, timestamp)
    algorithm_dir = Path(args.results_dir) / exp_name
    algorithm_dir.mkdir(parents=True, exist_ok=True)
    result_path = algorithm_dir / f"{stem}.json"
    figure_path = algorithm_dir / f"{stem}.png"
    checkpoint_path = algorithm_dir / f"{stem}.pth"
    results = {
        "experiment": exp_name,
        "model": "MobileNetV3-Large",
        "dataset": "Tiny-ImageNet",
        "seed": seed,
        "config": config,
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "best_acc": 0.0,
        "best_epoch": 0,
        "final_acc": 0.0,
        "training_time": 0.0,
        "files": {
            "json": result_path.name,
            "figure": figure_path.name,
            "checkpoint": checkpoint_path.name if not args.no_save_model else "",
        },
    }
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        lr = adjust_learning_rate(optimizer, epoch, config)
        train_loss, train_acc = train_one_epoch(model, device, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, device, test_loader, criterion)
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
        if test_acc > results["best_acc"]:
            results["best_acc"] = test_acc
            results["best_epoch"] = epoch
            if not args.no_save_model:
                torch.save(model.state_dict(), checkpoint_path)
        if epoch == 1 or epoch == args.epochs or epoch % args.log_interval == 0:
            print(
                f"[{exp_name} seed={seed}] epoch {epoch:3d}/{args.epochs} "
                f"lr={lr:.6g} train={train_acc:.2f}% val={test_acc:.2f}% "
                f"best={results['best_acc']:.2f}%"
            )
    results["training_time"] = time.time() - start
    results["final_acc"] = results["test_acc"][-1]
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    plot_run(results, figure_path)
    return results


def aggregate_results(run_results):
    grouped = {}
    for item in run_results:
        grouped.setdefault(item["experiment"], []).append(item)
    summary = {}
    for exp_name, rows in grouped.items():
        best = [row["best_acc"] for row in rows]
        final = [row["final_acc"] for row in rows]
        summary[exp_name] = {
            "seeds": [row["seed"] for row in rows],
            "best_acc_mean": float(np.mean(best)),
            "best_acc_std": float(np.std(best)),
            "final_acc_mean": float(np.mean(final)),
            "final_acc_std": float(np.std(final)),
            "runs": [row["files"]["json"] for row in rows],
        }
    return summary


def run_configs(configs, args):
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Device: {device}")
    print(f"Results: {results_dir}")
    print(f"Seeds: {args.seeds}")
    print(f"Algorithms: {list(configs)}")
    train_loader, test_loader = build_loaders(args)
    all_runs = []
    for exp_name, config in configs.items():
        for seed in args.seeds:
            run_result = run_single_config(
                exp_name,
                copy.deepcopy(config),
                seed,
                args,
                device,
                train_loader,
                test_loader,
                timestamp,
            )
            all_runs.append(run_result)
    grouped_summary = aggregate_results(all_runs)
    for exp_name, exp_summary in grouped_summary.items():
        summary = {
            "timestamp": timestamp,
            "task": "MobileNetV3-Large on Tiny-ImageNet",
            "algorithm": exp_name,
            "seeds": exp_summary["seeds"],
            "config": configs[exp_name],
            "summary": exp_summary,
        }
        summary_path = results_dir / exp_name / f"{exp_name}__summary__{timestamp}.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Summary saved: {summary_path}")
    return all_runs


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run all optimizer experiments on Tiny-ImageNet + MobileNetV3-Large."
    )
    add_common_args(parser)
    parser.add_argument("--set", nargs="*", default=[], help="key=value override applied to every config.")
    args = parser.parse_args(argv)
    overrides = parse_overrides(args.set)
    configs = copy.deepcopy(DEFAULT_CONFIGS)
    for config in configs.values():
        config.update(overrides)
    run_configs(configs, args)


if __name__ == "__main__":
    main()
