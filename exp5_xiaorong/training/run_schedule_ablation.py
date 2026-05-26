"""
Memory Schedule Ablation: 5 个变体同跑, CIFAR-10 + ResNet-18 + 50 epoch。

5 个变体在同一脚本一次跑完:

    变体               grad   α     α_schedule       lr_schedule    备注
    Original_DA        unit   0     (irrelevant)     constant       Nesterov 2009 原始 DA
    SMDA_decay         sqrt   0.2   α₀/(k+1)         cosine         ★ proposed (论文版)
    SMDA_const         sqrt   0.2   α₀               cosine         不衰减
    SMDA_sqrt_decay    sqrt   0.2   α₀/√(k+1)        cosine         慢衰减
    SMDA_exp_decay     sqrt   0.2   α₀·exp(-k/τ)     cosine         指数衰减, τ = T/2

共同条件:
    lr=1.0, gamma=0.2, beta_scale=1.0, prox_center="x0",
    weight_decay=3e-4 (全员加),
    batch=128, epoch=50, seed=42

差异 (Original_DA vs SMDA 系列):
    1. unit grad weighting (vs sqrt_k)
    2. no memory (alpha=0)
    3. constant lr schedule (vs cosine)
SMDA 4 个变体相互之间只差 alpha_schedule, 其余完全一致。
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

from optimizers.SMDA_ablation import SMDAAblation


# =========================
# 训练超参 (PyCharm 直接 Run 时改这里)
# =========================
EPOCHS = 50
BATCH_SIZE = 128
TRAIN_SIZE = 50000
STEPS_PER_EPOCH = (TRAIN_SIZE + BATCH_SIZE - 1) // BATCH_SIZE  # 391
TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH                          # 19,550
ALPHA_TAU_DEFAULT = TOTAL_STEPS / 2.0                           # 9,775


RUN_SETTINGS = {
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "num_workers": 4,
    "seeds": [42],
    "data_dir": str(PROJECT_ROOT / "data"),
    "results_dir": str(PROJECT_ROOT / "results"),
    "no_cuda": False,
    "download": True,
    "no_save_model": False,
    "log_interval": 5,
}


# =========================
# 5 个对比变体
# =========================
def _base():
    return {
        "class": "SMDAAblation",
        "lr": 1.0,
        "alpha": 0.2,
        "gamma": 0.2,
        "beta_scale": 1.0,
        "weight_decay": 3e-4,
        "schedule": "cosine",
        "grad_weighting": "sqrt_k",
        "prox_center": "x0",
        "alpha_schedule": "decay",
    }


ABLATION_CONFIGS = {
    # 基线: Nesterov 2009 原始 DA (无 memory, unit weight, x_0 anchor, constant lr)
    # 与 SMDA 系列同样的 weight_decay, 但不带 cosine schedule
    "Original_DA": {
        **_base(),
        "alpha": 0.0,
        "grad_weighting": "unit",
        "schedule": "constant",      # ★ 不带 cosine
        "alpha_schedule": "decay",   # alpha=0 时 schedule 无效, 任意填一个合法值
    },
    # ★ 论文版: alpha_k = alpha_0 / (k+1)
    "SMDA_decay": {
        **_base(),
        "alpha_schedule": "decay",
    },
    # 对比 1: alpha_k 不随 k 衰减
    "SMDA_const": {
        **_base(),
        "alpha_schedule": "const",
    },
    # 对比 2: alpha_k = alpha_0 / sqrt(k+1)
    "SMDA_sqrt_decay": {
        **_base(),
        "alpha_schedule": "sqrt_decay",
    },
    # 对比 3: alpha_k = alpha_0 * exp(-k / tau)
    "SMDA_exp_decay": {
        **_base(),
        "alpha_schedule": "exp_decay",
        "alpha_tau": ALPHA_TAU_DEFAULT,
    },
}


# =========================
# 训练框架 (复制自 0.CIFAR-10_RESNET-18_quick/training/run_all_algorithms.py)
# =========================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return torch.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.expansion, num_classes)
        self._initialize_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return self.linear(out)


def ResNet18(num_classes=10):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def build_loaders(args):
    import torchvision
    import torchvision.transforms as transforms

    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    trainset = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=True, download=args.download, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=args.download, transform=transform_test
    )
    train_loader = DataLoader(
        trainset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        testset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    return train_loader, test_loader


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def slugify(value):
    value = str(value)
    value = re.sub(r"[^0-9A-Za-z._-]+", "-", value)
    return value.strip("-") or "run"


def config_signature(config):
    keys = [key for key in sorted(config) if key not in {"class", "milestones"}]
    parts = []
    for key in keys:
        value = config[key]
        if value is None:
            rendered = "none"
        elif isinstance(value, float):
            rendered = f"{value:g}"
        else:
            rendered = str(value)
        parts.append(f"{key}-{rendered}")
    return slugify("__".join(parts))


def output_stem(exp_name, config, seed, timestamp):
    return f"{slugify(exp_name)}__{config_signature(config)}__seed-{seed}__{timestamp}"


def create_optimizer(model, config):
    opt_class = config["class"]
    params = model.parameters()
    if opt_class == "SMDAAblation":
        return SMDAAblation(
            params,
            lr=config.get("lr", 1.0),
            alpha=config.get("alpha", 0.2),
            gamma=config.get("gamma", 0.2),
            beta_scale=config.get("beta_scale", 1.0),
            weight_decay=config.get("weight_decay", 0.0),
            grad_weighting=config.get("grad_weighting", "unit"),
            prox_center=config.get("prox_center", "x0"),
            alpha_schedule=config.get("alpha_schedule", "decay"),
            alpha_tau=config.get("alpha_tau", None),
        )
    raise ValueError(f"Unknown optimizer class: {opt_class}")


def adjust_learning_rate(optimizer, epoch, total_epochs, config):
    base_lr = config.get("lr", 1.0)
    schedule = config.get("schedule", "cosine")
    if schedule == "cosine":
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / max(1, total_epochs)))
    elif schedule == "constant":
        lr = base_lr
    elif schedule == "milestone":
        decay_factor = 1.0
        for milestone in sorted(config.get("milestones", [])):
            if epoch >= milestone:
                decay_factor *= 0.1
        lr = base_lr * decay_factor
    else:
        raise ValueError(f"Unknown schedule: {schedule}")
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
    plt.plot(epochs, results["test_loss"], label="test")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, results["train_acc"], label="train")
    plt.plot(epochs, results["test_acc"], label="test")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_single_config(exp_name, config, seed, args, device, train_loader, test_loader, timestamp):
    print(f"\n{'=' * 80}")
    print(f"Variant: {exp_name} | Seed: {seed}")
    print(f"Config: {config}")
    print(f"{'=' * 80}")
    set_seed(seed)
    model = ResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, config)
    stem = output_stem(exp_name, config, seed, timestamp)
    variant_dir = Path(args.results_dir) / exp_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    result_path = variant_dir / f"{stem}.json"
    figure_path = variant_dir / f"{stem}.png"
    checkpoint_path = variant_dir / f"{stem}.pth"
    results = {
        "experiment": exp_name,
        "model": "ResNet-18",
        "dataset": "CIFAR-10",
        "seed": seed,
        "config": config,
        "train_loss": [], "train_acc": [],
        "test_loss": [], "test_acc": [],
        "best_acc": 0.0, "best_epoch": 0,
        "final_acc": 0.0, "training_time": 0.0,
        "files": {
            "json": result_path.name,
            "figure": figure_path.name,
            "checkpoint": checkpoint_path.name if not args.no_save_model else "",
        },
    }
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        lr = adjust_learning_rate(optimizer, epoch, args.epochs, config)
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
                f"lr={lr:.6g} train={train_acc:.2f}% test={test_acc:.2f}% "
                f"best={results['best_acc']:.2f}%"
            )
    results["training_time"] = time.time() - start
    results["final_acc"] = results["test_acc"][-1]
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    plot_run(results, figure_path)
    return results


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
    return parser


def apply_run_settings(args):
    for key, value in RUN_SETTINGS.items():
        setattr(args, key, value)
    return args


def print_setup():
    print("=" * 80)
    print("Memory Schedule Ablation (CIFAR-10 + ResNet-18, 50 epoch, seed 42)")
    print("=" * 80)
    print(f"  共同条件: lr=1.0, gamma=0.2, prox_center=x0, weight_decay=3e-4")
    print(f"  Original_DA: schedule=constant (无 cosine)")
    print(f"  SMDA 系列:   schedule=cosine")
    print(f"  total steps = {TOTAL_STEPS} (50 epoch x {STEPS_PER_EPOCH} batches/epoch)")
    print(f"  alpha_tau (exp_decay) = {ALPHA_TAU_DEFAULT:.0f}  (= T/2)")
    print("-" * 80)
    for name, cfg in ABLATION_CONFIGS.items():
        a = cfg.get("alpha", 0.0)
        gw = cfg.get("grad_weighting", "unit")
        lr_sched = cfg.get("schedule", "cosine")
        sched = cfg.get("alpha_schedule", "decay")
        tau = cfg.get("alpha_tau", None)
        extra = f", tau={tau:.0f}" if tau is not None else ""
        print(
            f"  [{name:18s}]  grad={gw}, alpha={a}, "
            f"lr_sched={lr_sched}, alpha_schedule={sched}{extra}"
        )
    print("=" * 80)


def summarize(all_runs, results_dir, timestamp):
    table = {}
    for run in all_runs:
        name = run["experiment"]
        table[name] = {
            "best_acc": run["best_acc"],
            "best_epoch": run["best_epoch"],
            "final_acc": run["final_acc"],
            "training_time_sec": round(run["training_time"], 2),
            "config": run["config"],
            "seed": run["seed"],
        }

    # SMDA 系列单独排名, Original_DA 作为 baseline 单列
    smda = [(n, info["best_acc"]) for n, info in table.items() if n != "Original_DA"]
    smda.sort(key=lambda x: -x[1])
    original = table.get("Original_DA")

    report = {
        "timestamp": timestamp,
        "task": "ResNet-18 on CIFAR-10 (memory schedule ablation, single seed)",
        "common_setup": {
            "lr": 1.0, "gamma": 0.2, "beta_scale": 1.0, "prox_center": "x0",
            "weight_decay": 3e-4, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "seed": 42,
            "Original_DA_schedule": "constant",
            "SMDA_schedule": "cosine",
        },
        "smda_ranking": [{"name": n, "best_acc": round(a, 4)} for n, a in smda],
        "original_da_baseline": {
            "best_acc": round(original["best_acc"], 4) if original else None,
            "final_acc": round(original["final_acc"], 4) if original else None,
        },
        "details": table,
    }

    out_path = Path(results_dir) / f"schedule_ablation__compare__{timestamp}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("Memory Schedule Ablation 对比结果")
    print("=" * 80)
    print("  --- SMDA-NC variants (sqrt_k weighting) ---")
    for i, (name, acc) in enumerate(smda, 1):
        print(
            f"  [{i}] {name:18s}  best_acc = {acc:6.2f}%  "
            f"final_acc = {table[name]['final_acc']:6.2f}%  "
            f"time = {table[name]['training_time_sec']:.0f}s"
        )
    print("  " + "-" * 70)
    if original is not None:
        print(
            f"  [B] {'Original_DA':18s}  best_acc = {original['best_acc']:6.2f}%  "
            f"final_acc = {original['final_acc']:6.2f}%  "
            f"time = {original['training_time_sec']:.0f}s   (baseline)"
        )
    print()
    if smda and original is not None:
        best_smda_name, best_smda_acc = smda[0]
        print(f"  最佳 SMDA 变体: {best_smda_name} ({best_smda_acc:.2f}%)")
        print(f"  vs Original DA: +{best_smda_acc - original['best_acc']:.2f}%")
    print(f"  Report saved: {out_path}")
    print("=" * 80)


def run_configs(configs, args):
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Device: {device}")
    print(f"Results: {results_dir}")
    print(f"Seeds: {args.seeds}")
    print(f"Variants: {list(configs)}")
    train_loader, test_loader = build_loaders(args)
    all_runs = []
    for exp_name, config in configs.items():
        for seed in args.seeds:
            run_result = run_single_config(
                exp_name, copy.deepcopy(config), seed, args, device,
                train_loader, test_loader, timestamp,
            )
            all_runs.append(run_result)
    return all_runs, timestamp


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Memory schedule ablation (5 variants + Original DA baseline)."
    )
    add_common_args(parser)
    args = parser.parse_args(argv)

    click_run = argv is None and len(sys.argv) == 1
    if click_run:
        args = apply_run_settings(args)

    print_setup()

    configs = copy.deepcopy(ABLATION_CONFIGS)
    all_runs, timestamp = run_configs(configs, args)
    summarize(all_runs, args.results_dir, timestamp)


if __name__ == "__main__":
    main()
