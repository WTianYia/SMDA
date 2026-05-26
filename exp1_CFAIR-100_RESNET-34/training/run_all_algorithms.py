import argparse
import copy
import json
import os
import pickle
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from optimizers.AdamW_optimizer import create_adamw
from optimizers.DMAdam_optimizer import DMAdam
from optimizers.MADGRAD_optimizer import MADGRAD
from optimizers.SGDM_optimizer import create_sgdm
from optimizers.SMDA_optimizer import SMDA


# =========================
# PyCharm 直接运行时改这里
# =========================
RUN_SETTINGS = {
    "epochs": 200,
    "batch_size": 128,
    "num_workers": 4,
    "seeds": [1, 42, 152],
    "data_dir": str(PROJECT_ROOT / "data"),
    "results_dir": str(PROJECT_ROOT / "results"),
    "no_cuda": False,
    "download": True,
    "no_save_model": False,
    "log_interval": 10,
}


DEFAULT_CONFIGS = {
    "AdamW": {
        "class": "AdamW",
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.01,
        "milestones": [150, 185],
    },
    "SGDM": {
        "class": "SGDM",
        "lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "milestones": [150, 185],
    },
    "MADGRAD": {
        "class": "MADGRAD",
        "lr": 0.00025,
        "momentum": 0.9,
        "weight_decay": 0.0003,
        "eps": 1e-6,
        "decouple_decay": False,
        "milestones": [150, 185],
    },
    "DMAdam": {
        "class": "DMAdam",
        "lr": 0.001,
        "ct": 1.2,
        "beta": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.0005,
        "amsgrad": False,
        "milestones": [150, 185],
    },
    "SMDA": {
        "class": "SMDA",
        "lr": 1.0,
        "alpha": 0.2,
        "gamma": 0.2,
        "beta_scale": 1.0,
        "weight_decay": 0.0003,
        "milestones": [150, 185],
    },
}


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
    def __init__(self, block, num_blocks, num_classes=100):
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


def ResNet34(num_classes=100):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)


class FlatCIFAR100(Dataset):
    def __init__(self, root, train=True, transform=None):
        from PIL import Image

        self.root = Path(root)
        self.transform = transform
        self.image_cls = Image
        file_name = "train" if train else "test"
        file_path = self.root / file_name
        with file_path.open("rb") as f:
            entry = pickle.load(f, encoding="latin1")
        self.data = entry["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.targets = entry["fine_labels"]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        img = self.image_cls.fromarray(self.data[index])
        target = self.targets[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def flatten_cifar100_data(data_dir):
    data_dir = Path(data_dir)
    nested = data_dir / "cifar-100-python"
    if not nested.exists():
        return
    for name in ["train", "test", "meta", "file.txt~"]:
        src = nested / name
        dst = data_dir / name
        if src.exists() and not dst.exists():
            src.replace(dst)
    try:
        nested.rmdir()
    except OSError:
        pass


def ensure_flat_cifar100(data_dir, download):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    flatten_cifar100_data(data_dir)
    if (data_dir / "train").exists() and (data_dir / "test").exists():
        return
    if not download:
        raise FileNotFoundError(f"CIFAR-100 files not found in {data_dir}")
    import torchvision

    torchvision.datasets.CIFAR100(root=str(data_dir), train=True, download=True)
    torchvision.datasets.CIFAR100(root=str(data_dir), train=False, download=True)
    flatten_cifar100_data(data_dir)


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
    for milestone in sorted(config.get("milestones", [150, 185])):
        if epoch >= milestone:
            decay_factor *= 0.1
    lr = base_lr * decay_factor
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def build_loaders(args):
    import torchvision.transforms as transforms

    ensure_flat_cifar100(args.data_dir, args.download)
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)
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
    trainset = FlatCIFAR100(root=args.data_dir, train=True, transform=transform_train)
    testset = FlatCIFAR100(root=args.data_dir, train=False, transform=transform_test)
    train_loader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        testset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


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
    print(f"Experiment: {exp_name} | Seed: {seed}")
    print(f"Config: {config}")
    print(f"{'=' * 80}")
    set_seed(seed)
    model = ResNet34(num_classes=100).to(device)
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
        "model": "ResNet-34",
        "dataset": "CIFAR-100",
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
                f"lr={lr:.6g} train={train_acc:.2f}% test={test_acc:.2f}% "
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
            "task": "ResNet-34 on CIFAR-100",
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
    parser = argparse.ArgumentParser(description="Run all 6 ResNet-34/CIFAR-100 optimizer experiments.")
    add_common_args(parser)
    parser.add_argument("--set", nargs="*", default=[], help="Apply key=value override to every optimizer config.")
    args = parser.parse_args(argv)
    overrides = parse_overrides(args.set)
    configs = copy.deepcopy(DEFAULT_CONFIGS)
    for config in configs.values():
        config.update(overrides)
    run_configs(configs, args)


if __name__ == "__main__":
    main()
