"""
实验 4: Penn Treebank (PTB) + LSTM 语言建模, 优化器对比。

5 个算法 (与 exp1/2/3 对齐, 无 MDA):
    AdamW, SGDM, MADGRAD, DMAdam, SMDA

参数主要参考 DMAdam 原文 Table 5 (LSTM-2 on PTB):
    DMAdam: ct=1.9, lr=0.1, beta=0.999, eps=1e-8, weight_decay=1.2e-6

模型: 标准 PTB-medium 配置 (hidden=650, num_layers=2, dropout=0.5)。
评估指标: Validation/Test Perplexity (越小越好)。
"""

import argparse
import copy
import json
import math
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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
    "epochs": 40,
    "batch_size": 20,                 # PTB 标准小 batch
    "bptt": 35,                       # BPTT 序列长度
    "clip": 0.25,                     # gradient clipping (norm)
    "num_workers": 0,                 # PTB 数据小, 不需要 workers
    "seeds": [1],                     # 先单 seed 验证效果, 全实验跑完后再补 3 seed
    "data_dir": str(PROJECT_ROOT / "data"),
    "results_dir": str(PROJECT_ROOT / "results"),
    "no_cuda": False,
    "download": True,
    "no_save_model": False,
    "log_interval": 1,
    # 模型参数 (PTB-medium, DMAdam paper 配置)
    "emb_dim": 650,
    "hidden_dim": 650,
    "num_layers": 2,                  # 切换 1/2/3 即可跑 LSTM-1/2/3
    "dropout": 0.5,
    "tied": False,
}


# DMAdam 原文 Table 5 的 ct 因 num_layers 不同 (LSTM-1: 0.8, LSTM-2: 1.9, LSTM-3: 2.5)
DMADAM_CT_BY_LAYERS = {1: 0.8, 2: 1.9, 3: 2.5}


def _default_configs(num_layers):
    """根据 num_layers 生成 DMAdam 的 ct (其他算法 ct 与 num_layers 无关)。"""
    dmadam_ct = DMADAM_CT_BY_LAYERS.get(num_layers, 1.9)
    return {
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
            "lr": 1.0,                    # PTB-LSTM 习惯 SGD-M lr 较大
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
            "lr": 0.1,                    # DMAdam 原文 Table 5
            "ct": dmadam_ct,              # LSTM-1/2/3 各自的 ct
            "beta": 0.999,
            "eps": 1e-8,
            "weight_decay": 1.2e-6,
            "amsgrad": False,
            "milestones": [20, 30],
        },
        "SMDA": {
            "class": "SMDA",
            "lr": 0.1,                    # PTB-LSTM 序列长, 用小 lr 避免梯度爆炸
            "alpha": 0.2,
            "gamma": 0.1,                 # 与 exp2 SMDA 74.42% 配置对齐
            "beta_scale": 1.0,
            "weight_decay": 1.2e-6,
            "milestones": [20, 30],
        },
    }


DEFAULT_CONFIGS = _default_configs(RUN_SETTINGS["num_layers"])


# =========================================================================
# PTB 数据加载
# =========================================================================
PTB_URL_BASE = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data"
PTB_FILES = ("ptb.train.txt", "ptb.valid.txt", "ptb.test.txt")

# 候选文件名 (兼容: ptb.train.txt / train.txt / ptb_train.txt / ptb.train / 等)
_PTB_NAME_ALIASES = {
    "ptb.train.txt": ("ptb.train.txt", "train.txt", "ptb_train.txt", "ptb.train"),
    "ptb.valid.txt": ("ptb.valid.txt", "valid.txt", "ptb_valid.txt", "ptb.valid"),
    "ptb.test.txt":  ("ptb.test.txt",  "test.txt",  "ptb_test.txt",  "ptb.test"),
}


def _find_ptb_file(data_dir, canonical):
    """在 data_dir 及其子目录下查找 PTB 文件 (支持多种命名)。返回找到的 Path 或 None。"""
    aliases = _PTB_NAME_ALIASES[canonical]
    # 1. data_dir 顶层
    for alt in aliases:
        p = data_dir / alt
        if p.exists() and p.stat().st_size > 1000:
            return p
    # 2. 递归找子目录 (最多 3 层, 避免扫太深)
    for alt in aliases:
        for p in data_dir.rglob(alt):
            if p.exists() and p.stat().st_size > 1000:
                # 限制深度避免误命中
                if len(p.relative_to(data_dir).parts) <= 3:
                    return p
    return None


def download_ptb(data_dir):
    """
    准备 PTB 数据。优先级:
      1. data_dir 或其子目录里已有同名/别名文件 -> 复制到 data_dir/ptb.*.txt
      2. 都没有 -> 从 GitHub 镜像下载 (~5 MB 总共)
    """
    import shutil

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for canonical in PTB_FILES:
        target = data_dir / canonical
        if target.exists() and target.stat().st_size > 1000:
            continue
        # 找候选 (允许在子目录里, 允许别名)
        found = _find_ptb_file(data_dir, canonical)
        if found is not None and found != target:
            shutil.copy2(found, target)
            print(f"Found {found.relative_to(data_dir)} -> copied to {target.name}")
            continue
        # 都找不到才下载
        url = f"{PTB_URL_BASE}/{canonical}"
        print(f"Downloading {url} -> {target}")
        urllib.request.urlretrieve(url, target)


class PTBVocab:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word):
        if word not in self.word2idx:
            self.idx2word.append(word)
            self.word2idx[word] = len(self.idx2word) - 1
        return self.word2idx[word]

    def __len__(self):
        return len(self.idx2word)


class PTBCorpus:
    """读取 PTB train/valid/test, 第一遍建词表 (含 <eos>), 第二遍编码成 LongTensor。"""

    def __init__(self, data_dir, download=True):
        data_dir = Path(data_dir)
        if download:
            download_ptb(data_dir)
        self.vocab = PTBVocab()
        # 先扫一遍 train 建词表 (PTB 习惯只用 train 词表)
        self._build_vocab(data_dir / PTB_FILES[0])
        self.train = self._encode(data_dir / PTB_FILES[0])
        self.valid = self._encode(data_dir / PTB_FILES[1])
        self.test = self._encode(data_dir / PTB_FILES[2])

    def _build_vocab(self, path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                for word in line.split() + ["<eos>"]:
                    self.vocab.add_word(word)

    def _encode(self, path):
        ids = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                for word in line.split() + ["<eos>"]:
                    # 验证/测试集若出现 OOV (理论上 PTB 已替换为 <unk>), 用 <unk>
                    ids.append(self.vocab.word2idx.get(word, self.vocab.word2idx["<unk>"]))
        return torch.tensor(ids, dtype=torch.long)


def batchify(data, batch_size):
    """[N] -> [N//batch_size, batch_size] (列方向连续, BPTT 友好)。"""
    nbatch = data.size(0) // batch_size
    data = data[: nbatch * batch_size]
    return data.view(batch_size, -1).t().contiguous()


def get_batch(source, i, bptt):
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i : i + seq_len]
    target = source[i + 1 : i + 1 + seq_len].reshape(-1)
    return data, target


def repackage_hidden(h):
    if isinstance(h, torch.Tensor):
        return h.detach()
    return tuple(repackage_hidden(v) for v in h)


# =========================================================================
# LSTM 模型
# =========================================================================
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, emb_dim=650, hidden_dim=650, num_layers=2,
                 dropout=0.5, tied=False):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(
            emb_dim, hidden_dim, num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.Linear(hidden_dim, vocab_size)
        if tied:
            assert emb_dim == hidden_dim, "Tied weights require emb_dim == hidden_dim"
            self.decoder.weight = self.encoder.weight
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.init_weights()

    def init_weights(self):
        init_range = 0.1
        self.encoder.weight.data.uniform_(-init_range, init_range)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-init_range, init_range)

    def init_hidden(self, batch_size, device):
        weight = next(self.parameters())
        h = weight.new_zeros(self.num_layers, batch_size, self.hidden_dim)
        c = weight.new_zeros(self.num_layers, batch_size, self.hidden_dim)
        return (h.to(device), c.to(device))

    def forward(self, input_, hidden):
        emb = self.drop(self.encoder(input_))
        output, hidden = self.lstm(emb, hidden)
        output = self.drop(output)
        decoded = self.decoder(output)
        return decoded, hidden


# =========================================================================
# 训练辅助
# =========================================================================
def add_common_args(parser):
    parser.add_argument("--epochs", type=int, default=RUN_SETTINGS["epochs"])
    parser.add_argument("--batch-size", type=int, default=RUN_SETTINGS["batch_size"])
    parser.add_argument("--bptt", type=int, default=RUN_SETTINGS["bptt"])
    parser.add_argument("--clip", type=float, default=RUN_SETTINGS["clip"])
    parser.add_argument("--num-workers", type=int, default=RUN_SETTINGS["num_workers"])
    parser.add_argument("--seeds", type=int, nargs="+", default=RUN_SETTINGS["seeds"])
    parser.add_argument("--data-dir", type=str, default=RUN_SETTINGS["data_dir"])
    parser.add_argument("--results-dir", type=str, default=RUN_SETTINGS["results_dir"])
    parser.add_argument("--no-cuda", action="store_true", default=RUN_SETTINGS["no_cuda"])
    parser.add_argument("--download", dest="download", action="store_true", default=RUN_SETTINGS["download"])
    parser.add_argument("--no-download", dest="download", action="store_false")
    parser.add_argument("--no-save-model", action="store_true", default=RUN_SETTINGS["no_save_model"])
    parser.add_argument("--log-interval", type=int, default=RUN_SETTINGS["log_interval"])
    parser.add_argument("--emb-dim", type=int, default=RUN_SETTINGS["emb_dim"])
    parser.add_argument("--hidden-dim", type=int, default=RUN_SETTINGS["hidden_dim"])
    parser.add_argument("--num-layers", type=int, default=RUN_SETTINGS["num_layers"])
    parser.add_argument("--dropout", type=float, default=RUN_SETTINGS["dropout"])
    parser.add_argument("--tied", action="store_true", default=RUN_SETTINGS["tied"])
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


def train_one_epoch(model, train_data, optimizer, criterion, args, device):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    hidden = model.init_hidden(args.batch_size, device)
    for i in range(0, train_data.size(0) - 1, args.bptt):
        data, target = get_batch(train_data, i, args.bptt)
        data, target = data.to(device), target.to(device)
        hidden = repackage_hidden(hidden)
        optimizer.zero_grad()
        output, hidden = model(data, hidden)
        loss = criterion(output.view(-1, output.size(-1)), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        total_loss += loss.item() * target.size(0)
        total_tokens += target.size(0)
    return total_loss / total_tokens, math.exp(total_loss / total_tokens)


def evaluate_split(model, data_source, criterion, args, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    hidden = model.init_hidden(args.batch_size, device)
    with torch.no_grad():
        for i in range(0, data_source.size(0) - 1, args.bptt):
            data, target = get_batch(data_source, i, args.bptt)
            data, target = data.to(device), target.to(device)
            hidden = repackage_hidden(hidden)
            output, hidden = model(data, hidden)
            loss = criterion(output.view(-1, output.size(-1)), target)
            total_loss += loss.item() * target.size(0)
            total_tokens += target.size(0)
    return total_loss / total_tokens, math.exp(total_loss / total_tokens)


def plot_run(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skip figure because matplotlib is unavailable: {exc}")
        return
    epochs = range(1, len(results["val_ppl"]) + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, results["train_loss"], label="train")
    plt.plot(epochs, results["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss (nats/token)")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, results["train_ppl"], label="train")
    plt.plot(epochs, results["val_ppl"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("perplexity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_single_config(exp_name, config, seed, args, device, train_data, val_data, test_data,
                      vocab_size, timestamp):
    print(f"\n{'=' * 80}")
    print(f"Experiment: {exp_name} | Seed: {seed}")
    print(f"Config: {config}")
    print(f"{'=' * 80}")
    set_seed(seed)
    model = LSTMModel(
        vocab_size=vocab_size,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        tied=args.tied,
    ).to(device)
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
        "model": f"LSTM-{args.num_layers}",
        "dataset": "PTB",
        "seed": seed,
        "config": config,
        "model_config": {
            "emb_dim": args.emb_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "tied": args.tied,
        },
        "train_loss": [],
        "train_ppl": [],
        "val_loss": [],
        "val_ppl": [],
        "best_val_ppl": float("inf"),
        "best_epoch": 0,
        "final_val_ppl": 0.0,
        "test_ppl_at_best": 0.0,
        "test_ppl_final": 0.0,
        "training_time": 0.0,
        "files": {
            "json": result_path.name,
            "figure": figure_path.name,
            "checkpoint": checkpoint_path.name if not args.no_save_model else "",
        },
    }

    # 评估时和训练用同一 batch_size (PTB 习惯)
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        lr = adjust_learning_rate(optimizer, epoch, config)
        train_loss, train_ppl = train_one_epoch(model, train_data, optimizer, criterion, args, device)
        val_loss, val_ppl = evaluate_split(model, val_data, criterion, args, device)
        results["train_loss"].append(train_loss)
        results["train_ppl"].append(train_ppl)
        results["val_loss"].append(val_loss)
        results["val_ppl"].append(val_ppl)
        if val_ppl < results["best_val_ppl"]:
            results["best_val_ppl"] = val_ppl
            results["best_epoch"] = epoch
            if not args.no_save_model:
                torch.save(model.state_dict(), checkpoint_path)
            # 在 best 时同步评估 test
            _, results["test_ppl_at_best"] = evaluate_split(model, test_data, criterion, args, device)
        if epoch == 1 or epoch == args.epochs or epoch % args.log_interval == 0:
            print(
                f"[{exp_name} seed={seed}] epoch {epoch:3d}/{args.epochs} "
                f"lr={lr:.6g} train_ppl={train_ppl:7.2f} val_ppl={val_ppl:7.2f} "
                f"best_val={results['best_val_ppl']:7.2f}"
            )
    # 最终再评估一次 test
    _, results["test_ppl_final"] = evaluate_split(model, test_data, criterion, args, device)
    results["training_time"] = time.time() - start
    results["final_val_ppl"] = results["val_ppl"][-1]

    # 为了让 analyze_results 等工具能复用 "best_acc / final_acc" 接口,
    # 用负 PPL 作为类 accuracy 的字段 (越大越好的方向)。但保留 best_val_ppl 作权威字段。
    results["best_acc"] = -results["best_val_ppl"]
    results["final_acc"] = -results["final_val_ppl"]
    results["test_acc"] = [-p for p in results["val_ppl"]]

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
        best = [row["best_val_ppl"] for row in rows]
        final = [row["final_val_ppl"] for row in rows]
        test_best = [row["test_ppl_at_best"] for row in rows]
        test_final = [row["test_ppl_final"] for row in rows]
        summary[exp_name] = {
            "seeds": [row["seed"] for row in rows],
            "best_val_ppl_mean": float(np.mean(best)),
            "best_val_ppl_std": float(np.std(best)),
            "final_val_ppl_mean": float(np.mean(final)),
            "final_val_ppl_std": float(np.std(final)),
            "test_ppl_at_best_mean": float(np.mean(test_best)),
            "test_ppl_at_best_std": float(np.std(test_best)),
            "test_ppl_final_mean": float(np.mean(test_final)),
            "test_ppl_final_std": float(np.std(test_final)),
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
    print(f"Model: LSTM-{args.num_layers}, hidden={args.hidden_dim}, dropout={args.dropout}")

    # Load PTB once, batchify per data split
    corpus = PTBCorpus(args.data_dir, download=args.download)
    vocab_size = len(corpus.vocab)
    print(f"PTB vocab size: {vocab_size}")
    train_data = batchify(corpus.train, args.batch_size).to(device)
    val_data = batchify(corpus.valid, args.batch_size).to(device)
    test_data = batchify(corpus.test, args.batch_size).to(device)

    all_runs = []
    for exp_name, config in configs.items():
        for seed in args.seeds:
            run_result = run_single_config(
                exp_name,
                copy.deepcopy(config),
                seed,
                args,
                device,
                train_data,
                val_data,
                test_data,
                vocab_size,
                timestamp,
            )
            all_runs.append(run_result)

    grouped_summary = aggregate_results(all_runs)
    for exp_name, exp_summary in grouped_summary.items():
        summary = {
            "timestamp": timestamp,
            "task": f"LSTM-{args.num_layers} on PTB",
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
        description="Run all optimizer experiments on PTB + LSTM."
    )
    add_common_args(parser)
    parser.add_argument("--set", nargs="*", default=[], help="key=value override applied to every config.")
    args = parser.parse_args(argv)

    # 根据 num_layers 重新生成默认 configs (DMAdam ct 因层数而异)
    configs = copy.deepcopy(_default_configs(args.num_layers))
    overrides = parse_overrides(args.set)
    for config in configs.values():
        config.update(overrides)
    run_configs(configs, args)


if __name__ == "__main__":
    main()
