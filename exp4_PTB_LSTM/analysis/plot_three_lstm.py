"""
一键画 LSTM-1 / LSTM-2 / LSTM-3 三张训练曲线 + 三张柱状图。

读取:
    analysis/selected_data/lstm-1/*.json   (5 个算法的 LSTM-1 结果)
    analysis/selected_data/lstm-2/*.json   (5 个算法的 LSTM-2 结果)
    analysis/selected_data/lstm-3/*.json   (5 个算法的 LSTM-3 结果)

输出:
    analysis/figures/lstm-1__val_ppl_curves.png
    analysis/figures/lstm-1__best_val_ppl_bar.png
    analysis/figures/lstm-2__val_ppl_curves.png
    analysis/figures/lstm-2__best_val_ppl_bar.png
    analysis/figures/lstm-3__val_ppl_curves.png
    analysis/figures/lstm-3__best_val_ppl_bar.png
    analysis/figures/lstm_summary_3panel.png        (一张大图: 3 个面板对比)

直接 PyCharm 点 Run 即可。
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELECTED_DATA_DIR = PROJECT_ROOT / "analysis" / "selected_data"
FIGURES_DIR = PROJECT_ROOT / "analysis" / "figures"


# 算法画图顺序 + 颜色 (与论文表格列顺序一致, 让 reviewer 容易读)
ALGO_ORDER = ["AdamW", "DMAdam", "MADGRAD", "SGDM", "SMDA"]
ALGO_COLORS = {
    "AdamW":   "#1f77b4",   # blue
    "DMAdam":  "#ff7f0e",   # orange
    "MADGRAD": "#2ca02c",   # green
    "SGDM":    "#d62728",   # red
    "SMDA":    "#9467bd",   # purple
}

LSTM3_Y_UPPER_LIMITS = {
    "val_ppl": 360.0,
    "train_ppl": 600.0,
}


def get_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:
        print(f"matplotlib unavailable: {exc}")
        return None


def algo_of(path):
    """从文件名前缀提取算法名 (AdamW / SGDM / MADGRAD / DMAdam / SMDA)。"""
    stem = path.name
    for algo in ALGO_ORDER:
        if stem.startswith(algo + "_") or stem.startswith(algo + "__"):
            return algo
    return None


def load_layer(layer_dir):
    """读取 layer_dir 下 5 个算法的 JSON, 返回 {algo: data_dict}。"""
    if not layer_dir.exists():
        return {}
    out = {}
    for jf in layer_dir.glob("*.json"):
        if "summary" in jf.name:
            continue
        algo = algo_of(jf)
        if algo is None:
            continue
        with jf.open("r", encoding="utf-8") as f:
            d = json.load(f)
        out[algo] = d
    return out


def plot_curves_one_layer_legacy(layer_data, layer_name, out_path, plt):
    """画一张 val PPL 曲线图。"""
    plt.figure(figsize=(7, 4.5))
    for algo in ALGO_ORDER:
        if algo not in layer_data:
            continue
        d = layer_data[algo]
        val_ppl = d.get("val_ppl", [])
        if not val_ppl:
            continue
        epochs = range(1, len(val_ppl) + 1)
        plt.plot(epochs, val_ppl, label=algo, color=ALGO_COLORS[algo], linewidth=1.6)
    plt.xlabel("epoch")
    plt.ylabel("validation perplexity (lower is better)")
    plt.title(f"PTB / {layer_name} — Validation PPL")
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, alpha=0.3)
    # PPL 通常 spread 比较大, log scale 让 SMDA vs DMAdam 等小差异看得清
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"  saved: {out_path.name}")


def plot_bar_one_layer(layer_data, layer_name, out_path, plt):
    """画一张 best val PPL 柱状图。"""
    labels = []
    values = []
    colors = []
    for algo in ALGO_ORDER:
        if algo not in layer_data:
            continue
        d = layer_data[algo]
        ppl = d.get("best_val_ppl")
        if ppl is None:
            continue
        labels.append(algo)
        values.append(ppl)
        colors.append(ALGO_COLORS[algo])

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, values, color=colors)
    # 在每个柱顶标数值
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=9)
    plt.ylabel("best validation PPL (lower is better)")
    plt.title(f"PTB / {layer_name}")
    # 让最低 PPL 的算法的柱顶留点空间
    if values:
        plt.ylim(min(values) * 0.92, max(values) * 1.06)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"  saved: {out_path.name}")


def plot_three_panel_summary(all_data, out_path, plt):
    """3 个 LSTM 层数的 best_val_ppl 在一张大图里 (论文 Figure 用)。"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
    for ax, layer_idx in zip(axes, [1, 2, 3]):
        layer_name = f"LSTM-{layer_idx}"
        layer_data = all_data.get(layer_idx, {})
        labels, values, colors = [], [], []
        for algo in ALGO_ORDER:
            if algo not in layer_data:
                continue
            ppl = layer_data[algo].get("best_val_ppl")
            if ppl is None:
                continue
            labels.append(algo)
            values.append(ppl)
            colors.append(ALGO_COLORS[algo])
        bars = ax.bar(labels, values, color=colors)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(layer_name)
        ax.set_ylabel("best val PPL")
        ax.grid(True, axis="y", alpha=0.3)
        if values:
            ax.set_ylim(min(values) * 0.92, max(values) * 1.06)
    fig.suptitle("PTB Language Modeling: Best Validation PPL Across LSTM Depths", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path.name}")


def plot_curves_one_layer(layer_data, layer_name, metric_key, ylabel, out_path, plt):
    """Plot one PPL curve figure for a single LSTM depth."""
    fig, ax = plt.subplots(figsize=(9, 5.4))
    all_values = []
    series = []
    max_epoch = 0
    for algo in ALGO_ORDER:
        if algo not in layer_data:
            continue
        d = layer_data[algo]
        values = [float(value) for value in d.get(metric_key, [])]
        if not values:
            continue
        epochs = range(1, len(values) + 1)
        max_epoch = max(max_epoch, len(values))
        all_values.extend(values)
        ax.plot(epochs, values, label=algo, color=ALGO_COLORS[algo], linewidth=2.0)
        series.append((epochs, values, ALGO_COLORS[algo]))

    if not all_values:
        return

    y_min = min(all_values)
    y_max = max(all_values)
    y_pad = max(1.0, (y_max - y_min) * 0.05)
    y_upper = y_max + y_pad
    if layer_name == "LSTM-3" and metric_key in LSTM3_Y_UPPER_LIMITS:
        y_upper = LSTM3_Y_UPPER_LIMITS[metric_key]
    ax.set_xlim(1, max_epoch)
    ax.set_ylim(max(0.0, y_min - y_pad), y_upper)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.grid(True, which="major", axis="both", color="#9aa0a6", linewidth=0.7, alpha=0.28)
    ax.grid(True, which="minor", axis="both", color="#9aa0a6", linewidth=0.45, alpha=0.12)
    ax.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.9, edgecolor="#d0d0d0")

    zoom_start = max(1, int(max_epoch * 0.85))
    zoom_values = []
    inset_ax = ax.inset_axes([0.68, 0.68, 0.30, 0.25])
    for epochs, values, color in series:
        inset_ax.plot(epochs, values, color=color, linewidth=1.5)
        zoom_values.extend(values[zoom_start - 1 :])

    zoom_limit = None
    if layer_name == "LSTM-3" and metric_key in LSTM3_Y_UPPER_LIMITS:
        zoom_limit = LSTM3_Y_UPPER_LIMITS[metric_key]
        visible_zoom_values = [value for value in zoom_values if value <= zoom_limit]
        if visible_zoom_values:
            zoom_values = visible_zoom_values

    zoom_min = min(zoom_values)
    zoom_max = max(zoom_values)
    zoom_pad = max(0.5, (zoom_max - zoom_min) * 0.08)
    zoom_upper = zoom_max + zoom_pad
    if zoom_limit is not None:
        zoom_upper = min(zoom_limit, zoom_upper)
    inset_ax.set_xlim(zoom_start, max_epoch)
    inset_ax.set_ylim(max(0.0, zoom_min - zoom_pad), zoom_upper)
    inset_ax.locator_params(axis="x", nbins=4)
    inset_ax.locator_params(axis="y", nbins=4)
    inset_ax.tick_params(labelsize=8, length=2.5, pad=2)
    inset_ax.grid(True, which="major", axis="both", color="#9aa0a6", linewidth=0.55, alpha=0.26)
    inset_ax.grid(True, which="minor", axis="both", color="#9aa0a6", linewidth=0.35, alpha=0.12)
    inset_ax.minorticks_on()
    try:
        ax.indicate_inset_zoom(inset_ax, edgecolor="#7a7f85", linewidth=0.8, alpha=0.75)
    except AttributeError:
        pass

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_path.name}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt = get_pyplot()
    if plt is None:
        return

    all_data = {}
    for layer_idx in [1, 2, 3]:
        layer_dir = SELECTED_DATA_DIR / f"lstm-{layer_idx}"
        layer_name = f"LSTM-{layer_idx}"
        print(f"\n[{layer_name}]")
        layer_data = load_layer(layer_dir)
        if not layer_data:
            print(f"  WARN: {layer_dir} 找不到数据, 跳过")
            continue
        print(f"  loaded: {sorted(layer_data.keys())}")
        plot_curves_one_layer(
            layer_data,
            layer_name,
            "val_ppl",
            "Validation perplexity",
            FIGURES_DIR / f"lstm-{layer_idx}__val_ppl_curves.png",
            plt,
        )
        plot_curves_one_layer(
            layer_data,
            layer_name,
            "train_ppl",
            "Train perplexity",
            FIGURES_DIR / f"lstm-{layer_idx}__train_ppl_curves.png",
            plt,
        )
        bar_path = FIGURES_DIR / f"lstm-{layer_idx}__best_val_ppl_bar.png"
        if bar_path.exists():
            bar_path.unlink()
            print(f"  removed: {bar_path.name}")
        all_data[layer_idx] = layer_data

    if all_data:
        summary_path = FIGURES_DIR / "lstm_summary_3panel.png"
        if summary_path.exists():
            summary_path.unlink()
            print(f"\n[Summary 3-panel]\n  removed: {summary_path.name}")

    print(f"\n所有图片已保存到: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
