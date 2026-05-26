import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def find_project_root():
    candidates = [
        Path.cwd(),
        Path(__file__).parent.parent,
        Path(__file__).resolve().parent.parent,
    ]
    for candidate in candidates:
        if (candidate / "results").exists() and (candidate / "training").exists():
            return candidate
    return Path(__file__).parent.parent


PROJECT_ROOT = find_project_root()
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

# =========================
# PyCharm 直接运行时改这里
# =========================
# 可选：
# 1. "summary"：汇总 results/ 下所有训练 JSON
# 2. "plot_selected"：读取 selected_data/ 中筛选好的 JSON 并生成图片
# 3. "both"：先汇总，再画 selected_data/ 中的图
ANALYSIS_MODE = "both"   # "summary" / "plot_selected" / "both"

RESULTS_DIR = PROJECT_ROOT / "results"
SELECTED_DATA_DIR = ANALYSIS_DIR / "selected_data"
FIGURES_DIR = ANALYSIS_DIR / "figures"
SUMMARY_CSV = ANALYSIS_DIR / "summary.csv"

ALGORITHM_COLORS = {
    "Original_DA": "#1f77b4",
    "SMDA_const": "#ff7f0e",
    "SMDA_decay": "#2ca02c",
    "SMDA_exp_decay": "#d62728",
    "SMDA_sqrt_decay": "#9467bd",
}


def get_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:
        print(f"Skip figure generation because matplotlib is unavailable: {exc}")
        return None


def seed_sort_key(seed):
    try:
        return (0, int(seed))
    except (TypeError, ValueError):
        return (1, str(seed))


def config_signature(config):
    if not isinstance(config, dict):
        return ""
    keys = [key for key in sorted(config) if key not in {"class", "milestones"}]
    parts = []
    for key in keys:
        value = config[key]
        if isinstance(value, float):
            rendered = f"{value:g}"
        elif isinstance(value, list):
            rendered = "-".join(str(item) for item in value)
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    return ";".join(parts)


def read_json_runs(data_dir, recursive=True):
    """读 data_dir 下所有 *.json。
    recursive=True (默认, summary 用): 递归扫所有子目录, 如 results/<algo>/*.json
    recursive=False (plot_selected 用): 只读顶层, 让 selected_data/ 下的子目录被忽略
    """
    runs = []
    iterator = data_dir.rglob("*.json") if recursive else data_dir.glob("*.json")
    for path in sorted(iterator):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        test_acc = data.get("test_acc", [])
        if not test_acc:
            continue
        best_acc = max(test_acc)
        best_epoch = test_acc.index(best_acc) + 1
        experiment = data.get("experiment", path.parent.name)
        signature = config_signature(data.get("config"))
        runs.append(
            {
                "file": str(path.relative_to(PROJECT_ROOT)),
                "experiment": experiment,
                "config_signature": signature,
                "group": f"{experiment} | {signature}" if signature else experiment,
                "seed": data.get("seed", ""),
                "epochs": len(test_acc),
                "best_acc": data.get("best_acc", best_acc),
                "best_epoch": data.get("best_epoch", best_epoch),
                "final_acc": data.get("final_acc", test_acc[-1]),
                "training_time_min": data.get("training_time", 0) / 60,
                "raw": data,
            }
        )
    return runs


def pstdev(values):
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    idx = (len(ordered) - 1) * q
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return ordered[int(idx)]
    weight = idx - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def standard_error(values):
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    sample_var = sum((value - mean) ** 2 for value in values) / (n - 1)
    return math.sqrt(sample_var) / math.sqrt(n)


def plot_accuracy_curves(plt, runs, metric_key, ylabel, output_name):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    grouped_runs = defaultdict(list)
    for run in runs:
        values = run["raw"].get(metric_key, [])
        if values:
            grouped_runs[str(run["experiment"])].append(run)

    ordered_labels = [label for label in ALGORITHM_COLORS if label in grouped_runs]
    ordered_labels.extend(sorted(label for label in grouped_runs if label not in ALGORITHM_COLORS))
    max_epoch = max(
        min(len(run["raw"][metric_key]) for run in grouped_runs[label])
        for label in ordered_labels
    )
    visible_values = []
    series = []
    for label in ordered_labels:
        rows = grouped_runs[label]
        common_len = min(len(run["raw"][metric_key]) for run in rows)
        epochs = list(range(1, common_len + 1))
        mean_values = []
        std_values = []
        for idx in range(common_len):
            epoch_values = [float(run["raw"][metric_key][idx]) for run in rows]
            mean = sum(epoch_values) / len(epoch_values)
            std = pstdev(epoch_values)
            mean_values.append(mean)
            std_values.append(std)
            visible_values.extend(epoch_values)

        color = ALGORITHM_COLORS.get(label)
        if color is None:
            line = ax.plot(epochs, mean_values, label=label, linewidth=2.0)[0]
            color = line.get_color()
        else:
            ax.plot(epochs, mean_values, label=label, color=color, linewidth=2.0)
        lower = [mean - std for mean, std in zip(mean_values, std_values)]
        upper = [mean + std for mean, std in zip(mean_values, std_values)]
        ax.fill_between(epochs, lower, upper, color=color, alpha=0.24, linewidth=0)
        series.append((epochs, mean_values, lower, upper, color))

    y_floor = math.floor((percentile(visible_values, 0.03) - 2.0) / 5.0) * 5.0
    y_ceil = math.ceil((max(visible_values) + 1.0) / 2.0) * 2.0
    ax.set_xlim(1, max_epoch)
    ax.set_ylim(max(0.0, y_floor), y_ceil)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.grid(True, which="major", axis="both", color="#9aa0a6", linewidth=0.7, alpha=0.28)
    ax.grid(True, which="minor", axis="both", color="#9aa0a6", linewidth=0.45, alpha=0.12)
    ax.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.9, edgecolor="#d0d0d0")

    zoom_start = max(1, int(max_epoch * 0.85))
    zoom_values = []
    inset_ax = ax.inset_axes([0.68, 0.10, 0.30, 0.25])
    for epochs, values, lower, upper, color in series:
        inset_ax.plot(epochs, values, color=color, linewidth=1.5)
        inset_ax.fill_between(epochs, lower, upper, color=color, alpha=0.24, linewidth=0)
        zoom_values.extend(lower[zoom_start - 1 :])
        zoom_values.extend(upper[zoom_start - 1 :])

    zoom_min = min(zoom_values)
    zoom_max = max(zoom_values)
    zoom_pad = max(0.35, (zoom_max - zoom_min) * 0.08)
    inset_ax.set_xlim(zoom_start, max_epoch)
    inset_ax.set_ylim(max(0.0, zoom_min - zoom_pad), min(100.5, zoom_max + zoom_pad))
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

    output_path = FIGURES_DIR / output_name
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def summarize_results():
    runs = read_json_runs(RESULTS_DIR)
    if not runs:
        print(f"No JSON runs found in: {RESULTS_DIR}")
        return

    print("Complete JSON runs")
    print("file,experiment,config_signature,seed,epochs,best_acc,best_epoch,final_acc,training_time_min")
    for row in sorted(runs, key=lambda item: (str(item["experiment"]), seed_sort_key(item["seed"]))):
        print(
            f"{row['file']},{row['experiment']},\"{row['config_signature']}\",{row['seed']},"
            f"{row['epochs']},{row['best_acc']:.4f},{row['best_epoch']},"
            f"{row['final_acc']:.4f},{row['training_time_min']:.1f}"
        )

    grouped = defaultdict(list)
    for row in runs:
        grouped[row["group"]].append(row)

    summary_rows = []
    print()
    print("Aggregated by experiment/config")
    print("experiment_config,n,seeds,best_mean,best_std,final_mean,final_std")
    for group_name in sorted(grouped):
        rows = sorted(grouped[group_name], key=lambda item: seed_sort_key(item["seed"]))
        best = [float(row["best_acc"]) for row in rows]
        final = [float(row["final_acc"]) for row in rows]
        seeds = ", ".join(str(row["seed"]) for row in rows)
        summary_row = {
            "experiment_config": group_name,
            "n": len(rows),
            "seeds": seeds,
            "best_mean": sum(best) / len(best),
            "best_std": pstdev(best),
            "final_mean": sum(final) / len(final),
            "final_std": pstdev(final),
        }
        summary_rows.append(summary_row)
        print(
            f"\"{group_name}\",{summary_row['n']},\"{seeds}\","
            f"{summary_row['best_mean']:.4f},{summary_row['best_std']:.4f},"
            f"{summary_row['final_mean']:.4f},{summary_row['final_std']:.4f}"
        )

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment_config",
                "n",
                "seeds",
                "best_mean",
                "best_std",
                "final_mean",
                "final_std",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSummary CSV saved to: {SUMMARY_CSV}")


def plot_selected_results():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    runs = read_json_runs(RESULTS_DIR, recursive=True)
    if not runs:
        print(f"No JSON runs found in: {RESULTS_DIR}")
        return
    plt = get_pyplot()
    if plt is None:
        return

    test_curve_path = plot_accuracy_curves(
        plt,
        runs,
        metric_key="test_acc",
        ylabel="Test accuracy (%)",
        output_name="selected_test_accuracy_curves.png",
    )
    train_curve_path = plot_accuracy_curves(
        plt,
        runs,
        metric_key="train_acc",
        ylabel="Train accuracy (%)",
        output_name="selected_train_accuracy_curves.png",
    )

    bar_path = FIGURES_DIR / "selected_best_accuracy_bar.png"
    if bar_path.exists():
        bar_path.unlink()

    print(f"Test curve figure saved to: {test_curve_path}")
    print(f"Train curve figure saved to: {train_curve_path}")
    print(f"Bar chart skipped: {bar_path}")


def main():
    if ANALYSIS_MODE in {"summary", "both"}:
        summarize_results()
    if ANALYSIS_MODE in {"plot_selected", "both"}:
        plot_selected_results()


if __name__ == "__main__":
    main()
