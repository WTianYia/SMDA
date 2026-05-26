"""
PTB / LSTM 实验的结果汇总与画图。

与 exp1/2/3 的 analyze_results 结构一致, 但指标改为 perplexity (越低越好):

    best_val_ppl   : 训练过程中最低的 val PPL
    final_val_ppl  : 最后一个 epoch 的 val PPL
    test_ppl_at_best: best val 时同步评估的 test PPL
    test_ppl_final : 最后 epoch 的 test PPL
"""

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
ANALYSIS_MODE = "both"     # "summary" / "plot_selected" / "both"

RESULTS_DIR = PROJECT_ROOT / "results"
SELECTED_DATA_DIR = ANALYSIS_DIR / "selected_data"
FIGURES_DIR = ANALYSIS_DIR / "figures"
SUMMARY_CSV = ANALYSIS_DIR / "summary.csv"

ALGORITHM_COLORS = {
    "AdamW": "#1f77b4",
    "DMAdam": "#ff7f0e",
    "MADGRAD": "#2ca02c",
    "SGDM": "#d62728",
    "SMDA": "#9467bd",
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
    recursive=False (plot_selected 用): 只读顶层, 让 selected_data/lstm-1/2/3/ 子目录被忽略
    """
    runs = []
    iterator = data_dir.rglob("*.json") if recursive else data_dir.glob("*.json")
    for path in sorted(iterator):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        val_ppl = data.get("val_ppl", [])
        if not val_ppl:
            continue
        best_val_ppl = data.get("best_val_ppl", min(val_ppl))
        best_epoch = data.get("best_epoch", val_ppl.index(min(val_ppl)) + 1)
        experiment = data.get("experiment", path.parent.name)
        signature = config_signature(data.get("config"))
        runs.append({
            "file": str(path.relative_to(PROJECT_ROOT)),
            "experiment": experiment,
            "config_signature": signature,
            "group": f"{experiment} | {signature}" if signature else experiment,
            "seed": data.get("seed", ""),
            "epochs": len(val_ppl),
            "best_val_ppl": best_val_ppl,
            "best_epoch": best_epoch,
            "final_val_ppl": data.get("final_val_ppl", val_ppl[-1]),
            "test_ppl_at_best": data.get("test_ppl_at_best", float("nan")),
            "test_ppl_final": data.get("test_ppl_final", float("nan")),
            "training_time_min": data.get("training_time", 0) / 60,
            "raw": data,
        })
    return runs


def pstdev(values):
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))


def plot_ppl_curves(plt, runs, metric_key, ylabel, output_name):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    max_epoch = max(len(run["raw"][metric_key]) for run in runs)
    visible_values = []
    series = []
    for run in runs:
        data = run["raw"]
        label = str(run["experiment"])
        values = [float(value) for value in data[metric_key]]
        epochs = range(1, len(values) + 1)
        visible_values.extend(values)
        line = ax.plot(epochs, values, label=label, color=ALGORITHM_COLORS.get(label), linewidth=2.0)[0]
        series.append((epochs, values, line.get_color()))

    y_min = min(visible_values)
    y_max = max(visible_values)
    y_pad = max(1.0, (y_max - y_min) * 0.05)
    ax.set_xlim(1, max_epoch)
    ax.set_ylim(max(0.0, y_min - y_pad), y_max + y_pad)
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

    zoom_min = min(zoom_values)
    zoom_max = max(zoom_values)
    zoom_pad = max(0.5, (zoom_max - zoom_min) * 0.08)
    inset_ax.set_xlim(zoom_start, max_epoch)
    inset_ax.set_ylim(max(0.0, zoom_min - zoom_pad), zoom_max + zoom_pad)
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
    print("file,experiment,config_signature,seed,epochs,best_val_ppl,best_epoch,final_val_ppl,test_ppl_at_best,test_ppl_final,training_time_min")
    for row in sorted(runs, key=lambda item: (str(item["experiment"]), seed_sort_key(item["seed"]))):
        print(
            f"{row['file']},{row['experiment']},\"{row['config_signature']}\",{row['seed']},"
            f"{row['epochs']},{row['best_val_ppl']:.4f},{row['best_epoch']},"
            f"{row['final_val_ppl']:.4f},{row['test_ppl_at_best']:.4f},{row['test_ppl_final']:.4f},"
            f"{row['training_time_min']:.1f}"
        )

    grouped = defaultdict(list)
    for row in runs:
        grouped[row["group"]].append(row)

    summary_rows = []
    print()
    print("Aggregated by experiment/config")
    print("experiment_config,n,seeds,best_val_ppl_mean,best_val_ppl_std,final_val_ppl_mean,final_val_ppl_std,test_ppl_at_best_mean,test_ppl_at_best_std")
    for group_name in sorted(grouped):
        rows = sorted(grouped[group_name], key=lambda item: seed_sort_key(item["seed"]))
        best = [float(row["best_val_ppl"]) for row in rows]
        final = [float(row["final_val_ppl"]) for row in rows]
        test_best = [float(row["test_ppl_at_best"]) for row in rows]
        seeds = ", ".join(str(row["seed"]) for row in rows)
        summary_row = {
            "experiment_config": group_name,
            "n": len(rows),
            "seeds": seeds,
            "best_val_ppl_mean": sum(best) / len(best),
            "best_val_ppl_std": pstdev(best),
            "final_val_ppl_mean": sum(final) / len(final),
            "final_val_ppl_std": pstdev(final),
            "test_ppl_at_best_mean": sum(test_best) / len(test_best),
            "test_ppl_at_best_std": pstdev(test_best),
        }
        summary_rows.append(summary_row)
        print(
            f"\"{group_name}\",{summary_row['n']},\"{seeds}\","
            f"{summary_row['best_val_ppl_mean']:.4f},{summary_row['best_val_ppl_std']:.4f},"
            f"{summary_row['final_val_ppl_mean']:.4f},{summary_row['final_val_ppl_std']:.4f},"
            f"{summary_row['test_ppl_at_best_mean']:.4f},{summary_row['test_ppl_at_best_std']:.4f}"
        )

    with SUMMARY_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment_config",
                "n",
                "seeds",
                "best_val_ppl_mean",
                "best_val_ppl_std",
                "final_val_ppl_mean",
                "final_val_ppl_std",
                "test_ppl_at_best_mean",
                "test_ppl_at_best_std",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSummary CSV saved to: {SUMMARY_CSV}")


def plot_selected_results():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    obsolete_paths = [
        FIGURES_DIR / "selected_val_ppl_curves.png",
        FIGURES_DIR / "selected_train_ppl_curves.png",
        FIGURES_DIR / "selected_best_ppl_bar.png",
    ]
    for path in obsolete_paths:
        if path.exists():
            path.unlink()
            print(f"Removed obsolete figure: {path}")

    print("Selected top-level PPL figures skipped; use plot_three_lstm.py for LSTM-1/2/3 comparisons.")


def main():
    if ANALYSIS_MODE in {"summary", "both"}:
        summarize_results()
    if ANALYSIS_MODE in {"plot_selected", "both"}:
        plot_selected_results()


if __name__ == "__main__":
    main()
