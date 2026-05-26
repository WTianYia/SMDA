"""
补跑 seed=240 和 seed=2400 (与 seed=42 同 5 个变体), 用于 3 seed 复核。

新结果自动写到 results/<变体>/ 下与 seed=42 的旧文件并存, 互不覆盖
(每个 .json 文件名里都带 seed-<seed>)。

跑完后用 analysis/analyze_results.py (ANALYSIS_MODE="summary") 即可按
(experiment + config) 自动聚合 3 个 seed 计算 mean ± std。

预计 5 变体 × 2 seed × ~25 min ≈ 4.2 小时云端单卡。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import run_schedule_ablation as main_mod  # noqa: E402

# 只覆盖 seeds, 其余 RUN_SETTINGS (epochs/batch_size/data_dir/results_dir 等) 保持
main_mod.RUN_SETTINGS["seeds"] = [420, 4200]


if __name__ == "__main__":
    print("=" * 80)
    print("补跑实验: seed = [240, 2400] (seed=42 已有结果, 不重复跑)")
    print("=" * 80)
    main_mod.main()
