
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import run_schedule_ablation as main_mod


main_mod.RUN_SETTINGS["seeds"] = [420, 4200]


if __name__ == "__main__":
    print("=" * 80)
    print("补跑实验: seed = [240, 2400] (seed=42 已有结果, 不重复跑)")
    print("=" * 80)
    main_mod.main()
