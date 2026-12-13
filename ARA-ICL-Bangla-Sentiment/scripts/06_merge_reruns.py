#!/usr/bin/env python3
"""Merge re-runs of truncated prompts ({model}_{strategy}_rerun.csv) into the original predictions.

Output: outputs/predictions_rerun/{model}_{strategy}.csv (original rows replaced by re-run rows where available).
Point the analysis at the merged files with:  ARA_ICL_PREDICTIONS=outputs/predictions_rerun python analysis/run_analysis.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ara_icl.config import MODEL_KEYS, REPO_ROOT, load_config  # noqa: E402


def main():
    cfg = load_config()
    src = cfg.path("predictions_dir"); out = REPO_ROOT / "outputs" / "predictions_rerun"; out.mkdir(exist_ok=True)
    for m in MODEL_KEYS:
        for s in cfg["strategies"]:
            base = pd.read_csv(src / f"{m}_{s}.csv", encoding="utf-8-sig").set_index("test_id")
            rr = src / f"{m}_{s}_rerun.csv"
            n = 0
            if rr.exists():
                new = pd.read_csv(rr, encoding="utf-8-sig").set_index("test_id")
                base.loc[new.index, new.columns] = new; n = len(new)
            base.reset_index().to_csv(out / f"{m}_{s}.csv", index=False, encoding="utf-8-sig")
            print(f"{m}_{s}: {n} rows replaced")


if __name__ == "__main__":
    main()
