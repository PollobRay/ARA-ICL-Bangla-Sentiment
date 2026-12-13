#!/usr/bin/env python3
"""Stage 9 - main results table (paper Table 4): metrics with 95% bootstrap CIs for all
model x strategy prediction files, and per-class metrics / confusion matrices.

Unparseable outputs ('unknown') are counted as errors in every metric.

Output: outputs/analysis/main_results.csv, confusion_matrices.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ara_icl.config import MODEL_DISPLAY, MODEL_KEYS, STRATEGY_DISPLAY, load_config, prediction_path  # noqa: E402
from ara_icl.evaluation import bootstrap, encode, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg.path("analysis_dir")
    rng = np.random.default_rng(cfg["seed"])
    rows, cms, idx = [], [], None
    for m in MODEL_KEYS:
        for s in cfg["strategies"]:
            f = prediction_path(cfg, m, s)
            if not f.exists():
                print("missing", f); continue
            d = pd.read_csv(f, encoding="utf-8-sig").sort_values("test_id")
            y, p = encode(d.ground_truth), encode(d.prediction)
            if idx is None:
                idx = rng.integers(0, len(y), size=(args.n_boot, len(y)))
            r = metrics(y, p); a, f1 = bootstrap(y, p, idx)
            r.update({"Model": MODEL_DISPLAY[m], "Strategy": STRATEGY_DISPLAY[s],
                      "Acc CI low": np.percentile(a, 2.5), "Acc CI high": np.percentile(a, 97.5),
                      "F1 CI low": np.percentile(f1, 2.5), "F1 CI high": np.percentile(f1, 97.5),
                      "Mean time (s)": d.inference_time.mean()})
            rows.append(r)
            for t, tn in ((0, "Negative"), (1, "Positive")):
                cms.append({"Model": MODEL_DISPLAY[m], "Strategy": STRATEGY_DISPLAY[s], "True": tn,
                            "Pred Negative": int(((y == t) & (p == 0)).sum()),
                            "Pred Positive": int(((y == t) & (p == 1)).sum()),
                            "Invalid": int(((y == t) & (p == 2)).sum())})
    res = pd.DataFrame(rows)
    first = ["Model", "Strategy", "Accuracy", "Acc CI low", "Acc CI high", "Macro P", "Macro R", "Macro F1",
             "F1 CI low", "F1 CI high", "Weighted F1", "Invalid"]
    res = res[first + [c for c in res.columns if c not in first]]
    res.to_csv(out / "main_results.csv", index=False)
    pd.DataFrame(cms).to_csv(out / "confusion_matrices.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print((res[first].set_index(["Model", "Strategy"]) * 1).round(4))


if __name__ == "__main__":
    main()
