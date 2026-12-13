#!/usr/bin/env python3
"""Effect of the 2,048-token input limit (paper Section 5.5, Table 9).

Needs outputs/analysis/J_prompt_lengths.csv (python analysis/prompt_lengths.py).
Outputs (outputs/analysis/):
  J_truncation_summary.csv          truncated prompts, invalid outputs and accuracy per model x strategy
  K_results_untruncated.csv         all strategies re-scored on the items that fit for EVERY strategy of a model
  K_untruncated_significance.csv    McNemar (Holm within model) on that subset
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ara_icl.config import MODEL_DISPLAY, MODEL_KEYS, STRATEGY_DISPLAY, load_config, prediction_path  # noqa: E402
from ara_icl.evaluation import bootstrap, encode, holm, mcnemar_exact, metrics  # noqa: E402

OUT = ROOT / "outputs" / "analysis"


def main():
    cfg = load_config(); strategies = cfg["strategies"]
    lens = pd.read_csv(OUT / "J_prompt_lengths.csv")
    rng = np.random.default_rng(cfg["seed"])
    summ, res, sig = [], [], []
    for m in MODEL_KEYS:
        P = {s: pd.read_csv(prediction_path(cfg, m, s), encoding="utf-8-sig").sort_values("test_id").reset_index(drop=True)
             for s in strategies}
        y = encode(P["zero"].ground_truth)
        T = {s: lens[(lens.model == m) & (lens.strategy == s)].sort_values("test_id").truncated.to_numpy() for s in strategies}
        for s in strategies:
            p = encode(P[s].prediction); t = T[s]; c = p == y
            L = lens[(lens.model == m) & (lens.strategy == s)].n_tokens
            summ.append({"Model": MODEL_DISPLAY[m], "Strategy": STRATEGY_DISPLAY[s], "Truncated": int(t.sum()),
                         "Truncated %": 100 * t.mean(), "Max tokens": int(L.max()), "Mean tokens": L.mean(),
                         "Invalid (all)": int((p == 2).sum()), "Invalid among truncated": int((p == 2)[t].sum()),
                         "Accuracy on truncated": c[t].mean() if t.any() else np.nan,
                         "Accuracy on non-truncated": c[~t].mean()})
        keep = ~np.any(np.vstack([T[s] for s in strategies]), axis=0)
        idx = rng.integers(0, keep.sum(), size=(2000, keep.sum()))
        C = {}
        for s in strategies:
            p = encode(P[s].prediction)[keep]; yk = y[keep]; C[s] = p == yk
            r = metrics(yk, p); a, f = bootstrap(yk, p, idx)
            res.append({"Model": MODEL_DISPLAY[m], "Strategy": STRATEGY_DISPLAY[s], "n": int(keep.sum()),
                        "Accuracy": r["Accuracy"], "Acc CI low": np.percentile(a, 2.5), "Acc CI high": np.percentile(a, 97.5),
                        "Macro F1": r["Macro F1"], "F1 CI low": np.percentile(f, 2.5), "F1 CI high": np.percentile(f, 97.5),
                        "Neg R": r["Neg R"], "Invalid": r["Invalid"]})
        tmp = []
        for a_, b_ in combinations(strategies, 2):
            b, c, pv = mcnemar_exact(C[a_], C[b_])
            tmp.append({"Model": MODEL_DISPLAY[m], "A": STRATEGY_DISPLAY[a_], "B": STRATEGY_DISPLAY[b_],
                        "A only": b, "B only": c, "McNemar p": pv})
        for t_, h in zip(tmp, holm([t_["McNemar p"] for t_ in tmp])):
            t_["Holm p"] = h
        sig += tmp
    pd.DataFrame(summ).to_csv(OUT / "J_truncation_summary.csv", index=False)
    pd.DataFrame(res).to_csv(OUT / "K_results_untruncated.csv", index=False)
    pd.DataFrame(sig).to_csv(OUT / "K_untruncated_significance.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(pd.DataFrame(summ).round(4).to_string()); print(pd.DataFrame(res).round(4).to_string())


if __name__ == "__main__":
    main()
