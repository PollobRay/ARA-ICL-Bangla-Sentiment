#!/usr/bin/env python3
"""Robustness analyses (paper Section 5.5 and Supplementary S21-S23). Needs J_prompt_lengths.csv.

L  Sensitivity of macro-F1 to how unparseable outputs are scored:
     abstain (paper default: error, counts against recall only), majority (mapped to 'positive'),
     worst-case (mapped to the wrong label).
M  Token-budget fallback evaluated on the FULL test set: when a prompt exceeds the 2,048-token
     limit, use the prediction of the next shorter prompt of the same model:
       ARA-ICL  -> Hybrid (k = 4, the same top-4 demonstrations) -> Zero-shot
       BM25 / MiniLM / BanglaBERT / Hybrid / Random -> Zero-shot
     Under greedy decoding the fallback prompt is identical to the one already run, so its stored
     prediction is what a token-budgeted system would have produced (no new inference needed).
N  Calibration of c(q) restricted to items whose ARA-ICL prompt was not truncated.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ara_icl.config import MODEL_DISPLAY, MODEL_KEYS, STRATEGY_DISPLAY, load_config, load_pickle, prediction_path  # noqa: E402
from ara_icl.evaluation import bootstrap, encode, holm, mcnemar_exact, metrics  # noqa: E402

OUT = ROOT / "outputs" / "analysis"


def main():
    cfg = load_config(); S = cfg["strategies"]
    lens = pd.read_csv(OUT / "J_prompt_lengths.csv")
    rng = np.random.default_rng(cfg["seed"]); IDX = rng.integers(0, 2140, size=(2000, 2140))
    conf = np.array([v["confidence"] for k, v in sorted(load_pickle(ROOT / "outputs/retrieval/adaptive_examples.pkl").items())])
    L, M, N, MS = [], [], [], []
    for m in MODEL_KEYS:
        P = {s: encode(pd.read_csv(prediction_path(cfg, m, s), encoding="utf-8-sig").sort_values("test_id").prediction) for s in S}
        y = encode(pd.read_csv(prediction_path(cfg, m, "zero"), encoding="utf-8-sig").sort_values("test_id").ground_truth)
        T = {s: lens[(lens.model == m) & (lens.strategy == s)].sort_values("test_id").truncated.to_numpy() for s in S}
        # ---- L: invalid-output scoring
        for s in S:
            p = P[s]; inv = p == 2
            row = {"Model": MODEL_DISPLAY[m], "Strategy": STRATEGY_DISPLAY[s], "Invalid": int(inv.sum()),
                   "Accuracy": metrics(y, p)["Accuracy"], "Macro F1 (abstain)": metrics(y, p)["Macro F1"]}
            pm = p.copy(); pm[inv] = 1
            pw = p.copy(); pw[inv] = 1 - y[inv]
            row["Macro F1 (majority)"] = metrics(y, pm)["Macro F1"]
            row["Macro F1 (worst-case)"] = metrics(y, pw)["Macro F1"]
            L.append(row)
        # ---- M: token-budget fallback on the full test set
        F = {}
        for s in S:
            p = P[s].copy()
            if s == "ara_icl":
                use_h = T["ara_icl"] & ~T["hybrid"]
                p[use_h] = P["hybrid"][use_h]
                rest = T["ara_icl"] & T["hybrid"]
                p[rest] = P["zero"][rest]
            elif s != "zero":
                p[T[s]] = P["zero"][T[s]]
            F[s] = p
            r = metrics(y, p); a, f = bootstrap(y, p, IDX)
            M.append({"Model": MODEL_DISPLAY[m], "Strategy": STRATEGY_DISPLAY[s], "Fallback items": int(T[s].sum()),
                      "Accuracy": r["Accuracy"], "Acc CI low": np.percentile(a, 2.5), "Acc CI high": np.percentile(a, 97.5),
                      "Macro F1": r["Macro F1"], "F1 CI low": np.percentile(f, 2.5), "F1 CI high": np.percentile(f, 97.5),
                      "Neg R": r["Neg R"], "Invalid": r["Invalid"]})
        tmp = []
        for a_, b_ in combinations(S, 2):
            b, c, pv = mcnemar_exact(F[a_] == y, F[b_] == y)
            tmp.append({"Model": MODEL_DISPLAY[m], "A": STRATEGY_DISPLAY[a_], "B": STRATEGY_DISPLAY[b_], "A only": b, "B only": c, "McNemar p": pv})
        for t_, h in zip(tmp, holm([t_["McNemar p"] for t_ in tmp])):
            t_["Holm p"] = h
        MS += tmp
        # ---- N: calibration on untruncated ARA-ICL items
        keep = ~T["ara_icl"]; corr = (P["ara_icl"] == y).astype(int)
        H = load_pickle(ROOT / "outputs/retrieval/hybrid_top20.pkl")
        ytr = encode(pd.read_csv(ROOT / "data/processed/train_clean.csv", encoding="utf-8-sig").label)
        agree8 = np.array([max(np.mean([ytr[x["train_id"]] for x in H[q][:8]]), 1 - np.mean([ytr[x["train_id"]] for x in H[q][:8]])) for q in range(2140)])
        for nm, sig in (("c(q)", conf), ("Label agreement top-8", agree8)):
            N.append({"Model": MODEL_DISPLAY[m], "Signal": nm, "AUROC (all)": roc_auc_score(corr, sig),
                      "AUROC (untruncated)": roc_auc_score(corr[keep], sig[keep]), "n untruncated": int(keep.sum())})
    pd.DataFrame(L).to_csv(OUT / "L_invalid_scoring_sensitivity.csv", index=False)
    pd.DataFrame(M).to_csv(OUT / "M_token_budget_fallback.csv", index=False)
    pd.DataFrame(MS).to_csv(OUT / "M_fallback_significance.csv", index=False)
    pd.DataFrame(N).to_csv(OUT / "N_calibration_untruncated.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 100):
        for nm, d in (("L", L), ("M", M), ("N", N)):
            print("=====", nm); print(pd.DataFrame(d).round(4).to_string())


if __name__ == "__main__":
    main()
