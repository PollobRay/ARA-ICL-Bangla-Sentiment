"""Stage 6: ARA-ICL confidence-gated demonstration budget (Eqs. 4-5)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_confidence(scores, w: dict) -> float:
    """c(q) = 0.4*s1 + 0.3*mean(s1..s5) + 0.2*(s1-s2) + 0.1*Var(s1..s20) on hybrid scores."""
    s = np.asarray(scores, dtype=float)
    if len(s) == 0:
        return 0.0
    margin = s[0] - s[1] if len(s) > 1 else s[0]
    return float(w["top1"] * s[0] + w["top5_mean"] * s[:5].mean() + w["margin"] * margin + w["variance"] * s.var())


def choose_k(confidence: float, schedule: list[dict], k_default: int) -> int:
    """Non-increasing step function: higher confidence -> fewer demonstrations."""
    for rule in sorted(schedule, key=lambda r: -r["threshold"]):
        if confidence >= rule["threshold"]:
            return int(rule["k"])
    return int(k_default)


def select_adaptive_examples(hybrid: dict, train_df: pd.DataFrame, cfg_adaptive: dict) -> dict:
    """For each query: confidence, chosen k, and the top-k hybrid demonstrations (identical texts removed)."""
    lookup = train_df.set_index("id")
    out = {}
    for test_id, docs in hybrid.items():
        conf = compute_confidence([d["score"] for d in docs], cfg_adaptive["confidence_weights"])
        k = choose_k(conf, cfg_adaptive["k_schedule"], cfg_adaptive["k_default"])
        if cfg_adaptive.get("dedup_identical_texts", True):
            seen, kept = set(), []
            for d in docs:
                text = lookup.loc[d["train_id"], "text"]
                if text not in seen:
                    kept.append(d); seen.add(text)
            docs = kept
        examples = [{"train_id": int(d["train_id"]), "label": lookup.loc[d["train_id"], "label"],
                     "score": float(d["score"]), "text": lookup.loc[d["train_id"], "text"]} for d in docs[:k]]
        out[test_id] = {"confidence": conf, "chosen_k": k, "examples": examples}
    return out
