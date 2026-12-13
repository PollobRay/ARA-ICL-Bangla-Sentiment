"""Stage 9: metrics (unparseable outputs count as errors), bootstrap CIs, McNemar + Holm."""
from __future__ import annotations

import numpy as np
from scipy import stats

LABELS = {"negative": 0, "positive": 1}


def encode(series) -> np.ndarray:
    """negative -> 0, positive -> 1, anything else (e.g. 'unknown') -> 2."""
    return np.array([LABELS.get(str(x).lower(), 2) for x in series], dtype=int)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"Accuracy": float(np.mean(y == p))}
    P, R, F = [], [], []
    for c in (0, 1):
        tp = np.sum((y == c) & (p == c)); pp = np.sum(p == c); tt = np.sum(y == c)
        pr = tp / pp if pp else 0.0
        rc = tp / tt if tt else 0.0
        P.append(pr); R.append(rc); F.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    sup = np.array([np.sum(y == 0), np.sum(y == 1)])
    out.update({"Macro P": float(np.mean(P)), "Macro R": float(np.mean(R)), "Macro F1": float(np.mean(F)),
                "Weighted F1": float(np.dot(F, sup) / sup.sum()),
                "Neg P": P[0], "Neg R": R[0], "Neg F1": F[0], "Pos P": P[1], "Pos R": R[1], "Pos F1": F[1],
                "Invalid": int(np.sum(p == 2)), "Correct": int(np.sum(y == p)), "N": int(len(y))})
    return out


def bootstrap(y: np.ndarray, p: np.ndarray, idx: np.ndarray):
    """Vectorised accuracy and macro-F1 over a (B x n) matrix of resample indices."""
    Y, Pm = y[idx], p[idx]
    acc = (Y == Pm).mean(1)
    F = []
    for c in (0, 1):
        tp = ((Y == c) & (Pm == c)).sum(1); pp = (Pm == c).sum(1); tt = (Y == c).sum(1)
        pr = np.divide(tp, pp, out=np.zeros(len(tp)), where=pp > 0)
        rc = np.divide(tp, tt, out=np.zeros(len(tp)), where=tt > 0)
        F.append(np.divide(2 * pr * rc, pr + rc, out=np.zeros(len(pr)), where=(pr + rc) > 0))
    return acc, (F[0] + F[1]) / 2


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray):
    b = int(np.sum(correct_a & ~correct_b)); c = int(np.sum(~correct_a & correct_b))
    return b, c, (stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def holm(pvals) -> np.ndarray:
    pvals = np.asarray(pvals, float); m = len(pvals); adj = np.empty(m); running = 0.0
    for rank, j in enumerate(np.argsort(pvals)):
        running = max(running, (m - rank) * pvals[j]); adj[j] = min(1.0, running)
    return adj
