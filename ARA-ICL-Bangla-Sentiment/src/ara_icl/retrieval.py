"""Stages 2-5: BM25, MiniLM and BanglaBERT retrieval, and min-max hybrid fusion (Eqs. 1-3).

Every retriever returns, for each test id, a list of the top-n training items as
``[{"train_id": int, "score": float}, ...]`` sorted by decreasing score.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- BM25 (Eq. 1)
def tokenize(text: str) -> list[str]:
    return str(text).split()


def build_bm25(train_df: pd.DataFrame, k1: float = 1.5, b: float = 0.75):
    from rank_bm25 import BM25Okapi
    corpus = train_df["text"].apply(tokenize).tolist()
    return BM25Okapi(corpus, k1=k1, b=b), corpus


def bm25_retrieve_all(bm25, train_df: pd.DataFrame, test_df: pd.DataFrame, top_n: int = 20) -> dict:
    ids = train_df["id"].to_numpy()
    out = {}
    for test_id, text in zip(test_df["id"], test_df["text"]):
        scores = bm25.get_scores(tokenize(text))
        # Deterministic tie-breaking (higher score first, then lower training id). The original run used
        # np.argsort(scores)[::-1], whose order among tied scores depends on the NumPy build.
        top = np.argsort(-scores, kind="stable")[:top_n]
        out[int(test_id)] = [{"train_id": int(ids[i]), "score": float(scores[i])} for i in top]
    return out


# ----------------------------------------------------------------------------- dense encoders
def encode_minilm(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True).astype("float32")


def encode_banglabert(texts: list[str], model_name: str, batch_size: int = 32, max_length: int = 256) -> np.ndarray:
    """L2-normalised [CLS] embeddings."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    chunks = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="BanglaBERT"):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(device)
            cls = model(**enc).last_hidden_state[:, 0, :]
            chunks.append(torch.nn.functional.normalize(cls, p=2, dim=1).cpu().numpy())
    return np.vstack(chunks).astype("float32")


def dense_retrieve_all(train_emb: np.ndarray, test_emb: np.ndarray, train_df: pd.DataFrame,
                       test_df: pd.DataFrame, top_n: int = 20) -> dict:
    """Exact inner-product search (= cosine for L2-normalised vectors, Eq. 2).

    Uses FAISS IndexFlatIP when available (as in the original runs), otherwise NumPy.
    """
    ids = train_df["id"].to_numpy()
    try:
        import faiss
        index = faiss.IndexFlatIP(train_emb.shape[1])
        index.add(train_emb)
        scores, idx = index.search(test_emb, top_n)
    except ImportError:
        sims = test_emb @ train_emb.T
        idx = np.argsort(-sims, axis=1, kind="stable")[:, :top_n]
        scores = np.take_along_axis(sims, idx, axis=1)
    return {int(t): [{"train_id": int(ids[j]), "score": float(s)} for s, j in zip(scores[r], idx[r])]
            for r, t in enumerate(test_df["id"])}


# ----------------------------------------------------------------------------- hybrid fusion (Eq. 3)
def minmax(results: list[dict]) -> list[dict]:
    scores = [x["score"] for x in results]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [{**x, "score": 1.0} for x in results]
    return [{**x, "score": (x["score"] - lo) / (hi - lo)} for x in results]


def hybrid_fuse(per_retriever: dict[str, dict], weights: dict[str, float], top_n: int = 20) -> dict:
    """Average of min-max normalised top-n scores; a document absent from a list contributes 0."""
    names = list(per_retriever)
    out = {}
    for test_id in per_retriever[names[0]]:
        agg = defaultdict(float)
        for name in names:
            for item in minmax(per_retriever[name][test_id]):
                agg[item["train_id"]] += weights[name] * item["score"]
        ranked = sorted(agg.items(), key=lambda t: t[1], reverse=True)[:top_n]
        out[test_id] = [{"train_id": int(tid), "score": float(s)} for tid, s in ranked]
    return out
