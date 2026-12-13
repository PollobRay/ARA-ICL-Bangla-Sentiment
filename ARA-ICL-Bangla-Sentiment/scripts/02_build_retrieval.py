#!/usr/bin/env python3
"""Stages 2-6 - retrieval candidates and ARA-ICL example selection.

  bm25       : BM25Okapi over whitespace tokens                -> outputs/retrieval/bm25_top20.pkl
  minilm     : multilingual MiniLM, cosine (FAISS IndexFlatIP) -> outputs/retrieval/minilm_top20.pkl
  banglabert : BanglaBERT [CLS], cosine (FAISS IndexFlatIP)    -> outputs/retrieval/banglabert_top20.pkl
  hybrid     : min-max fusion of the three lists (Eq. 3)       -> outputs/retrieval/hybrid_top20.pkl
  adaptive   : ARA-ICL confidence, k and examples (Eqs. 4-5)   -> outputs/retrieval/adaptive_examples.pkl

Sentence embeddings are cached in outputs/embeddings/*.npy; pass --encode to recompute them
(needs the encoder models, a GPU is recommended for BanglaBERT).

Example:  python scripts/02_build_retrieval.py --steps all
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ara_icl import retrieval as R  # noqa: E402
from ara_icl.adaptive import select_adaptive_examples  # noqa: E402
from ara_icl.config import load_config, load_pickle, save_pickle, set_seed  # noqa: E402

STEPS = ["bm25", "minilm", "banglabert", "hybrid", "adaptive"]


def embeddings(cfg, name, train_df, test_df, recompute):
    d = cfg.path("embeddings_dir")
    ftr, fte = d / f"{name}_train.npy", d / f"{name}_test.npy"
    if recompute or not (ftr.exists() and fte.exists()):
        enc = R.encode_minilm if name == "minilm" else R.encode_banglabert
        model = cfg["retrieval"]["encoders"][name]
        np.save(ftr, enc(train_df["text"].tolist(), model))
        np.save(fte, enc(test_df["text"].tolist(), model))
    return np.load(ftr), np.load(fte)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["all"], choices=STEPS + ["all"])
    ap.add_argument("--encode", action="store_true", help="recompute sentence embeddings")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    steps = STEPS if "all" in args.steps else args.steps
    cfg = load_config(args.config); set_seed(cfg["seed"])
    proc, rdir, n = cfg.path("processed_dir"), cfg.path("retrieval_dir"), cfg["retrieval"]["top_n"]
    train_df = pd.read_csv(proc / "train_clean.csv", encoding="utf-8-sig")
    test_df = pd.read_csv(proc / "test_clean.csv", encoding="utf-8-sig")

    if "bm25" in steps:
        bm25, corpus = R.build_bm25(train_df, **cfg["retrieval"]["bm25"])
        save_pickle(R.bm25_retrieve_all(bm25, train_df, test_df, n), rdir / "bm25_top20.pkl")
        print("bm25 done")
    for name in ("minilm", "banglabert"):
        if name in steps:
            tr, te = embeddings(cfg, name, train_df, test_df, args.encode)
            save_pickle(R.dense_retrieve_all(tr, te, train_df, test_df, n), rdir / f"{name}_top20.pkl")
            print(f"{name} done")
    if "hybrid" in steps:
        lists = {k: load_pickle(rdir / f"{k}_top20.pkl") for k in ("bm25", "minilm", "banglabert")}
        save_pickle(R.hybrid_fuse(lists, cfg["retrieval"]["hybrid_weights"], n), rdir / "hybrid_top20.pkl")
        print("hybrid done")
    if "adaptive" in steps:
        ada = select_adaptive_examples(load_pickle(rdir / "hybrid_top20.pkl"), train_df, cfg["adaptive"])
        save_pickle(ada, rdir / "adaptive_examples.pkl")
        print("adaptive done; k distribution:", dict(Counter(v["chosen_k"] for v in ada.values())))


if __name__ == "__main__":
    main()
