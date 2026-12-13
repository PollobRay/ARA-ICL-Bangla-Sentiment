#!/usr/bin/env python3
"""Stage 7 - build the instruction prompts for one or more strategies.

Output: outputs/prompts/{strategy}_prompts.pkl  (dict test_id -> query, ground_truth, chosen_k, confidence, prompt)

Example:  python scripts/03_build_prompts.py --strategies all
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ara_icl.config import load_config, load_pickle, save_pickle  # noqa: E402
from ara_icl.prompts import build_prompt_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategies", nargs="+", default=["all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    strategies = cfg["strategies"] if "all" in args.strategies else args.strategies
    proc, rdir, pdir = cfg.path("processed_dir"), cfg.path("retrieval_dir"), cfg.path("prompts_dir")
    train_df = pd.read_csv(proc / "train_clean.csv", encoding="utf-8-sig")
    test_df = pd.read_csv(proc / "test_clean.csv", encoding="utf-8-sig")

    for s in strategies:
        retrieval = load_pickle(rdir / f"{s}_top20.pkl") if s in ("bm25", "minilm", "banglabert", "hybrid") else None
        adaptive = load_pickle(rdir / "adaptive_examples.pkl") if s == "ara_icl" else None
        recs = build_prompt_records(s, train_df, test_df, k=cfg["baselines"]["fixed_k"], seed=cfg["seed"],
                                    retrieval=retrieval, adaptive=adaptive)
        save_pickle(recs, pdir / f"{s}_prompts.pkl")
        print(f"{s}: {len(recs)} prompts")
    if "ara_icl" in strategies:
        (pdir / "sample_prompt.txt").write_text(recs_first(pdir), encoding="utf-8")


def recs_first(pdir):
    recs = load_pickle(pdir / "ara_icl_prompts.pkl")
    return recs[min(recs)]["prompt"]


if __name__ == "__main__":
    main()
