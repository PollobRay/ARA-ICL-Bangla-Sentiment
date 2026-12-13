#!/usr/bin/env python3
"""Stage 1 - clean the raw corpus, remove duplicates and create the stratified 80/20 split.

Output: data/processed/{clean_dataset,train_clean,test_clean}.csv, preprocessing_report.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ara_icl.config import load_config, save_json, set_seed  # noqa: E402
from ara_icl.preprocessing import build_dataset, split_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config); set_seed(cfg["seed"])
    raw, out = cfg.path("raw_dir"), cfg.path("processed_dir")

    df, report = build_dataset(raw, cfg["data"]["positive_file"], cfg["data"]["negative_file"], cfg["seed"])
    train_df, test_df = split_dataset(df, cfg["data"]["test_size"], cfg["seed"])

    df.to_csv(out / "clean_dataset.csv", index=False, encoding="utf-8-sig")
    train_df.to_csv(out / "train_clean.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(out / "test_clean.csv", index=False, encoding="utf-8-sig")
    report.update({"train_size": len(train_df), "test_size": len(test_df),
                   "train_positive": int((train_df.label == "positive").sum()),
                   "train_negative": int((train_df.label == "negative").sum()),
                   "test_positive": int((test_df.label == "positive").sum()),
                   "test_negative": int((test_df.label == "negative").sum()),
                   "random_seed": cfg["seed"], "split_ratio": "80/20"})
    save_json(report, out / "preprocessing_report.json")
    print(report)


if __name__ == "__main__":
    main()
