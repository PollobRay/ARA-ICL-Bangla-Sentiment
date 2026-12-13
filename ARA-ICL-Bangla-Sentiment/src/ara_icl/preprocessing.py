"""Stage 1: load the raw corpus, clean it, remove duplicates and make the stratified split."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MULTISPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """ftfy repair -> NFKC -> remove URLs -> remove emojis -> collapse whitespace."""
    import emoji
    import ftfy
    text = ftfy.fix_text(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = URL_PATTERN.sub("", text)
    text = emoji.replace_emoji(text, replace="")
    return MULTISPACE_PATTERN.sub(" ", text).strip()


def read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_dataset(raw_dir: Path, positive_file: str, negative_file: str, seed: int):
    """Return (clean_df, report) exactly as in the original pipeline."""
    pos = read_lines(raw_dir / positive_file)
    neg = read_lines(raw_dir / negative_file)
    df = pd.concat([pd.DataFrame({"text": pos, "label": "positive"}),
                    pd.DataFrame({"text": neg, "label": "negative"})], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffle
    df["text"] = df["text"].astype(str).apply(clean_text)
    n_raw = len(df)
    df = df[df["text"].str.strip() != ""]
    n_empty = n_raw - len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df.insert(0, "id", range(len(df)))
    report = {"original_dataset_size": n_raw, "positive_samples": len(pos), "negative_samples": len(neg),
              "empty_removed": n_empty, "duplicates_removed": n_raw - n_empty - len(df),
              "dataset_after_cleaning": len(df)}
    return df, report


def split_dataset(df: pd.DataFrame, test_size: float, seed: int):
    train_df, test_df = train_test_split(df, test_size=test_size, stratify=df["label"],
                                         random_state=seed, shuffle=True)
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    train_df["id"] = range(len(train_df))   # ids are positions within each split
    test_df["id"] = range(len(test_df))
    return train_df, test_df
