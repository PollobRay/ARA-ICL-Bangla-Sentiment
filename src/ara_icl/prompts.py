"""Stage 7: unified instruction prompt and demonstration selection for every strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd

HEADER = ["You are an expert Bangla sentiment classifier.", "",
          "Predict whether the sentiment is Positive or Negative.", ""]
FOOTER = ["Now classify the following sentence.", "", "Sentence: {query}", "",
          "Answer using only one word:", "Positive or Negative"]


def build_prompt(query: str, demonstrations: list[dict]) -> str:
    lines = list(HEADER)
    if demonstrations:
        lines += ["Examples:", ""]
        for i, d in enumerate(demonstrations, start=1):
            lines += [f"Example {i}", f"Sentence: {d['text']}", f"Label: {d['label'].capitalize()}", ""]
    lines += [l.format(query=query) for l in FOOTER]
    return "\n".join(lines)


def build_prompt_records(strategy: str, train_df: pd.DataFrame, test_df: pd.DataFrame, *,
                         k: int = 4, seed: int = 42, retrieval: dict | None = None,
                         adaptive: dict | None = None) -> dict:
    """Return {test_id: {query, ground_truth, chosen_k, confidence, prompt}}.

    zero      : no demonstrations
    random    : k training examples, train_df.sample(n=k, random_state=seed + test_id)
    retrievers: top-k of the stored ranking (bm25 / minilm / banglabert / hybrid)
    ara_icl   : adaptive examples from select_adaptive_examples()
    """
    lookup = train_df.set_index("id")
    records = {}
    for test_id, query, label in zip(test_df["id"], test_df["text"], test_df["label"]):
        test_id = int(test_id)
        demos, chosen_k, conf = [], 0, 0.0
        if strategy == "random":
            sampled = train_df.sample(n=k, random_state=seed + test_id)
            demos = [{"text": t, "label": l} for t, l in zip(sampled["text"], sampled["label"])]
            chosen_k = k
        elif strategy == "ara_icl":
            item = adaptive[test_id]
            demos, chosen_k, conf = item["examples"], item["chosen_k"], item["confidence"]
        elif strategy != "zero":
            top = retrieval[test_id][:k]
            demos = [{"text": lookup.loc[x["train_id"], "text"], "label": lookup.loc[x["train_id"], "label"]} for x in top]
            chosen_k, conf = k, float(np.mean([x["score"] for x in top]))
        records[test_id] = {"query": query, "ground_truth": label, "chosen_k": chosen_k,
                            "confidence": conf, "prompt": build_prompt(query, demos)}
    return records
