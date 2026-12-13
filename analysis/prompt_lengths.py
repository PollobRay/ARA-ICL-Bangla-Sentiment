#!/usr/bin/env python3
"""Exact input length (tokens) of every prompt as fed to each model, and whether it exceeded the
2,048-token input limit of the original runs (inputs were truncated from the right, which cuts off
the query sentence and the answer instruction).

Requires `transformers` (tokenizers + chat templates only; no model weights are downloaded).
Run from the repository root:  python analysis/prompt_lengths.py
Output: outputs/analysis/J_prompt_lengths.csv  (test_id, model, strategy, n_tokens, truncated)
"""
import os, sys, pickle
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ara_icl.config import load_config  # noqa: E402
from ara_icl.prompts import build_prompt_records  # noqa: E402

# ungated mirrors carry the same tokenizer and chat template as the gated originals
TOKENIZERS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "gemma": "unsloth/gemma-2-2b-it", "llama": "unsloth/Llama-3.2-3B-Instruct"}


def main():
    from transformers import AutoTokenizer
    cfg = load_config()
    llm = cfg["llm"]; limit = llm["generation"]["max_input_tokens"]
    tr = pd.read_csv(ROOT / "data/processed/train_clean.csv", encoding="utf-8-sig")
    te = pd.read_csv(ROOT / "data/processed/test_clean.csv", encoding="utf-8-sig")
    P = {"zero": build_prompt_records("zero", tr, te), "random": build_prompt_records("random", tr, te)}
    for s in ("bm25", "minilm", "banglabert", "hybrid"):
        P[s] = build_prompt_records(s, tr, te, retrieval=pickle.load(open(ROOT / f"outputs/retrieval/{s}_top20.pkl", "rb")))
    P["ara_icl"] = pickle.load(open(ROOT / "outputs/prompts/ara_icl_prompts.pkl", "rb"))
    rows = []
    for m, rid in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(rid)
        mc = llm["models"][m]; sysmsg = llm["system_prompt"] if mc["system_prompt"] else None
        for s, recs in P.items():
            for q in sorted(recs):
                msgs = ([{"role": "system", "content": sysmsg}] if sysmsg else []) + [{"role": "user", "content": recs[q]["prompt"]}]
                if mc["input_mode"] == "chat":
                    n = len(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True)["input_ids"])
                else:
                    n = len(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))["input_ids"])
                rows.append({"test_id": q, "model": m, "strategy": s, "n_tokens": n, "truncated": n > limit})
        print(m, "done")
    out = ROOT / "outputs/analysis/J_prompt_lengths.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main()
