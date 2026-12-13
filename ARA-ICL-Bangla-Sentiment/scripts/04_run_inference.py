#!/usr/bin/env python3
"""Stage 8 - run one LLM on the prompts of one or more strategies (GPU required).

Gated models (Gemma, Llama) need a Hugging Face token in the environment:
    export HF_TOKEN=hf_...        # never write the token into code or notebooks

Output: outputs/predictions/{model}_{strategy}.csv with columns
        test_id, ground_truth, prediction, raw_output, chosen_k, confidence, inference_time

Examples:
    python scripts/04_run_inference.py --model gemma --strategies ara_icl
    python scripts/04_run_inference.py --model qwen --strategies all
    python scripts/04_run_inference.py --model llama --strategies bm25 --limit 20   # quick smoke test

Re-running only the prompts that exceeded the original 2,048-token input limit (see analysis/prompt_lengths.py):
    python scripts/04_run_inference.py --model llama --strategies all --only-truncated --max-input-tokens 8192 --out-suffix _rerun
    python scripts/06_merge_reruns.py     # -> outputs/predictions_rerun/{model}_{strategy}.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ara_icl.config import MODEL_KEYS, load_config, load_pickle, prediction_path, set_seed  # noqa: E402
from ara_icl.llm import load_model, run_inference  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODEL_KEYS)
    ap.add_argument("--strategies", nargs="+", default=["all"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N test items")
    ap.add_argument("--hf-id", default=None, help="override the model id (e.g. a smaller model for testing)")
    ap.add_argument("--out-suffix", default="", help="appended to the output file name")
    ap.add_argument("--max-input-tokens", type=int, default=None, help="override the input truncation limit")
    ap.add_argument("--only-truncated", action="store_true",
                    help="only test items whose prompt exceeded 2,048 tokens (needs outputs/analysis/J_prompt_lengths.csv)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config); set_seed(cfg["seed"])
    mcfg, llm = cfg["llm"]["models"][args.model], cfg["llm"]
    strategies = cfg["strategies"] if "all" in args.strategies else args.strategies
    gen = dict(llm["generation"])
    if args.max_input_tokens:
        gen["max_input_tokens"] = args.max_input_tokens
    lens = pd.read_csv(cfg.path("analysis_dir") / "J_prompt_lengths.csv") if args.only_truncated else None

    tok, model = load_model(args.hf_id or mcfg["hf_id"], llm["quantization"])
    system_prompt = llm["system_prompt"] if mcfg["system_prompt"] else None
    for s in strategies:
        records = load_pickle(cfg.path("prompts_dir") / f"{s}_prompts.pkl")
        if lens is not None:
            ids = set(lens[(lens.model == args.model) & (lens.strategy == s) & lens.truncated].test_id)
            records = {q: r for q, r in records.items() if q in ids}
            if not records:
                print(f"{args.model}/{s}: no truncated prompts"); continue
        rows = run_inference(tok, model, records, system_prompt, gen, mcfg["input_mode"], args.limit)
        df = pd.DataFrame(rows)
        out = prediction_path(cfg, args.model, s)
        out = out.with_name(out.stem + args.out_suffix + out.suffix)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{args.model}/{s}: accuracy={(df.ground_truth == df.prediction).mean():.4f} "
              f"unknown={(df.prediction == 'unknown').sum()} mean_time={df.inference_time.mean():.3f}s -> {out}")


if __name__ == "__main__":
    main()
