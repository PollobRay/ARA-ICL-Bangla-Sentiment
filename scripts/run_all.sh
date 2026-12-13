#!/usr/bin/env bash
# Full pipeline. Stages 1-3 and 5 run on CPU; stage 4 needs a CUDA GPU and HF_TOKEN for Gemma/Llama.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/01_preprocess.py
python scripts/02_build_retrieval.py --steps all
python scripts/03_build_prompts.py --strategies all
for m in qwen gemma llama; do
  python scripts/04_run_inference.py --model "$m" --strategies all
done
python scripts/05_evaluate.py
python analysis/run_analysis.py
python analysis/prompt_lengths.py
python analysis/truncation_analysis.py
python analysis/robustness_analysis.py
python analysis/make_figures.py
python analysis/make_supplementary.py
