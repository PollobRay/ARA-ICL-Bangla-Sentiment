# ARA-ICL: Adaptive Retrieval-Augmented In-Context Learning for Bangla Sentiment Classification

Code, data splits, retrieval outputs and per-item predictions for the paper

> P. Hossen, P. C. Ray, T. A. Siddique and M. Saifuddin, "Adaptive Retrieval-Augmented In-Context Learning for Bangla Sentiment Classification: A Comprehensive Evaluation across Multiple Retrieval Strategies and Large Language Models".

The study compares seven prompting strategies with three 4-bit instruction-tuned LLMs on 10,700 Bangla drama reviews:

| Strategies | LLMs |
|---|---|
| zero-shot, random 4-shot, BM25 / MiniLM / BanglaBERT / hybrid retrieval (4-shot), **ARA-ICL** (confidence-gated number of hybrid demonstrations) | Qwen2.5-7B-Instruct, Gemma-2-2B-it, Llama-3.2-3B-Instruct |

All 21 prediction files are included, so **every table and figure of the paper can be reproduced on a CPU in about a minute without running any LLM** 

## Repository layout

```
configs/config.yaml          all hyper-parameters used in the paper
src/ara_icl/                 library code
  preprocessing.py           cleaning, de-duplication, stratified split          (Stage 1)
  retrieval.py               BM25, MiniLM, BanglaBERT, min-max hybrid fusion     (Stages 2-5, Eqs. 1-3)
  adaptive.py                ARA-ICL confidence c(q) and shot-count rule k(q)    (Stage 6, Eqs. 4-5)
  prompts.py                 unified instruction prompt for every strategy       (Stage 7)
  llm.py                     4-bit loading, greedy generation, label parsing     (Stage 8)
  evaluation.py              metrics, bootstrap CIs, McNemar + Holm              (Stage 9)
scripts/                     one command-line script per stage (01 ... 05)
analysis/                    every analysis, table and figure of the paper
data/raw/                    original corpus (8,500 positive + 3,307 negative comments)
data/processed/              cleaned train (8,560) / test (2,140) splits
outputs/retrieval/           top-20 lists of each retriever, ARA-ICL selections
outputs/prompts/             ARA-ICL prompts, sample prompt
outputs/predictions/         per-item predictions, {model}_{strategy}.csv (21 files)
outputs/embeddings/          MiniLM and BanglaBERT sentence embeddings
outputs/analysis/            analysis results incl. Supplementary_Material_S1.xlsx
outputs/figures/             paper figures
outputs/legacy/              metrics as originally reported (before the revision fix, see below)
notebooks/original_colab/    the original Colab notebooks (outputs stripped), kept for transparency
```

## Installation

```bash
git clone https://github.com/PollobRay/ARA-ICL-Bangla-Sentiment.git
cd ARA-ICL-Bangla-Sentiment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt   # CPU: preprocessing, retrieval from cached embeddings, analysis
pip install -r requirements.txt            # full: + encoders and LLM inference (CUDA GPU required)
```
Tested with Python 3.12.

## Quick start: reproduce the paper tables (CPU only)

```bash
python scripts/05_evaluate.py            # Table 4 (accuracy, macro-F1, 95% CIs) -> outputs/analysis/main_results.csv
python analysis/run_analysis.py          # main tables and supplementary analyses -> outputs/analysis/
python analysis/prompt_lengths.py        # exact prompt lengths per model (needs `transformers`; tokenizers only)
python analysis/truncation_analysis.py   # effect of the 2,048-token input limit
python analysis/robustness_analysis.py   # token-budget fallback, invalid-output scoring, calibration on untruncated items
python analysis/make_figures.py          # figures -> outputs/figures/
python analysis/make_supplementary.py    # outputs/analysis/Supplementary_Material_S1.xlsx
```

| Paper item | File in `outputs/analysis/` |
|---|---|
| Table 3, Fig. 3 (main results) | `A_overall_metrics_recomputed.csv` (also `main_results.csv`) |
| Table 4 (significance) | `B_pairwise_significance.csv` |
| Table 5 (truncation, token-budget fallback) | `J_truncation_summary.csv`, `M_token_budget_fallback.csv`, `M_fallback_significance.csv`, `K_results_untruncated.csv`, `K_untruncated_significance.csv` |
| Section 5.4 (near-duplicates, invalid-output scoring) | `C_*.csv`, `L_invalid_scoring_sensitivity.csv` |
| Table 6 (baselines) | `H_baselines.csv` |
| Table 7, Fig. 4 (per-class, confusion matrices) | `A_overall_metrics_recomputed.csv`, `A_confusion_matrices.csv` |
| Section 5.7, Fig. 5 (adaptive rule, calibration) | `D_*.csv`, `E_accuracy_by_assigned_k.csv`, `N_calibration_untruncated.csv` |
| Section 5.8 (polarity overlap, tokenisation) | `G_*.csv`, `I_tokenizer_fertility.csv` |
| Section 5.9, Fig. 6 (efficiency) | `F_latency_vs_prompt_length.csv`, `summary.json` |
| Supplementary Material S1 | `Supplementary_Material_S1.xlsx` (all of the above, sheets S1–S24) |

Paper figures in `outputs/figures/`: Fig. 1 = `fig1_framework.png`, Fig. 3 = `fig3_heatmap_accuracy.png`, Fig. 4 = `fig6_confusion_matrices.png`, Fig. 5 = `fig7_confidence_analysis.png`, Fig. 6 = `fig8_latency.png` (Fig. 2 is text). The other figure files are additional views of the same results.

## Full pipeline (re-running the experiments)

```bash
python scripts/01_preprocess.py                         # data/processed/*
python scripts/02_build_retrieval.py --steps all        # outputs/retrieval/* (add --encode to recompute embeddings)
python scripts/03_build_prompts.py --strategies all     # outputs/prompts/{strategy}_prompts.pkl
export HF_TOKEN=hf_xxx                                  # needed for the gated Gemma and Llama models
python scripts/04_run_inference.py --model qwen  --strategies all
python scripts/04_run_inference.py --model gemma --strategies all
python scripts/04_run_inference.py --model llama --strategies all
python scripts/05_evaluate.py
```
Set `generation.max_input_tokens` in `configs/config.yaml` (2,048 in the original runs) to at least 8,192 to avoid truncation (see below). `04_run_inference.py --limit 20` runs a quick smoke test. The original runs used an NVIDIA Tesla T4 (Google Colab), NF4 4-bit quantisation with double quantisation and FP16 compute, greedy decoding, at most 5 new tokens, and input truncation at 2,048 tokens. Qwen and Llama received the system message "You are an expert Bangla sentiment classifier." in addition to the prompt. Gemma, which has no system role, received only the prompt.

## Method summary

* **Hybrid fusion (Eq. 3).** Each retriever's top-20 scores are min-max normalised and averaged with weights of 1/3; a document missing from a list contributes 0.
* **Confidence (Eq. 4).** On the hybrid scores s1 >= ... >= s20: `c(q) = 0.4*s1 + 0.3*mean(s1..s5) + 0.2*(s1 - s2) + 0.1*Var(s1..s20)`.
* **Shot count (Eq. 5).** `k = 2 if c >= 0.85; 4 if c >= 0.70; 6 if c >= 0.55; else 8`. Higher confidence gives fewer demonstrations. On this corpus c(q) never exceeded 0.67, so only k = 8 (96.9% of queries) and k = 6 (3.1%) occurred.
* **Demonstrations.** ARA-ICL uses the top-k hybrid candidates after removing identical texts. Fixed-k baselines use the top 4 of a ranking. Random uses `train.sample(n=4, random_state=42 + test_id)`.

## Reproducibility notes

* **Input truncation** The original runs truncated every model input to 2,048 tokens, cutting from the right. Prompts longer than that lost the query sentence and the answer instruction. This affected 0–6.2% of prompts per configuration, mostly ARA-ICL and the dense retrievers, and mostly for Qwen and Llama, whose tokenizers need 6–7 tokens per Bangla word. Truncated prompts were almost never answered correctly, and they account for nearly all unparseable outputs (`J_truncation_summary.csv`). `K_results_untruncated.csv` compares all strategies on the items that fit for every strategy. To re-run only the truncated prompts with a larger limit, use `04_run_inference.py --only-truncated --max-input-tokens 8192 --out-suffix _rerun` followed by `06_merge_reruns.py`.
* **Restored ARA-ICL labels.** In the original notebook, unparseable ARA-ICL outputs (all of which were truncated prompts) were overwritten with the label opposite to the ground truth, and the baselines were not. `outputs/predictions/` restores `prediction = extract_label(raw_output)` for all 21 runs. The files as originally used are kept in `outputs/legacy/ara_icl_predictions_as_submitted/`.

* **Determinism.** The files in `outputs/` are the artefacts of the original runs, and every reported number is computed from them. Re-running stages 1-3 reproduces the data splits byte-for-byte and all retrieval scores (to float precision). The order of candidates with **tied** scores can differ: the original code used `np.argsort(scores)[::-1]`, whose order among ties depends on the NumPy build. The refactored code breaks ties deterministically (higher score first, then lower training id). As a result, about 7% of regenerated ARA-ICL prompts differ in demonstration order or choice among tied candidates.
* **Metric definition.** Outputs that contain neither "positive" nor "negative" are labelled `unknown` and counted as errors in every metric. The originally submitted version computed precision, recall and F1 only over parseable outputs. Those values are kept in `outputs/legacy/` for reference, and `outputs/analysis/A_orig_vs_recomputed.csv` compares the two.
* **Near-duplicates.** `outputs/analysis/C_near_duplicate_pairs.csv` lists the nearest training neighbour of every test item, together with the near-duplicate flags used for the filtered test split (n = 1,881).

## Data

The corpus is the manually annotated Bangla YouTube drama-review dataset of Sazzed (2020) and Sazzed & Jayarathna (2019); see [`data/README.md`](data/README.md). Please cite the original dataset papers when using the data.

