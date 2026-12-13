# Original Colab notebooks

These are the notebooks in which the experiments were originally run on Google Colab (T4 GPU). They are kept for transparency, with cell outputs stripped and access tokens removed. The code in `src/` and `scripts/` is a cleaned-up refactoring of the same pipeline, and the README explains how to use it.

| Notebook | Pipeline stages | Refactored into |
|---|---|---|
| `01_setup_and_preprocessing.ipynb` | Stage 1: folder setup, cleaning, de-duplication, split | `src/ara_icl/preprocessing.py`, `scripts/01_preprocess.py` |
| `02_retrieval_adaptive_prompts.ipynb` | Stages 2-7: BM25, MiniLM, BanglaBERT, hybrid, ARA-ICL, prompts | `retrieval.py`, `adaptive.py`, `prompts.py`, `scripts/02_*`, `scripts/03_*` |
| `03_inference_and_evaluation.ipynb` | Stage 8: 21 inference runs (3 models x 7 strategies); Stages 9-10: evaluation | `llm.py`, `scripts/04_run_inference.py`, `evaluation.py`, `scripts/05_evaluate.py` |
| `04_reports_and_figures.ipynb` | Original report tables and figures | superseded by `analysis/` |

The notebooks expect the Google Drive layout `/content/drive/MyDrive/ARA_ICL/` and an `HF_TOKEN` environment variable. The original evaluation cells compute precision, recall and F1 over parseable outputs only. The paper and `analysis/` use the corrected definition instead, which counts unparseable outputs as errors.
