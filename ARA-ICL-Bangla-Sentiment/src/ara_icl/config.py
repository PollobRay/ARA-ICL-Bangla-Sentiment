"""Configuration, paths, seeding and small I/O helpers."""
from __future__ import annotations

import json
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"

MODEL_KEYS = ("qwen", "gemma", "llama")
MODEL_DISPLAY = {"qwen": "Qwen2.5-7B", "gemma": "Gemma-2-2B", "llama": "Llama-3.2-3B"}
STRATEGY_DISPLAY = {"zero": "Zero-shot", "random": "Random", "bm25": "BM25", "minilm": "MiniLM",
                    "banglabert": "BanglaBERT", "hybrid": "Hybrid", "ara_icl": "ARA-ICL"}
RETRIEVERS = ("bm25", "minilm", "banglabert", "hybrid")


class Config(dict):
    """Dict with attribute access and resolved paths."""

    def path(self, key: str) -> Path:
        p = REPO_ROOT / self["paths"][key]
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | Path | None = None) -> Config:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is only needed for encoding / inference
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def prediction_path(cfg: Config, model: str, strategy: str) -> Path:
    """Prediction file; set ARA_ICL_PREDICTIONS=outputs/predictions_rerun to use merged re-runs."""
    import os
    d = os.environ.get("ARA_ICL_PREDICTIONS")
    return (REPO_ROOT / d if d else cfg.path("predictions_dir")) / f"{model}_{strategy}.csv"
