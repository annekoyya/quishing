"""
utils.py
--------
Shared helpers used across the pipeline: reproducibility, paths, logging.
"""

import os
import random
import logging
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------
# Global project paths (relative to project root, i.e. one level up
# from this file). Import PATHS from here so every script agrees on
# where data / models / results live.
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

PATHS = {
    "root": ROOT,
    "urls": ROOT / "data" / "urls",
    "qr_images": ROOT / "data" / "qr_images",
    "features": ROOT / "data" / "features",
    "models": ROOT / "models",
    "results": ROOT / "results",
}

for p in PATHS.values():
    p.mkdir(parents=True, exist_ok=True)

GLOBAL_SEED = 42


def set_seed(seed: int = GLOBAL_SEED) -> None:
    """
    Set the same random seed everywhere so every stage of the pipeline
    (QR generation ECC/version choices, TF-IDF, train/test splits,
    XGBoost, Optuna, and — if installed — torch) is reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # sklearn respects numpy's global seed for anything that doesn't
    # take its own random_state, but we also expose the seed so callers
    # can pass random_state=GLOBAL_SEED explicitly (preferred).

    try:
        import torch  # optional heavy dependency

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # torch not installed, or installed but broken/unavailable in this
        # environment (e.g. missing CUDA libs) -- safe to skip, the rest of
        # the pipeline (structural/lexical branches, XGBoost) doesn't need it.
        pass


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that writes to stdout with timestamps."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
