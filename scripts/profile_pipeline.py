"""
profile_pipeline.py
--------------------
Item 14 — Computational efficiency profiling: training/inference time,
memory usage, and model file size, for deployment-practicality claims.

Usage
-----
    python profile_pipeline.py --features-dir data/features --split 70_30 \
        --models-dir models --results-dir results
"""

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from train import load_split  # noqa: E402
from utils import get_logger  # noqa: E402

logger = get_logger("profile_pipeline")

MODEL_FILES = {
    "XGBoost": "xgboost_fused.pkl",
    "Random Forest": "random_forest_fused.pkl",
    "Logistic Regression": "logistic_regression_fused.pkl",
    "LightGBM": "lightgbm_fused.pkl",
}


def profile_model(name: str, model_path: Path, X_test, n_repeats: int = 5):
    if not model_path.exists():
        logger.warning(f"{name}: {model_path} not found, skipping.")
        return None

    model = joblib.load(model_path)
    file_size_kb = model_path.stat().st_size / 1024

    # Warm-up (first call sometimes has extra overhead, e.g. lazy imports)
    model.predict_proba(X_test[:1])

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        model.predict_proba(X_test)
    elapsed = (time.perf_counter() - t0) / n_repeats
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    per_sample_ms = (elapsed / len(X_test)) * 1000

    return {
        "model": name,
        "model_file_size_kb": round(file_size_kb, 1),
        "batch_inference_s": round(elapsed, 4),
        "inference_ms_per_sample": round(per_sample_ms, 4),
        "peak_memory_mb": round(peak_mem / (1024 * 1024), 2),
        "n_test_samples": len(X_test),
    }


def run(features_dir: Path, split: str, models_dir: Path, results_dir: Path):
    _, X_test, _, _, _ = load_split(features_dir, split)
    rows = []

    for name, filename in MODEL_FILES.items():
        result = profile_model(name, models_dir / filename, X_test)
        if result:
            rows.append(result)
            logger.info(f"{name}: {result}")

    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "efficiency_profile.csv", index=False)
    logger.info(f"Efficiency profile -> {results_dir / 'efficiency_profile.csv'}")
    print(df)
    return df


def build_parser():
    p = argparse.ArgumentParser(description="Profile training/inference time, memory, and model size.")
    p.add_argument("--features-dir", type=Path, required=True)
    p.add_argument("--split", default="70_30")
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.features_dir, args.split, args.models_dir, args.results_dir)
