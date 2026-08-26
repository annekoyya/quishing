"""
stats_significance.py
----------------------
Item 9 — Statistical significance testing.

  1. Bootstrap resampling (default 1000 iterations) for a 95% confidence
     interval around AUC, on a single model/split.
  2. McNemar's test to compare two classifiers' predictions on the SAME
     test set (e.g. XGBoost vs LightGBM), answering "is one actually
     better, or is the difference noise?"

Usage
-----
    # Bootstrap CI for one model
    python stats_significance.py bootstrap \
        --features-dir data/features --split 70_30 \
        --model models/xgboost_fused.pkl --n-iterations 1000

    # McNemar's test between two models on the same test set
    python stats_significance.py mcnemar \
        --features-dir data/features --split 70_30 \
        --model-a models/xgboost_fused.pkl \
        --model-b models/lightgbm_fused.pkl
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import chi2

sys.path.append(str(Path(__file__).resolve().parent))
from train import load_split  # noqa: E402
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("stats_significance")


def bootstrap_auc_ci(y_true: np.ndarray, y_proba: np.ndarray, n_iterations: int = 1000,
                      seed: int = GLOBAL_SEED, ci: float = 0.95):
    """Bootstrap resample the test set n_iterations times, recomputing AUC
    each time, to get an empirical confidence interval (not a normal-
    approximation CI, which can be misleading for AUC near 1.0)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        y_t, y_p = y_true[idx], y_proba[idx]
        if len(np.unique(y_t)) < 2:
            continue  # bootstrap sample has only one class, AUC undefined
        aucs.append(roc_auc_score(y_t, y_p))
    aucs = np.array(aucs)
    alpha = (1 - ci) / 2
    lower, upper = np.percentile(aucs, [alpha * 100, (1 - alpha) * 100])
    point = roc_auc_score(y_true, y_proba)
    return {
        "auc": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "std": aucs.std(),
        "n_bootstrap": len(aucs),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray):
    """McNemar's test on paired predictions: is the disagreement between
    two classifiers' errors symmetric (no real difference) or skewed
    (one classifier is genuinely better)? Uses continuity correction,
    appropriate for the discordant-pair counts typical in ML eval sets."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    # b01: A wrong, B right. b10: A right, B wrong.
    b01 = int(np.sum((~correct_a) & correct_b))
    b10 = int(np.sum(correct_a & (~correct_b)))

    if b01 + b10 == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b01": b01, "b10": b10,
                "note": "No discordant pairs -- models agree on every sample."}

    statistic = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)  # continuity-corrected
    p_value = 1 - chi2.cdf(statistic, df=1)
    return {"statistic": statistic, "p_value": p_value, "b01": b01, "b10": b10}


def run_bootstrap(features_dir: Path, split: str, model_path: Path, n_iterations: int, seed: int):
    _, X_test, _, y_test, _ = load_split(features_dir, split)
    model = joblib.load(model_path)
    proba = model.predict_proba(X_test)[:, 1]
    result = bootstrap_auc_ci(y_test, proba, n_iterations, seed)
    logger.info(
        f"AUC = {result['auc']:.4f} (95% CI: {result['ci_lower']:.4f}-{result['ci_upper']:.4f}, "
        f"std={result['std']:.4f}, n_bootstrap={result['n_bootstrap']})"
    )
    print(f"\nReport as: AUC = {result['auc']:.3f} ± {result['std']:.3f} "
          f"(95% CI: {result['ci_lower']:.3f}-{result['ci_upper']:.3f})")
    return result


def run_mcnemar(features_dir: Path, split: str, model_a_path: Path, model_b_path: Path,
                 threshold: float = 0.65):
    _, X_test, _, y_test, _ = load_split(features_dir, split)
    model_a = joblib.load(model_a_path)
    model_b = joblib.load(model_b_path)

    pred_a = (model_a.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    pred_b = (model_b.predict_proba(X_test)[:, 1] >= threshold).astype(int)

    result = mcnemar_test(y_test, pred_a, pred_b)
    logger.info(f"McNemar's test ({model_a_path.stem} vs {model_b_path.stem}): {result}")

    if result["p_value"] < 0.05:
        print(f"\np={result['p_value']:.4f} < 0.05 -- the two models' error patterns "
              f"differ significantly (not just noise).")
    else:
        print(f"\np={result['p_value']:.4f} >= 0.05 -- no statistically significant "
              f"difference detected between the two models' errors at this sample size.")
    return result


def build_parser():
    p = argparse.ArgumentParser(description="Statistical significance testing for model evaluation.")
    sub = p.add_subparsers(dest="command", required=True)

    boot = sub.add_parser("bootstrap", help="Bootstrap CI for AUC")
    boot.add_argument("--features-dir", type=Path, required=True)
    boot.add_argument("--split", default="70_30")
    boot.add_argument("--model", type=Path, required=True)
    boot.add_argument("--n-iterations", type=int, default=1000)
    boot.add_argument("--seed", type=int, default=GLOBAL_SEED)

    mcn = sub.add_parser("mcnemar", help="McNemar's test between two models")
    mcn.add_argument("--features-dir", type=Path, required=True)
    mcn.add_argument("--split", default="70_30")
    mcn.add_argument("--model-a", type=Path, required=True)
    mcn.add_argument("--model-b", type=Path, required=True)
    mcn.add_argument("--threshold", type=float, default=0.65)

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    set_seed(getattr(args, "seed", GLOBAL_SEED))
    if args.command == "bootstrap":
        run_bootstrap(args.features_dir, args.split, args.model, args.n_iterations, args.seed)
    elif args.command == "mcnemar":
        run_mcnemar(args.features_dir, args.split, args.model_a, args.model_b, args.threshold)
