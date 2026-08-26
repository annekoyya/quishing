"""
multi_split_experiment.py
---------------------------
Item 7 — Run training + evaluation across multiple train/test splits
(default 60/40, 70/30, 80/20) and report mean/std, to show results
aren't an artifact of one lucky/unlucky split.

Requires fusion.py to have already been run with --also-test-sizes
covering the splits you want (e.g. --test-size 0.30 --also-test-sizes 0.20 0.40).

Usage
-----
    python multi_split_experiment.py \
        --features-dir data/features \
        --splits 60_40 70_30 80_20 \
        --results-dir results --models-dir models \
        --skip-optuna
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import train as train_module  # noqa: E402
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("multi_split_experiment")


def run(features_dir: Path, splits: list, results_dir: Path, models_dir: Path,
        skip_optuna: bool, optuna_trials: int, optuna_timeout: int, seed: int = GLOBAL_SEED):
    set_seed(seed)
    all_rows = []

    for split_tag in splits:
        split_file = features_dir / f"split_{split_tag}.npz"
        if not split_file.exists():
            logger.warning(f"Skipping {split_tag}: {split_file} not found. "
                            f"Run fusion.py with a matching --test-size / --also-test-sizes first.")
            continue

        logger.info(f"=== Split {split_tag} ===")
        split_results_dir = results_dir / f"split_{split_tag}"
        split_models_dir = models_dir / f"split_{split_tag}"
        split_results_dir.mkdir(parents=True, exist_ok=True)
        split_models_dir.mkdir(parents=True, exist_ok=True)

        X_train, X_test, y_train, y_test, boundaries = train_module.load_split(features_dir, split_tag)

        if skip_optuna:
            best_params = {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1,
                        # More conservative defaults than bare XGBoost defaults, used any time
                        # --skip-optuna is passed (i.e. every run so far in this project). Lower
                        # max_depth, added gamma/min_child_weight floor, and non-zero L1/L2 reg
                        # bias this fallback toward a less training-set-specific model, since it
                        # is NOT search-tuned like the real Optuna path is.
                        "subsample": 0.8, "colsample_bytree": 0.8, "gamma": 1.0,
                        "min_child_weight": 3, "reg_alpha": 0.1, "reg_lambda": 1.0}
        else:
            best_params = train_module.run_optuna(X_train, y_train, split_models_dir, split_results_dir,
                                                    optuna_trials, optuna_timeout, seed)

        model, _ = train_module.train_final(X_train, X_test, y_train, y_test, best_params,
                                              split_models_dir, split_results_dir, seed)

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = train_module.evaluate_preds(y_test, pred, proba)
        metrics["split"] = split_tag
        metrics["n_train"] = len(X_train)
        metrics["n_test"] = len(X_test)
        all_rows.append(metrics)
        logger.info(f"{split_tag}: {metrics}")

    df = pd.DataFrame(all_rows)
    if df.empty:
        logger.error("No splits were evaluated -- check that fusion.py generated the requested split files.")
        return df

    cols = ["split", "n_train", "n_test", "auc", "accuracy", "precision", "recall", "f1"]
    df = df[[c for c in cols if c in df.columns]]
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "multi_split_results.csv", index=False)

    numeric_cols = ["auc", "accuracy", "precision", "recall", "f1"]
    summary = df[numeric_cols].agg(["mean", "std"]).T
    summary.to_csv(results_dir / "multi_split_summary.csv")

    logger.info(f"Per-split results -> {results_dir / 'multi_split_results.csv'}")
    logger.info(f"Mean/std across splits -> {results_dir / 'multi_split_summary.csv'}")
    print(df)
    print("\nMean ± std across splits:")
    print(summary)
    return df


def build_parser():
    p = argparse.ArgumentParser(description="Train + evaluate across multiple train/test splits.")
    p.add_argument("--features-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["60_40", "70_30", "80_20"])
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--skip-optuna", action="store_true")
    p.add_argument("--optuna-trials", type=int, default=50)
    p.add_argument("--optuna-timeout", type=int, default=3600)
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.features_dir, args.splits, args.results_dir, args.models_dir,
        args.skip_optuna, args.optuna_trials, args.optuna_timeout, args.seed)
