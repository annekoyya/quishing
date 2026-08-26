"""
train.py
--------
Phase 4 — Model training.

  4.1 Ablation study: train XGBoost on all 7 branch-combinations
      (structural / visual / lexical / pairs / all three fused).
  4.2 Hyperparameter tuning with Optuna on the full fused config.
  4.3 Train the final model with the best params, plus optional
      comparison models (Random Forest, LightGBM) on the fused space.

Usage
-----
    python train.py --features-dir data/features --split 70_30 \
                     --results-dir results --models-dir models \
                     --optuna-trials 50 --optuna-timeout 3600
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("train")

# The 7 ablation configs, defined by which branches are included.
ABLATION_CONFIGS = {
    "1_structural_only": ["structural"],
    "2_visual_only": ["visual"],
    "3_lexical_only": ["lexical"],
    "4_structural_visual": ["structural", "visual"],
    "5_structural_lexical": ["structural", "lexical"],
    "6_visual_lexical": ["visual", "lexical"],
    "7_all_fused": ["structural", "visual", "lexical"],  # proposed model
}


def load_split(features_dir: Path, split_tag: str):
    data = np.load(features_dir / f"split_{split_tag}.npz")
    boundaries = np.load(features_dir / "branch_boundaries.npy", allow_pickle=True).item()
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"], boundaries


def slice_branches(X: np.ndarray, boundaries: dict, branches: list) -> np.ndarray:
    parts = []
    for b in branches:
        start, end = boundaries[b]
        parts.append(X[:, start:end])
    return np.concatenate(parts, axis=1)


def evaluate_preds(y_true, y_pred, y_proba) -> dict:
    return {
        "auc": roc_auc_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


# ----------------------------------------------------------------------
# 4.1 Ablation study
# ----------------------------------------------------------------------
def run_ablation(X_train, X_test, y_train, y_test, boundaries, results_dir: Path, seed=GLOBAL_SEED):
    configs = dict(ABLATION_CONFIGS)
    if "evasion" in boundaries:
        # Item 8 -- if the evasion branch was fused in, add an 8th config
        # showing whether it helps beyond the proposal-exact 7 configs.
        # This never runs (and never appears in ablation_results.csv) for
        # a standard run without --evasion passed to fusion.py.
        configs["8_all_plus_evasion"] = ["structural", "visual", "lexical", "evasion"]

    rows = []
    for name, branches in configs.items():
        Xtr = slice_branches(X_train, boundaries, branches)
        Xte = slice_branches(X_test, boundaries, branches)

        model = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=seed, n_jobs=-1,
        )
        model.fit(Xtr, y_train)
        proba = model.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = evaluate_preds(y_test, pred, proba)
        metrics["config"] = name
        metrics["dims"] = Xtr.shape[1]
        rows.append(metrics)
        logger.info(f"{name} (dims={Xtr.shape[1]}): AUC={metrics['auc']:.4f} "
                    f"Acc={metrics['accuracy']:.4f} F1={metrics['f1']:.4f}")

    df = pd.DataFrame(rows)[["config", "dims", "auc", "accuracy", "precision", "recall", "f1"]]
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "ablation_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(df["config"], df["auc"], color="#4C72B0")
    ax.set_ylabel("AUC")
    ax.set_title("Ablation study: AUC across 7 feature configurations")
    ax.set_ylim(0.5, 1.0)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(results_dir / "ablation_auc_bar.png", dpi=150)
    plt.close(fig)

    logger.info(f"Ablation results -> {results_dir / 'ablation_results.csv'}")
    return df


# ----------------------------------------------------------------------
# 4.2 Optuna hyperparameter tuning (Config 7: all fused)
# ----------------------------------------------------------------------
def run_optuna(X_train, y_train, models_dir: Path, results_dir: Path,
                n_trials=50, timeout=3600, seed=GLOBAL_SEED):
    import optuna
    from optuna.pruners import MedianPruner

    set_seed(seed)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            # L1/L2 regularization -- NOT in the original search space, and
            # NOT set explicitly anywhere else either, meaning every prior
            # tuned model used XGBoost's bare defaults (reg_alpha=0,
            # reg_lambda=1) with no actual search over how much regularization
            # helps. Added specifically to give Optuna room to find a more
            # conservative, less training-set-specific model if one exists.
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        aucs = []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
            model = XGBClassifier(
                **params, eval_metric="logloss", random_state=seed, n_jobs=-1,
            )
            model.fit(X_train[tr_idx], y_train[tr_idx])
            proba = model.predict_proba(X_train[va_idx])[:, 1]
            aucs.append(roc_auc_score(y_train[va_idx], proba))

            trial.report(np.mean(aucs), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(aucs))

    pruner = MedianPruner(n_warmup_steps=5, n_startup_trials=10)
    study = optuna.create_study(direction="maximize", pruner=pruner,
                                 sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    logger.info(f"Best AUC (5-fold CV): {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=2)

    try:
        fig = optuna.visualization.matplotlib.plot_optimization_history(study)
        fig.figure.savefig(results_dir / "optuna_history.png", dpi=150)
        plt.close(fig.figure)
    except Exception as e:
        logger.warning(f"Could not plot optuna history: {e}")

    return study.best_params


# ----------------------------------------------------------------------
# 4.3 Final model + comparison models
# ----------------------------------------------------------------------
def train_final(X_train, X_test, y_train, y_test, best_params: dict,
                 models_dir: Path, results_dir: Path, seed=GLOBAL_SEED):
    from sklearn.model_selection import train_test_split as tts
    import time

    # carve a small validation slice out of train for early stopping
    X_tr, X_val, y_tr, y_val = tts(X_train, y_train, test_size=0.1,
                                    stratify=y_train, random_state=seed)

    model = XGBClassifier(
        **best_params, eval_metric="logloss", random_state=seed, n_jobs=-1,
        early_stopping_rounds=10,
    )
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.perf_counter() - t0

    joblib.dump(model, models_dir / "xgboost_fused.pkl")
    logger.info(f"Saved final model -> {models_dir / 'xgboost_fused.pkl'} (train time: {train_time:.2f}s)")

    t0 = time.perf_counter()
    proba = model.predict_proba(X_test)[:, 1]
    infer_time = time.perf_counter() - t0
    per_sample_ms = (infer_time / len(X_test)) * 1000

    pred = (proba >= 0.5).astype(int)
    metrics = evaluate_preds(y_test, pred, proba)
    metrics["train_time_s"] = train_time
    metrics["inference_ms_per_sample"] = per_sample_ms
    logger.info(f"Final XGBoost (fused): {metrics}")

    # --- Optional comparison models on the same fused space ---
    comparisons = {"XGBoost (fused, tuned)": metrics}

    def _timed_fit_eval(clf, name, model_out_path=None):
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t_train = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = clf.predict_proba(X_test)[:, 1]
        t_infer_ms = (time.perf_counter() - t0) / len(X_test) * 1000
        pred = (proba >= 0.5).astype(int)
        m = evaluate_preds(y_test, pred, proba)
        m["train_time_s"] = t_train
        m["inference_ms_per_sample"] = t_infer_ms
        comparisons[name] = m
        if model_out_path:
            joblib.dump(clf, model_out_path)
        return clf

    rf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=seed, n_jobs=-1)
    _timed_fit_eval(rf, "Random Forest (fused)", models_dir / "random_forest_fused.pkl")

    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=1000, random_state=seed)
    _timed_fit_eval(lr, "Logistic Regression (fused)", models_dir / "logistic_regression_fused.pkl")

    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(n_estimators=300, random_state=seed, n_jobs=-1, verbosity=-1)
        _timed_fit_eval(lgbm, "LightGBM (fused)", models_dir / "lightgbm_fused.pkl")
    except ImportError:
        logger.warning("lightgbm not installed; skipping LightGBM comparison.")

    try:
        from catboost import CatBoostClassifier
        cat = CatBoostClassifier(iterations=300, random_seed=seed, verbose=False)
        _timed_fit_eval(cat, "CatBoost (fused)")
        cat.save_model(str(models_dir / "catboost_fused.cbm"))
    except ImportError:
        logger.warning("catboost not installed; skipping CatBoost comparison.")

    comp_df = pd.DataFrame(comparisons).T
    comp_df.to_csv(results_dir / "model_comparison.csv")
    logger.info(f"Model comparison -> {results_dir / 'model_comparison.csv'}")

    return model, comp_df


def build_parser():
    p = argparse.ArgumentParser(description="Train XGBoost quishing detector (ablation + tuning).")
    p.add_argument("--features-dir", type=Path, required=True)
    p.add_argument("--split", default="70_30", help="Split tag matching split_<tag>.npz, e.g. 70_30")
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--optuna-trials", type=int, default=50)
    p.add_argument("--optuna-timeout", type=int, default=3600)
    p.add_argument("--skip-optuna", action="store_true",
                    help="Use default XGBoost params instead of running the Optuna search")
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    set_seed(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, boundaries = load_split(args.features_dir, args.split)

    logger.info("=== Phase 4.1: Ablation study ===")
    ablation_df = run_ablation(X_train, X_test, y_train, y_test, boundaries, args.results_dir, args.seed)

    logger.info("=== Phase 4.2: Optuna hyperparameter tuning (Config 7) ===")
    if args.skip_optuna:
        best_params = {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1,
                        # More conservative defaults than bare XGBoost defaults, used any time
                        # --skip-optuna is passed (i.e. every run so far in this project). Lower
                        # max_depth, added gamma/min_child_weight floor, and non-zero L1/L2 reg
                        # bias this fallback toward a less training-set-specific model, since it
                        # is NOT search-tuned like the real Optuna path is.
                        "subsample": 0.8, "colsample_bytree": 0.8, "gamma": 1.0,
                        "min_child_weight": 3, "reg_alpha": 0.1, "reg_lambda": 1.0}
    else:
        best_params = run_optuna(X_train, y_train, args.models_dir, args.results_dir,
                                  args.optuna_trials, args.optuna_timeout, args.seed)

    logger.info("=== Phase 4.3: Train final model ===")
    train_final(X_train, X_test, y_train, y_test, best_params, args.models_dir, args.results_dir, args.seed)
