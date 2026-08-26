"""
evaluate.py
-----------
Phase 5 — Evaluation of the final fused XGBoost model.

  5.1 Standard metrics at threshold 0.65, for both 70/30 and 80/20 splits.
  5.2 Visualizations: confusion matrix, ROC curve, PR curve, ablation bar
      chart (re-used from train.py output), feature importance.
  5.3 Explainability: gain-based feature importance mapped back to named
      features, top-3 contributing features per sample, optional SHAP.
  5.4 Threshold analysis: metric-vs-threshold curve, justification for 0.65.
  5.5 Baseline comparison: Config 1 (structural-only, i.e. QRiS replication)
      vs Config 7 (fused, proposed).

Usage
-----
    python evaluate.py --features-dir data/features \
                        --models-dir models --results-dir results \
                        --splits 70_30 80_20 --threshold 0.65 --shap
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger  # noqa: E402
from train import load_split, slice_branches, ABLATION_CONFIGS  # noqa: E402

logger = get_logger("evaluate")


def load_feature_names(features_dir: Path) -> list:
    with open(features_dir / "feature_names.txt") as f:
        return [line.strip() for line in f if line.strip()]


# ----------------------------------------------------------------------
# 5.1 Standard metrics
# ----------------------------------------------------------------------
def compute_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "auc": roc_auc_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


# ----------------------------------------------------------------------
# 5.2 Visualizations
# ----------------------------------------------------------------------
def make_plots(y_true, proba, threshold: float, results_dir: Path, tag: str):
    pred = (proba >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 5))
    cm = confusion_matrix(y_true, pred)
    ConfusionMatrixDisplay(cm, display_labels=["legit", "phish"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({tag}, thr={threshold})")
    fig.tight_layout()
    fig.savefig(results_dir / f"confusion_matrix_{tag}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_true, proba, ax=ax)
    ax.set_title(f"ROC Curve ({tag})")
    fig.tight_layout()
    fig.savefig(results_dir / f"roc_curve_{tag}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    PrecisionRecallDisplay.from_predictions(y_true, proba, ax=ax)
    ax.set_title(f"Precision-Recall Curve ({tag})")
    fig.tight_layout()
    fig.savefig(results_dir / f"pr_curve_{tag}.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names: list, results_dir: Path, top_n: int = 20):
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")  # keys like 'f123'

    named_scores = {}
    for k, v in gain_scores.items():
        idx = int(k[1:])
        name = feature_names[idx] if idx < len(feature_names) else k
        named_scores[name] = v

    top = sorted(named_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    names, scores = zip(*top) if top else ([], [])

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(names[::-1], scores[::-1], color="#55A868")
    ax.set_xlabel("Gain")
    ax.set_title(f"Top {top_n} Feature Importances (Gain)")
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    return named_scores


# ----------------------------------------------------------------------
# 5.3 Explainability
# ----------------------------------------------------------------------
def per_sample_top_features(model, X_test, feature_names: list, n_samples: int = 10, top_k: int = 3):
    """Print top-3 contributing features per prediction using gain-weighted
    feature values as a lightweight proxy (fast, no extra dependency)."""
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    gain_by_idx = {int(k[1:]): v for k, v in gain_scores.items()}

    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)

    rows = []
    for i in sample_idx:
        x = X_test[i]
        contributions = {j: abs(x[j]) * gain_by_idx.get(j, 0.0) for j in gain_by_idx}
        top = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        top_named = [(feature_names[j] if j < len(feature_names) else f"f{j}", round(float(val), 4)) for j, val in top]
        rows.append({"sample_index": int(i), "top_features": top_named})
    return rows


def run_shap(model, X_train, X_test, feature_names: list, results_dir: Path, n_background: int = 200):
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed; skipping SHAP explainability. `pip install shap`.")
        return None

    explainer = shap.TreeExplainer(model)
    sample = X_test[: min(500, len(X_test))]
    shap_values = explainer.shap_values(sample)

    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, sample, feature_names=feature_names, show=False, max_display=20)
    fig.tight_layout()
    fig.savefig(results_dir / "shap_summary.png", dpi=150)
    plt.close(fig)
    logger.info(f"SHAP summary plot -> {results_dir / 'shap_summary.png'}")
    return shap_values


# ----------------------------------------------------------------------
# 5.4 Threshold analysis
# ----------------------------------------------------------------------
def threshold_analysis(y_true, proba, results_dir: Path, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.1, 0.91, 0.05)  # widened per item 13 (was 0.5-0.9)

    rows = []
    for t in thresholds:
        rows.append(compute_metrics(y_true, proba, float(t)))
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "threshold_analysis.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    for col in ["accuracy", "precision", "recall", "f1"]:
        ax.plot(df["threshold"], df[col], marker="o", label=col)
    ax.axvline(0.65, color="gray", linestyle="--", label="chosen threshold (0.65)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Metric vs. Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "threshold_vs_metrics.png", dpi=150)
    plt.close(fig)

    logger.info("Threshold analysis (0.65 is chosen as the operating point because it "
                "maximizes recall — catching more phishing QR codes — while keeping "
                "precision/false-positive rate acceptable; see threshold_vs_metrics.png "
                "to confirm this holds for your actual data before writing it into the paper).")
    return df


def find_optimal_thresholds(y_true, proba, results_dir: Path):
    """Item 13 — Precision-recall tradeoff and optimal-threshold search.
    Finds (a) the threshold maximizing F1, and (b) the threshold that
    minimizes |precision - recall| (a balanced operating point), scanning
    a fine grid rather than the coarse 0.05-step grid used for the plot."""
    from sklearn.metrics import precision_recall_curve

    precisions, recalls, pr_thresholds = precision_recall_curve(y_true, proba)
    # precision_recall_curve returns len(thresholds) = len(precisions) - 1
    f1s = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_f1_idx = int(np.argmax(f1s))
    best_f1_threshold = float(pr_thresholds[best_f1_idx])

    balance_diff = np.abs(precisions[:-1] - recalls[:-1])
    balanced_idx = int(np.argmin(balance_diff))
    balanced_threshold = float(pr_thresholds[balanced_idx])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recalls, precisions, color="#4C72B0")
    ax.scatter([recalls[best_f1_idx]], [precisions[best_f1_idx]], color="#C44E52", zorder=5,
               label=f"Best F1 @ thr={best_f1_threshold:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall tradeoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "precision_recall_tradeoff.png", dpi=150)
    plt.close(fig)

    result = {
        "best_f1_threshold": best_f1_threshold,
        "best_f1_score": float(f1s[best_f1_idx]),
        "balanced_threshold": balanced_threshold,
        "balanced_precision": float(precisions[balanced_idx]),
        "balanced_recall": float(recalls[balanced_idx]),
    }
    with open(results_dir / "optimal_thresholds.json", "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Optimal thresholds: {result}")
    return result


# ----------------------------------------------------------------------
# 5.6 LaTeX table export (item 15)
# ----------------------------------------------------------------------
def export_latex_table(df: pd.DataFrame, results_dir: Path, filename: str, caption: str, label: str):
    """Export any results DataFrame as a publication-ready LaTeX table."""
    latex = df.to_latex(index=False, float_format="%.4f", caption=caption, label=label,
                          escape=True, column_format="l" + "c" * (len(df.columns) - 1))
    out_path = results_dir / filename
    with open(out_path, "w") as f:
        f.write(latex)
    logger.info(f"LaTeX table -> {out_path}")
    return out_path


# ----------------------------------------------------------------------
# 5.5 Baseline comparison (Config 1 vs Config 7)
# ----------------------------------------------------------------------
def baseline_comparison(X_train, X_test, y_train, y_test, boundaries, threshold: float, seed=42):
    from xgboost import XGBClassifier

    rows = {}
    for name, cfg_key in [("Baseline (QRiS, structural-only)", "1_structural_only"),
                           ("Ours (tri-modal fused)", "7_all_fused")]:
        branches = ABLATION_CONFIGS[cfg_key]
        Xtr = slice_branches(X_train, boundaries, branches)
        Xte = slice_branches(X_test, boundaries, branches)
        model = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                               eval_metric="logloss", random_state=seed, n_jobs=-1)
        model.fit(Xtr, y_train)
        proba = model.predict_proba(Xte)[:, 1]
        rows[name] = compute_metrics(y_test, proba, threshold)

    df = pd.DataFrame(rows).T
    return df


# ----------------------------------------------------------------------
def run(features_dir: Path, models_dir: Path, results_dir: Path,
        splits: list, threshold: float, do_shap: bool):
    results_dir.mkdir(parents=True, exist_ok=True)
    feature_names = load_feature_names(features_dir)
    model = joblib.load(models_dir / "xgboost_fused.pkl")

    all_split_metrics = {}
    for split_tag in splits:
        logger.info(f"=== Evaluating split {split_tag} ===")
        X_train, X_test, y_train, y_test, boundaries = load_split(features_dir, split_tag)

        proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, proba, threshold)
        all_split_metrics[split_tag] = metrics
        logger.info(f"{split_tag}: {metrics}")

        make_plots(y_test, proba, threshold, results_dir, split_tag)
        threshold_analysis(y_test, proba, results_dir)
        find_optimal_thresholds(y_test, proba, results_dir)

        if split_tag == splits[0]:
            # feature importance / explainability / baseline comparison
            # computed once, on the primary split
            named_scores = plot_feature_importance(model, feature_names, results_dir)
            top_feats = per_sample_top_features(model, X_test, feature_names)
            with open(results_dir / "per_sample_explanations.json", "w") as f:
                json.dump(top_feats, f, indent=2)

            if do_shap:
                run_shap(model, X_train, X_test, feature_names, results_dir)

            comp_df = baseline_comparison(X_train, X_test, y_train, y_test, boundaries, threshold)
            comp_df.to_csv(results_dir / "baseline_vs_ours.csv")
            logger.info(f"Baseline comparison:\n{comp_df}")

    final_df = pd.DataFrame(all_split_metrics).T
    final_df.to_csv(results_dir / "final_metrics.csv")
    logger.info(f"Final metrics across splits -> {results_dir / 'final_metrics.csv'}")
    return final_df


def build_parser():
    p = argparse.ArgumentParser(description="Evaluate the trained quishing detector.")
    p.add_argument("--features-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["70_30", "80_20"])
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--shap", action="store_true")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.features_dir, args.models_dir, args.results_dir, args.splits, args.threshold, args.shap)
