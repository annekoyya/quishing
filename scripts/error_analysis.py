"""
error_analysis.py
------------------
Item 10 — Error analysis: examine what the model gets wrong, not just
the aggregate metrics.

Produces:
  - A CSV of every misclassified test sample (filename, true label,
    predicted probability, predicted label, error type FP/FN)
  - Per-feature mean comparison: correct vs incorrect predictions, to
    surface which features look different on errors
  - A confusion matrix with percentages (not just raw counts)
  - Gain-weighted "what pushed this wrong" explanation for the worst
    N errors (highest-confidence mistakes), reusing the same lightweight
    proxy approach as evaluate.py's per-sample explanations

Usage
-----
    python error_analysis.py --features-dir data/features --split 70_30 \
        --model models/xgboost_fused.pkl --manifest data/qr_images/manifest.csv \
        --results-dir results --threshold 0.65
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from train import load_split  # noqa: E402
from utils import get_logger  # noqa: E402

logger = get_logger("error_analysis")


def load_feature_names(features_dir: Path) -> list:
    with open(features_dir / "feature_names.txt") as f:
        return [line.strip() for line in f if line.strip()]


def confusion_with_percentages(y_true, y_pred, results_dir: Path):
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    total = tn + fp + fn + tp

    fig, ax = plt.subplots(figsize=(5, 5))
    matrix = np.array([[tn, fp], [fn, tp]])
    im = ax.imshow(matrix, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            count = matrix[i, j]
            pct = count / total * 100 if total else 0
            ax.text(j, i, f"{labels[i][j]}\n{count} ({pct:.1f}%)",
                    ha="center", va="center", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["legit", "phish"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["legit", "phish"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix with percentages")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix_detailed.png", dpi=150)
    plt.close(fig)

    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "FP_rate": fp / (fp + tn) if (fp + tn) else 0.0,
            "FN_rate": fn / (fn + tp) if (fn + tp) else 0.0}


def feature_comparison(X_test, y_true, y_pred, feature_names, results_dir: Path, top_n: int = 20):
    """Compare mean feature values between correctly and incorrectly
    classified samples -- large gaps suggest features the model is
    being misled by (or that the errors cluster in a particular
    feature regime)."""
    correct_mask = y_true == y_pred
    if correct_mask.sum() == 0 or (~correct_mask).sum() == 0:
        logger.warning("No errors (or no correct predictions) -- skipping feature comparison.")
        return None

    correct_mean = X_test[correct_mask].mean(axis=0)
    incorrect_mean = X_test[~correct_mask].mean(axis=0)
    diff = np.abs(correct_mean - incorrect_mean)

    top_idx = np.argsort(diff)[::-1][:top_n]
    rows = [{
        "feature": feature_names[i] if i < len(feature_names) else f"f{i}",
        "mean_when_correct": correct_mean[i],
        "mean_when_wrong": incorrect_mean[i],
        "abs_diff": diff[i],
    } for i in top_idx]

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "error_feature_comparison.csv", index=False)
    logger.info(f"Top feature differences between correct/incorrect predictions -> "
                f"{results_dir / 'error_feature_comparison.csv'}")
    return df


def worst_errors(X_test, y_true, proba, model, feature_names, filenames, top_n: int = 15):
    """The highest-confidence WRONG predictions -- these are the most
    informative errors: cases where the model was very sure and still
    wrong, as opposed to borderline cases near the threshold."""
    pred = (proba >= 0.5).astype(int)
    wrong_mask = pred != y_true
    if wrong_mask.sum() == 0:
        return pd.DataFrame()

    confidence = np.abs(proba - 0.5)  # distance from decision boundary
    wrong_idx = np.where(wrong_mask)[0]
    wrong_conf = confidence[wrong_idx]
    ranked = wrong_idx[np.argsort(wrong_conf)[::-1][:top_n]]

    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    gain_by_idx = {int(k[1:]): v for k, v in gain_scores.items()}

    rows = []
    for i in ranked:
        x = X_test[i]
        contributions = {j: abs(x[j]) * gain_by_idx.get(j, 0.0) for j in gain_by_idx}
        top_feats = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)[:3]
        top_named = [feature_names[j] if j < len(feature_names) else f"f{j}" for j, _ in top_feats]
        rows.append({
            "filename": filenames[i] if filenames is not None else i,
            "true_label": int(y_true[i]),
            "predicted_proba": float(proba[i]),
            "error_type": "false_positive" if y_true[i] == 0 else "false_negative",
            "top_contributing_features": ", ".join(top_named),
        })
    return pd.DataFrame(rows)


def run(features_dir: Path, split: str, model_path: Path, results_dir: Path,
        threshold: float, manifest_path: Path = None):
    results_dir.mkdir(parents=True, exist_ok=True)
    _, X_test, _, y_test, _ = load_split(features_dir, split)
    model = joblib.load(model_path)
    feature_names = load_feature_names(features_dir)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    logger.info("=== Confusion matrix with percentages ===")
    cm_stats = confusion_with_percentages(y_test, pred, results_dir)
    logger.info(cm_stats)

    logger.info("=== Feature comparison: correct vs incorrect ===")
    feature_comparison(X_test, y_test, pred, feature_names, results_dir)

    logger.info("=== Worst (highest-confidence) errors ===")
    filenames = None
    if manifest_path is not None and manifest_path.exists():
        # NOTE: filenames here correspond to the ORIGINAL manifest order,
        # not directly to the test-split row order (splits are shuffled).
        # This column is a best-effort label for readability; treat the
        # numeric index as authoritative if you need to trace a sample
        # back to fusion.py's split_*_idx.npy files.
        manifest = pd.read_csv(manifest_path)
        filenames = manifest["filename"].to_numpy()

    worst_df = worst_errors(X_test, y_test, proba, model, feature_names, filenames)
    worst_df.to_csv(results_dir / "worst_errors.csv", index=False)
    logger.info(f"Worst errors -> {results_dir / 'worst_errors.csv'}")

    # Full misclassification list
    wrong_mask = pred != y_test
    all_errors = pd.DataFrame({
        "true_label": y_test[wrong_mask],
        "predicted_proba": proba[wrong_mask],
        "predicted_label": pred[wrong_mask],
        "error_type": np.where(y_test[wrong_mask] == 0, "false_positive", "false_negative"),
    })
    all_errors.to_csv(results_dir / "all_misclassified.csv", index=False)
    logger.info(f"{len(all_errors)}/{len(y_test)} misclassified -> "
                f"{results_dir / 'all_misclassified.csv'}")

    return cm_stats


def build_parser():
    p = argparse.ArgumentParser(description="Error analysis on a trained model's test predictions.")
    p.add_argument("--features-dir", type=Path, required=True)
    p.add_argument("--split", default="70_30")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--manifest", type=Path, default=None,
                    help="Optional: manifest.csv for best-effort filename labeling")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.features_dir, args.split, args.model, args.results_dir, args.threshold, args.manifest)
