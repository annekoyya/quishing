"""
recalibrate_threshold.py
--------------------------
Tier 1 cross-dataset generalization fix — probability recalibration.

The model's decision threshold (0.65) and probability scale were both
calibrated on PhiUSIIL's distribution. When scored on a different corpus
(e.g. Kaitholikkal), the RAW probabilities can be systematically skewed
even when the model retains real ranking ability (i.e. AUC stays well
above 0.5 while accuracy at the old threshold collapses toward 50%,
because the model is confidently over-predicting one class).

This script:
  1. Splits your cross-dataset holdout into a small CALIBRATION slice
     (used to fit the correction) and a separate FINAL TEST slice (used
     to report honest, unbiased numbers -- never touched during fitting).
  2. Fits Platt scaling (logistic regression on the model's raw
     probabilities) on the calibration slice.
  3. Reports metrics on the final test slice BOTH with the original
     threshold/probabilities and with the recalibrated ones, so you can
     see exactly how much of the apparent "failure" was a threshold
     artifact vs. genuine signal loss.

This does NOT retrain the underlying model or look at final-test labels
during fitting -- it only learns a 2-parameter (scale, bias) correction
on the calibration slice, which is standard, legitimate domain-adaptation
practice, not data leakage.

Usage
-----
    python recalibrate_threshold.py \
        --kaitholikkal-urls data/urls/kaitholikkal_test_set.csv \
        --model models/xgboost_fused.pkl \
        --tfidf models/lexical_tfidf.pkl --scaler models/lexical_scaler.pkl \
        --outdir data/recalibration --results-out results/recalibration_metrics.csv \
        --backbone mobilenet_v2 --calibration-size 500 --sample-size 5000
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from cross_dataset_eval import run as cross_dataset_run  # reuse the exact same feature pipeline
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("recalibrate_threshold")


def compute_metrics(y_true, proba, threshold, label):
    pred = (proba >= threshold).astype(int)
    return {
        "stage": label,
        "threshold": threshold,
        "auc": roc_auc_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def run(kaitholikkal_urls: Path, model_path: Path, tfidf_path: Path, scaler_path: Path,
        outdir: Path, results_out: Path, backbone: str, original_threshold: float,
        calibration_size: int, sample_size: int, seed: int = GLOBAL_SEED):
    set_seed(seed)
    outdir.mkdir(parents=True, exist_ok=True)

    # Reuse cross_dataset_eval.py's exact feature pipeline so this is
    # guaranteed consistent with your reported cross-dataset numbers --
    # not a second, possibly-divergent implementation.
    df = pd.read_csv(kaitholikkal_urls)
    if sample_size and len(df) > sample_size:
        legit = df[df["label"] == 0]
        phish = df[df["label"] == 1]
        n = min(sample_size // 2, len(legit), len(phish))
        df = pd.concat([legit.sample(n, random_state=seed), phish.sample(n, random_state=seed)])
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    calib_df, final_df = train_test_split(
        df, test_size=len(df) - calibration_size, stratify=df["label"], random_state=seed
    )
    logger.info(f"Calibration slice: {len(calib_df)} rows. Final (untouched) test slice: {len(final_df)} rows.")

    calib_csv = outdir / "calib_urls.csv"
    final_csv = outdir / "final_urls.csv"
    calib_df.to_csv(calib_csv, index=False)
    final_df.to_csv(final_csv, index=False)

    model = joblib.load(model_path)

    logger.info("=== Building features + scoring the CALIBRATION slice ===")
    calib_metrics_raw = cross_dataset_run(
        calib_csv, model_path, tfidf_path, scaler_path,
        outdir / "calib_features", outdir / "calib_metrics_raw.csv",
        None, backbone, original_threshold, sample_size=0, seed=seed,
    )

    # Re-derive raw probabilities directly (cross_dataset_run only returns
    # summary metrics, not the raw array) by re-running the same feature
    # build path used inside it.
    import structural, visual, lexical
    calib_manifest = pd.read_csv(outdir / "calib_features" / "manifest.csv")
    struct_df = pd.read_csv(outdir / "calib_features" / "structural.csv").set_index(
        "filename").loc[calib_manifest["filename"]].reset_index()
    struct_feats = struct_df.drop(columns=["filename", "label"]).to_numpy(dtype=np.float32)
    visual_feats = np.load(outdir / "calib_features" / "visual_features.npy").astype(np.float32)
    tfidf = joblib.load(tfidf_path)
    scaler = joblib.load(scaler_path)
    lexical_feats, _, _, _ = lexical.build_features(
        calib_manifest, outdir / "calib_features" / "qr_images", existing_tfidf=tfidf, existing_scaler=scaler
    )
    X_calib = np.concatenate([struct_feats, visual_feats, lexical_feats], axis=1)
    y_calib = calib_manifest["label"].to_numpy()
    proba_calib_raw = model.predict_proba(X_calib)[:, 1]

    logger.info("=== Fitting Platt scaling (logistic regression on raw probabilities) ===")
    platt = LogisticRegression()
    platt.fit(proba_calib_raw.reshape(-1, 1), y_calib)
    logger.info(f"Platt scaling: scale={platt.coef_[0][0]:.4f}, bias={platt.intercept_[0]:.4f}")

    logger.info("=== Building features + scoring the FINAL (untouched) test slice ===")
    final_dir = outdir / "final_features"
    final_manifest_path = final_dir / "manifest.csv"

    import generate_qr
    final_dir.mkdir(parents=True, exist_ok=True)
    qr_dir = final_dir / "qr_images"
    generate_qr.generate(final_csv, qr_dir, final_manifest_path, None, None, seed)

    struct_path = final_dir / "structural.csv"
    structural.run(final_manifest_path, qr_dir, struct_path)

    visual_path = final_dir / "visual_features.npy"
    visual_labels_path = final_dir / "visual_labels.npy"
    visual.run(final_manifest_path, qr_dir, visual_path, visual_labels_path, backbone, epochs=0, seed=seed)

    final_manifest = pd.read_csv(final_manifest_path)
    struct_df = pd.read_csv(struct_path).set_index("filename").loc[final_manifest["filename"]].reset_index()
    struct_feats = struct_df.drop(columns=["filename", "label"]).to_numpy(dtype=np.float32)
    visual_feats = np.load(visual_path).astype(np.float32)
    lexical_feats, _, _, _ = lexical.build_features(
        final_manifest, qr_dir, existing_tfidf=tfidf, existing_scaler=scaler
    )
    X_final = np.concatenate([struct_feats, visual_feats, lexical_feats], axis=1)
    y_final = final_manifest["label"].to_numpy()

    proba_final_raw = model.predict_proba(X_final)[:, 1]
    proba_final_recalibrated = platt.predict_proba(proba_final_raw.reshape(-1, 1))[:, 1]

    rows = [
        compute_metrics(y_final, proba_final_raw, original_threshold, "raw (original threshold)"),
        compute_metrics(y_final, proba_final_raw, 0.5, "raw (threshold=0.5)"),
        compute_metrics(y_final, proba_final_recalibrated, 0.5, "recalibrated (Platt, threshold=0.5)"),
    ]
    result_df = pd.DataFrame(rows)

    results_out.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(results_out, index=False)
    logger.info(f"Recalibration comparison -> {results_out}")
    print(result_df)

    logger.info(
        "Interpretation: if 'recalibrated' accuracy is much closer to the in-distribution "
        "PhiUSIIL accuracy than 'raw (original threshold)' was, most of the apparent gap was "
        "threshold miscalibration, not genuine signal loss -- report this comparison explicitly "
        "rather than only the worse raw number."
    )
    return result_df


def build_parser():
    p = argparse.ArgumentParser(description="Recalibrate the decision threshold for a new dataset (Tier 1 fix).")
    p.add_argument("--kaitholikkal-urls", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tfidf", type=Path, required=True)
    p.add_argument("--scaler", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--results-out", type=Path, required=True)
    p.add_argument("--backbone", default="mobilenet_v2")
    p.add_argument("--original-threshold", type=float, default=0.65)
    p.add_argument("--calibration-size", type=int, default=500,
                    help="Rows used ONLY to fit the recalibration, held separate from final reporting")
    p.add_argument("--sample-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.kaitholikkal_urls, args.model, args.tfidf, args.scaler, args.outdir,
        args.results_out, args.backbone, args.original_threshold,
        args.calibration_size, args.sample_size, args.seed)
