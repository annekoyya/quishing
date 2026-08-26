"""
cross_dataset_eval.py
----------------------
Item 5 — Cross-dataset generalizability evaluation.

Loads a trained model and applies it to a completely different held-out
URL set (your Kaitholikkal reservation from load_datasets.py's
--kaitholikkal-holdout), running that set through the SAME feature
pipeline (QR generation -> structural -> visual -> lexical -> fusion)
before scoring it with the model trained on PhiUSIIL.

This answers the reviewer question "does this generalize to unseen
data?" -- training-set performance alone cannot answer that.

IMPORTANT: this script does not re-fit anything. The TF-IDF vectorizer
and StandardScaler used for lexical features are loaded from the .pkl
files saved during your original training run, exactly as a deployed
model would use them on new, never-before-seen URLs.

Usage
-----
    python cross_dataset_eval.py \
        --kaitholikkal-urls data/urls/kaitholikkal_test_set.csv \
        --model models/xgboost_fused.pkl \
        --tfidf models/lexical_tfidf.pkl \
        --scaler models/lexical_scaler.pkl \
        --outdir data/cross_dataset \
        --results-out results/cross_dataset_metrics.csv \
        --compare-to results/final_metrics.csv \
        --backbone mobilenet_v2 \
        --sample-size 5000
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)

sys.path.append(str(Path(__file__).resolve().parent))
import generate_qr
import structural
import visual
import lexical
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("cross_dataset_eval")


def run(kaitholikkal_urls: Path, model_path: Path, tfidf_path: Path, scaler_path: Path,
        outdir: Path, results_out: Path, compare_to: Path, backbone: str,
        threshold: float, sample_size: int, seed: int = GLOBAL_SEED, predict_batch_size: int = 500):
    set_seed(seed)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(kaitholikkal_urls)
    assert {"url", "label"}.issubset(df.columns), "expects columns [url, label]"

    if sample_size and len(df) > sample_size:
        legit = df[df["label"] == 0]
        phish = df[df["label"] == 1]
        n = min(sample_size // 2, len(legit), len(phish))
        df = pd.concat([legit.sample(n, random_state=seed), phish.sample(n, random_state=seed)])
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        logger.info(f"Subsampled Kaitholikkal holdout to {len(df)} rows ({n}/{n} legit/phish) "
                     f"for tractable cross-dataset evaluation runtime.")

    tmp_url_csv = outdir / "kaitholikkal_sample.csv"
    df.to_csv(tmp_url_csv, index=False)

    logger.info("=== Generating QR codes for the Kaitholikkal holdout ===")
    manifest_path = outdir / "manifest.csv"
    qr_dir = outdir / "qr_images"
    generate_qr.generate(tmp_url_csv, qr_dir, manifest_path, None, None, seed)

    logger.info("=== Structural features ===")
    struct_path = outdir / "structural.csv"
    structural.run(manifest_path, qr_dir, struct_path)

    logger.info("=== Visual features ===")
    visual_path = outdir / "visual_features.npy"
    visual_labels_path = outdir / "visual_labels.npy"
    visual.run(manifest_path, qr_dir, visual_path, visual_labels_path, backbone, epochs=0, seed=seed)

    logger.info("=== Lexical features (using SAVED TF-IDF/scaler, no re-fitting) ===")
    manifest = pd.read_csv(manifest_path)
    decoded_urls, has_lexical, decode_rate = lexical.decode_all(manifest, qr_dir)
    tfidf = joblib.load(tfidf_path)
    scaler = joblib.load(scaler_path)
    lexical_feats, _, _, _ = lexical.build_features(
        manifest, qr_dir, existing_tfidf=tfidf, existing_scaler=scaler
    )

    logger.info("=== Fusing branches ===")
    struct_df = pd.read_csv(struct_path).set_index("filename").loc[manifest["filename"]].reset_index()
    struct_feats = struct_df.drop(columns=["filename", "label"]).to_numpy(dtype=np.float32)
    visual_feats = np.load(visual_path).astype(np.float32)
    labels = manifest["label"].to_numpy()

    fused = np.concatenate([struct_feats, visual_feats, lexical_feats], axis=1)
    logger.info(f"Cross-dataset fused feature shape: {fused.shape}")

    logger.info("=== Scoring with the trained model (no re-fitting) ===")
    model = joblib.load(model_path)
    if fused.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Feature dimension mismatch: model expects {model.n_features_in_}, "
            f"Kaitholikkal produced {fused.shape[1]}. Did you use the same --backbone "
            f"as the model was trained with?"
        )

    # Force single-threaded, chunked prediction rather than one big
    # multi-threaded predict_proba() call over the whole array. Scoring
    # thousands of rows x thousands of columns in one shot with XGBoost's
    # internal thread pool is a plausible segfault trigger on
    # memory-constrained machines -- chunking keeps peak memory low and
    # avoids the large parallel prediction entirely. This trades a little
    # speed for reliability, which is the right trade for a one-off
    # evaluation script.
    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass  # not all model types expose n_jobs; harmless if so

    predict_batch_size = predict_batch_size
    proba_chunks = []
    for start in range(0, fused.shape[0], predict_batch_size):
        chunk = fused[start:start + predict_batch_size]
        proba_chunks.append(model.predict_proba(chunk)[:, 1])
    proba = np.concatenate(proba_chunks)
    pred = (proba >= threshold).astype(int)

    metrics = {
        "dataset": "Kaitholikkal (cross-dataset)",
        "n_samples": len(labels),
        "auc": roc_auc_score(labels, proba),
        "accuracy": accuracy_score(labels, pred),
        "precision": precision_score(labels, pred, zero_division=0),
        "recall": recall_score(labels, pred, zero_division=0),
        "f1": f1_score(labels, pred, zero_division=0),
        "decode_rate": decode_rate,
    }
    logger.info(f"Cross-dataset (Kaitholikkal) metrics: {metrics}")

    results_out.parent.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame([metrics])

    if compare_to is not None and compare_to.exists():
        try:
            phiusiil_df = pd.read_csv(compare_to)
            phiusiil_row = phiusiil_df.iloc[0].to_dict()
            phiusiil_row["dataset"] = "PhiUSIIL (in-distribution)"
            comparison = pd.DataFrame([phiusiil_row, metrics])
            comparison.to_csv(results_out, index=False)
            logger.info(f"Side-by-side PhiUSIIL vs Kaitholikkal comparison -> {results_out}")
            print(comparison)
        except Exception as e:
            logger.warning(f"Could not merge with {compare_to}: {e}. Saving Kaitholikkal metrics alone.")
            result_df.to_csv(results_out, index=False)
    else:
        result_df.to_csv(results_out, index=False)

    logger.info(f"Cross-dataset metrics -> {results_out}")
    return metrics


def build_parser():
    p = argparse.ArgumentParser(description="Evaluate a trained model on the held-out Kaitholikkal dataset.")
    p.add_argument("--kaitholikkal-urls", type=Path, required=True,
                    help="CSV with [url, label], e.g. data/urls/kaitholikkal_test_set.csv")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tfidf", type=Path, required=True)
    p.add_argument("--scaler", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--results-out", type=Path, required=True)
    p.add_argument("--compare-to", type=Path, default=None,
                    help="Optional: an existing final_metrics.csv row to compare against")
    p.add_argument("--backbone", default="mobilenet_v2",
                    help="MUST match the backbone the model was trained with")
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--sample-size", type=int, default=5000,
                    help="Subsample the holdout for tractable runtime; set 0 to use all rows")
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    p.add_argument("--predict-batch-size", type=int, default=500,
                    help="Rows scored per predict_proba() call. Lower this (e.g. 100 or 50) "
                         "if scoring segfaults/crashes on memory-constrained machines.")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.kaitholikkal_urls, args.model, args.tfidf, args.scaler, args.outdir,
        args.results_out, args.compare_to, args.backbone, args.threshold,
        args.sample_size, args.seed, args.predict_batch_size)
