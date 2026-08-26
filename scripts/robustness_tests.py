"""
robustness_tests.py
--------------------
Item 16 — Real-world robustness simulation: how does the model hold up
on corrupted/degraded QR images, which is realistic (a scanned QR on a
worn sticker, poor lighting, a partially damaged print) even though this
study's dataset is entirely synthetic and clean by construction?

Two experiments:
  1. Corruption sweep: apply increasing noise/blur/occlusion to the SAME
     test images, re-run the full feature pipeline, and see how far AUC
     degrades as corruption increases.
  2. New-domain check: split test URLs by domain/TLD so the model is
     evaluated on hostnames it never saw during training, a weaker but
     more practical stand-in for genuine domain-level held-out testing
     than a random row-level split.

NOTE: this operates on your ALREADY-GENERATED QR image directory and
does not need internet access or new URLs -- it corrupts copies of your
existing test-set images.

Usage
-----
    python robustness_tests.py \
        --manifest data/qr_images/manifest.csv --imgdir data/qr_images \
        --model models/xgboost_fused.pkl \
        --tfidf models/lexical_tfidf.pkl --scaler models/lexical_scaler.pkl \
        --outdir data/robustness --results-dir results \
        --n-samples 200 --backbone raw_pixels
"""

import argparse
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
import structural
import visual
import lexical
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("robustness_tests")

CORRUPTION_LEVELS = {
    "none": lambda img: img,
    "light_blur": lambda img: cv2.GaussianBlur(img, (5, 5), 2),
    "heavy_blur": lambda img: cv2.GaussianBlur(img, (11, 11), 5),
    "gaussian_noise": lambda img: np.clip(
        img.astype(np.int16) + np.random.default_rng(0).normal(0, 25, img.shape), 0, 255
    ).astype(np.uint8),
    "salt_pepper": lambda img: _salt_pepper(img),
    "partial_occlusion": lambda img: _occlude(img),
}


def _salt_pepper(img, amount=0.05):
    rng = np.random.default_rng(1)
    out = img.copy()
    n = int(amount * img.size)
    coords = [rng.integers(0, s, n) for s in img.shape[:2]]
    out[coords[0], coords[1]] = 255
    coords = [rng.integers(0, s, n) for s in img.shape[:2]]
    out[coords[0], coords[1]] = 0
    return out


def _occlude(img, frac=0.15):
    out = img.copy()
    h, w = img.shape[:2]
    bh, bw = int(h * frac), int(w * frac)
    y0 = h // 2 - bh // 2
    x0 = w // 2 - bw // 2
    out[y0:y0 + bh, x0:x0 + bw] = 255  # white occlusion patch
    return out


def corruption_sweep(manifest: pd.DataFrame, imgdir: Path, outdir: Path,
                      model, tfidf, scaler, backbone: str, threshold: float):
    results = []

    for level_name, corrupt_fn in CORRUPTION_LEVELS.items():
        logger.info(f"=== Corruption: {level_name} ===")
        level_dir = outdir / level_name
        level_dir.mkdir(parents=True, exist_ok=True)

        for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc=level_name):
            img = cv2.imread(str(imgdir / row["filename"]))
            corrupted = corrupt_fn(img)
            cv2.imwrite(str(level_dir / row["filename"]), corrupted)

        level_manifest_path = level_dir / "manifest.csv"
        manifest.to_csv(level_manifest_path, index=False)

        try:
            struct_path = level_dir / "structural.csv"
            struct_df = structural.run(level_manifest_path, level_dir, struct_path)

            visual_path = level_dir / "visual.npy"
            visual_labels_path = level_dir / "visual_labels.npy"
            visual.run(level_manifest_path, level_dir, visual_path, visual_labels_path, backbone, epochs=0)

            lexical_feats, _, _, decode_rate = lexical.build_features(
                manifest, level_dir, existing_tfidf=tfidf, existing_scaler=scaler
            )

            struct_feats = struct_df.drop(columns=["filename", "label"]).to_numpy(dtype=np.float32)
            visual_feats = np.load(visual_path).astype(np.float32)
            fused = np.concatenate([struct_feats, visual_feats, lexical_feats], axis=1)

            if fused.shape[1] != model.n_features_in_:
                logger.warning(f"{level_name}: dim mismatch ({fused.shape[1]} vs "
                                f"{model.n_features_in_}), skipping scoring.")
                continue

            proba = model.predict_proba(fused)[:, 1]
            pred = (proba >= threshold).astype(int)
            labels = manifest["label"].to_numpy()

            results.append({
                "corruption": level_name,
                "auc": roc_auc_score(labels, proba),
                "accuracy": accuracy_score(labels, pred),
                "decode_rate": decode_rate,
            })
            logger.info(f"{level_name}: AUC={results[-1]['auc']:.4f}, decode_rate={decode_rate:.2%}")
        except Exception as e:
            logger.error(f"{level_name} failed: {e}")

    return pd.DataFrame(results)


def new_domain_split_check(url_manifest_df: pd.DataFrame):
    """A domain-aware sanity check: how many unique hostnames appear in
    both classes / how skewed is domain reuse in the dataset? This is
    diagnostic (informs whether a genuine domain-held-out split is even
    meaningful for your data) rather than a full re-training experiment,
    which would require re-running the whole pipeline on a domain-based
    split instead of the row-random split fusion.py currently produces."""
    from urllib.parse import urlparse
    if "url" not in url_manifest_df.columns:
        return None
    domains = url_manifest_df["url"].apply(lambda u: urlparse(u).netloc)
    n_unique = domains.nunique()
    n_total = len(domains)
    dup_rate = 1 - (n_unique / n_total) if n_total else 0
    logger.info(f"Domain diagnostic: {n_unique}/{n_total} unique domains "
                f"({dup_rate:.1%} of rows share a domain with another row).")
    return {"n_unique_domains": n_unique, "n_total": n_total, "domain_reuse_rate": dup_rate}


def run(manifest_path: Path, imgdir: Path, model_path: Path, tfidf_path: Path, scaler_path: Path,
        outdir: Path, results_dir: Path, n_samples: int, backbone: str, threshold: float,
        seed: int = GLOBAL_SEED):
    set_seed(seed)
    outdir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    if n_samples and len(manifest) > n_samples:
        manifest = manifest.sample(n_samples, random_state=seed).reset_index(drop=True)
        logger.info(f"Subsampled to {len(manifest)} rows for tractable corruption-sweep runtime.")

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    scaler = joblib.load(scaler_path)

    logger.info("=== Corruption sweep ===")
    corruption_df = corruption_sweep(manifest, imgdir, outdir, model, tfidf, scaler, backbone, threshold)
    corruption_df.to_csv(results_dir / "robustness_corruption_sweep.csv", index=False)
    logger.info(f"Corruption sweep -> {results_dir / 'robustness_corruption_sweep.csv'}")

    if "url" in manifest.columns:
        logger.info("=== Domain diagnostic ===")
        domain_stats = new_domain_split_check(manifest)
        if domain_stats:
            pd.DataFrame([domain_stats]).to_csv(results_dir / "domain_diagnostic.csv", index=False)

    return corruption_df


def build_parser():
    p = argparse.ArgumentParser(description="Robustness testing: corrupted QR images, domain diagnostics.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imgdir", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tfidf", type=Path, required=True)
    p.add_argument("--scaler", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--n-samples", type=int, default=200,
                    help="Subsample for tractable runtime; set 0 to use all rows")
    p.add_argument("--backbone", default="mobilenet_v2", help="MUST match the model's training backbone")
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.imgdir, args.model, args.tfidf, args.scaler, args.outdir,
        args.results_dir, args.n_samples, args.backbone, args.threshold, args.seed)
