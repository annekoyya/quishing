"""
dataset_size_experiment.py
----------------------------
Item 12 — Learning-curve experiment: run the full pipeline at several
dataset sizes and plot AUC vs. sample size, to show where performance
plateaus.

WARNING: this is a heavy orchestrator -- each size re-runs QR generation,
all three feature branches, and training from scratch. At 200k samples
with the real MobileNetV2 backbone this can take hours per size. Start
with --sizes 1000 5000 to sanity-check before committing to the full
50k/100k/200k sweep described in your proposal's Phase 6.

Usage
-----
    python dataset_size_experiment.py \
        --prasad data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
        --outdir data/dataset_size_experiment \
        --results-dir results \
        --sizes 25000 50000 100000 \
        --backbone raw_pixels --skip-optuna
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import load_datasets
import generate_qr
import structural
import visual
import lexical
import fusion
import train as train_module
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("dataset_size_experiment")


def run(prasad_path: Path, outdir: Path, results_dir: Path, sizes: list,
        backbone: str, skip_optuna: bool, seed: int = GLOBAL_SEED):
    set_seed(seed)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    for n_total in sizes:
        n_per_class = n_total // 2
        logger.info(f"=== Dataset size: {n_total} ({n_per_class}/class) ===")
        size_dir = outdir / f"size_{n_total}"
        size_dir.mkdir(parents=True, exist_ok=True)

        url_csv = size_dir / "sample_urls.csv"
        load_datasets.run(prasad_path, None, url_csv, n_per_class, None, seed)

        manifest_path = size_dir / "manifest.csv"
        qr_dir = size_dir / "qr_images"
        generate_qr.generate(url_csv, qr_dir, manifest_path, None, None, seed)

        struct_path = size_dir / "structural.csv"
        structural.run(manifest_path, qr_dir, struct_path)

        visual_path = size_dir / "visual.npy"
        visual_labels_path = size_dir / "visual_labels.npy"
        visual.run(manifest_path, qr_dir, visual_path, visual_labels_path, backbone, epochs=10, seed=seed)

        lexical_path = size_dir / "lexical.npy"
        lexical_labels_path = size_dir / "lexical_labels.npy"
        tfidf_out = size_dir / "lexical_tfidf.pkl"
        scaler_out = size_dir / "lexical_scaler.pkl"
        lexical.run(manifest_path, qr_dir, lexical_path, lexical_labels_path,
                    tfidf_out, scaler_out, max_features=5000, train_indices_path=None)

        fuse_dir = size_dir / "features"
        fusion.run(manifest_path, struct_path, visual_path, lexical_path, fuse_dir,
                   test_size=0.30, also_test_sizes=[], kfold=0, seed=seed)

        X_train, X_test, y_train, y_test, _ = train_module.load_split(fuse_dir, "70_30")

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
            best_params = train_module.run_optuna(X_train, y_train, size_dir, size_dir, 50, 3600, seed)

        model, _ = train_module.train_final(X_train, X_test, y_train, y_test, best_params, size_dir, size_dir, seed)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = train_module.evaluate_preds(y_test, pred, proba)
        metrics["dataset_size"] = n_total
        rows.append(metrics)
        logger.info(f"size={n_total}: {metrics}")

    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "dataset_size_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["dataset_size"], df["auc"], marker="o", label="AUC")
    ax.plot(df["dataset_size"], df["accuracy"], marker="s", label="Accuracy")
    ax.set_xlabel("Dataset size (total samples)")
    ax.set_ylabel("Score")
    ax.set_title("Learning curve: performance vs. dataset size")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "learning_curve.png", dpi=150)
    plt.close(fig)

    logger.info(f"Dataset size results -> {results_dir / 'dataset_size_results.csv'}")
    logger.info(f"Learning curve plot -> {results_dir / 'learning_curve.png'}")
    return df


def build_parser():
    p = argparse.ArgumentParser(description="Run the pipeline at multiple dataset sizes, plot the learning curve.")
    p.add_argument("--prasad", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[50000, 100000, 200000])
    p.add_argument("--backbone", default="mobilenet_v2")
    p.add_argument("--skip-optuna", action="store_true")
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.prasad, args.outdir, args.results_dir, args.sizes, args.backbone, args.skip_optuna, args.seed)
