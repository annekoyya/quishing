"""
compare_backbones.py
---------------------
Item 11 — Run the full ablation across multiple visual backbones and
compare which one gives the best visual-branch (and fused) performance.

This is an ORCHESTRATOR, not new modeling logic: visual.py already
supports all these backbones via --backbone; this script just loops
over them, re-fuses, and re-trains Config 2 (visual-only) and Config 7
(fused) for each, so you get a side-by-side table.

WARNING: mobilenet_v2_finetune_full/last2, resnet18, and efficientnet_b0
all require torch/torchvision and will download ImageNet-pretrained
weights on first use (needs internet access). raw_pixels needs neither.

Usage
-----
    python compare_backbones.py \
        --manifest data/qr_images/manifest.csv --imgdir data/qr_images \
        --structural data/features/structural.csv \
        --lexical data/features/lexical.npy \
        --outdir data/backbone_comparison \
        --results-dir results \
        --backbones raw_pixels mobilenet_v2 resnet18
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import visual
import fusion
import train as train_module
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("compare_backbones")


def run(manifest_path: Path, imgdir: Path, structural_path: Path, lexical_path: Path,
        outdir: Path, results_dir: Path, backbones: list, seed: int = GLOBAL_SEED):
    set_seed(seed)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    for backbone in backbones:
        logger.info(f"=== Backbone: {backbone} ===")
        visual_path = outdir / f"visual_{backbone}.npy"
        visual_labels_path = outdir / f"visual_labels_{backbone}.npy"

        t0 = time.perf_counter()
        try:
            visual.run(manifest_path, imgdir, visual_path, visual_labels_path, backbone, epochs=10, seed=seed)
        except Exception as e:
            logger.error(f"Backbone {backbone} failed (likely missing torch/torchvision or no "
                         f"internet for pretrained weights): {e}")
            continue
        extract_time = time.perf_counter() - t0

        fuse_dir = outdir / f"fused_{backbone}"
        fusion.run(manifest_path, structural_path, visual_path, lexical_path, fuse_dir,
                   test_size=0.30, also_test_sizes=[], kfold=0, seed=seed)

        X_train, X_test, y_train, y_test, boundaries = train_module.load_split(fuse_dir, "70_30")

        # Config 2 (visual only) and Config 7 (fused)
        for cfg_name, branches in [("visual_only", ["visual"]), ("all_fused", ["structural", "visual", "lexical"])]:
            Xtr = train_module.slice_branches(X_train, boundaries, branches)
            Xte = train_module.slice_branches(X_test, boundaries, branches)
            from xgboost import XGBClassifier
            model = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                   eval_metric="logloss", random_state=seed, n_jobs=-1)
            model.fit(Xtr, y_train)
            proba = model.predict_proba(Xte)[:, 1]
            pred = (proba >= 0.5).astype(int)
            metrics = train_module.evaluate_preds(y_test, pred, proba)
            metrics.update({"backbone": backbone, "config": cfg_name, "dims": Xtr.shape[1],
                             "extract_time_s": extract_time})
            rows.append(metrics)
            logger.info(f"{backbone}/{cfg_name}: AUC={metrics['auc']:.4f}")

    df = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "backbone_comparison.csv", index=False)
    logger.info(f"Backbone comparison -> {results_dir / 'backbone_comparison.csv'}")
    print(df)
    return df


def build_parser():
    p = argparse.ArgumentParser(description="Compare visual backbones on visual-only and fused performance.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imgdir", type=Path, required=True)
    p.add_argument("--structural", type=Path, required=True)
    p.add_argument("--lexical", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--backbones", nargs="+",
                    default=["raw_pixels", "mobilenet_v2", "resnet18", "efficientnet_b0"])
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.imgdir, args.structural, args.lexical, args.outdir,
        args.results_dir, args.backbones, args.seed)
