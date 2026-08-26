"""
fusion.py
---------
Phase 3 — Fuse the three feature branches (structural, visual, lexical)
into a single feature matrix, verify alignment, and produce the
train/test splits used throughout the rest of the pipeline.

Expects:
    structural CSV  : columns [filename, struct_..., label]
    visual .npy     : (N, D_visual) aligned to the SAME manifest row order
    lexical .npy    : (N, D_lexical) aligned to the SAME manifest row order

Because the visual/lexical branches are saved as plain .npy arrays (no
filename column), this script requires that all three were generated
from the *same* manifest.csv in the *same* row order, and verifies row
counts match as the "alignment" check from the checklist. For a stronger
guarantee, structural.py's filename column is checked against the
manifest passed here.

Usage
-----
    python fusion.py --manifest data/qr_images/manifest.csv \
                      --structural data/features/structural.csv \
                      --visual data/features/visual_mobilenet.npy \
                      --lexical data/features/lexical.npy \
                      --outdir data/features \
                      --test-size 0.30
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger, GLOBAL_SEED  # noqa: E402

logger = get_logger("fusion")


def load_and_align(manifest_path: Path, structural_path: Path, visual_path: Path, lexical_path: Path,
                    evasion_path: Path = None):
    manifest = pd.read_csv(manifest_path)
    struct_df = pd.read_csv(structural_path)

    # Align structural rows to manifest order via filename (defends against
    # any accidental re-ordering during structural extraction).
    struct_df = struct_df.set_index("filename").loc[manifest["filename"]].reset_index()

    struct_feats = struct_df.drop(columns=["filename", "label"]).to_numpy(dtype=np.float32)
    visual_feats = np.load(visual_path).astype(np.float32)
    lexical_feats = np.load(lexical_path).astype(np.float32)
    labels = manifest["label"].to_numpy()

    n = len(manifest)
    assert struct_feats.shape[0] == n, f"structural rows {struct_feats.shape[0]} != manifest rows {n}"
    assert visual_feats.shape[0] == n, f"visual rows {visual_feats.shape[0]} != manifest rows {n}"
    assert lexical_feats.shape[0] == n, f"lexical rows {lexical_feats.shape[0]} != manifest rows {n}"

    logger.info(f"Aligned {n} rows across all three branches.")
    logger.info(f"Structural dims: {struct_feats.shape[1]}, "
                f"Visual dims: {visual_feats.shape[1]}, "
                f"Lexical dims: {lexical_feats.shape[1]}")

    struct_names = [c for c in struct_df.columns if c not in ("filename", "label")]
    visual_names = [f"visual_dim_{i:04d}" for i in range(visual_feats.shape[1])]
    lexical_names = [f"lexical_dim_{i:04d}" for i in range(lexical_feats.shape[1])]

    evasion_feats, evasion_names = None, []
    if evasion_path is not None and evasion_path.exists():
        # Item 8 -- URL evasion features (shorteners, nested URLs, encoding
        # density, homoglyphs), kept as an OPTIONAL 4th branch rather than
        # folded into lexical.py's proposal-exact 9 scalars. Only numeric
        # columns are used (shortener_domain is a string, dropped here).
        evasion_df = pd.read_csv(evasion_path)
        evasion_df = evasion_df.set_index("filename").loc[manifest["filename"]].reset_index()
        numeric_cols = [c for c in evasion_df.columns if c not in ("filename", "label", "shortener_domain")]
        evasion_feats = evasion_df[numeric_cols].to_numpy(dtype=np.float32)
        evasion_names = [f"evasion_{c}" for c in numeric_cols]
        assert evasion_feats.shape[0] == n, f"evasion rows {evasion_feats.shape[0]} != manifest rows {n}"
        logger.info(f"Evasion dims: {evasion_feats.shape[1]} (optional 4th branch, item 8)")

    return (struct_feats, visual_feats, lexical_feats, evasion_feats, labels,
            struct_names, visual_names, lexical_names, evasion_names)


def run(manifest_path: Path, structural_path: Path, visual_path: Path, lexical_path: Path,
        outdir: Path, test_size: float, also_test_sizes: list, kfold: int, seed: int = GLOBAL_SEED,
        evasion_path: Path = None):
    outdir.mkdir(parents=True, exist_ok=True)

    (struct_feats, visual_feats, lexical_feats, evasion_feats, labels,
     s_names, v_names, l_names, e_names) = load_and_align(
        manifest_path, structural_path, visual_path, lexical_path, evasion_path
    )

    parts = [struct_feats, visual_feats, lexical_feats]
    feature_names = s_names + v_names + l_names
    if evasion_feats is not None:
        parts.append(evasion_feats)
        feature_names += e_names

    fused = np.concatenate(parts, axis=1)

    logger.info(f"Sanity check — fused feature shape: {fused.shape}")

    np.save(outdir / "fused_features.npy", fused)
    np.save(outdir / "labels.npy", labels)
    np.save(outdir / "struct_features.npy", struct_feats)
    np.save(outdir / "visual_features.npy", visual_feats)
    np.save(outdir / "lexical_features.npy", lexical_feats)
    if evasion_feats is not None:
        np.save(outdir / "evasion_features.npy", evasion_feats)
    with open(outdir / "feature_names.txt", "w") as f:
        f.write("\n".join(feature_names))

    # Config boundaries so train.py can slice the fused array per-branch
    # for the ablation without recomputing anything.
    boundaries = {
        "structural": (0, struct_feats.shape[1]),
        "visual": (struct_feats.shape[1], struct_feats.shape[1] + visual_feats.shape[1]),
        "lexical": (struct_feats.shape[1] + visual_feats.shape[1],
                    struct_feats.shape[1] + visual_feats.shape[1] + lexical_feats.shape[1]),
    }
    if evasion_feats is not None:
        start = struct_feats.shape[1] + visual_feats.shape[1] + lexical_feats.shape[1]
        boundaries["evasion"] = (start, start + evasion_feats.shape[1])
    np.save(outdir / "branch_boundaries.npy", boundaries, allow_pickle=True)

    # --- Dataset splits ---
    all_sizes = sorted(set([test_size] + list(also_test_sizes)))
    for ts in all_sizes:
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            fused, labels, np.arange(len(labels)),
            test_size=ts, stratify=labels, random_state=seed
        )
        tag = f"{int(round((1-ts)*100))}_{int(round(ts*100))}"  # e.g. 70_30
        np.savez(outdir / f"split_{tag}.npz",
                 X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                 idx_train=idx_train, idx_test=idx_test)
        np.save(outdir / f"split_{tag}_train_idx.npy", idx_train)  # for lexical.py leakage-free TF-IDF

        train_balance = np.mean(y_train)
        test_balance = np.mean(y_test)
        logger.info(f"Split {tag}: train={X_train.shape}, test={X_test.shape}, "
                    f"train_pos_rate={train_balance:.3f}, test_pos_rate={test_balance:.3f}")

    # --- Optional: 70/15/15 with a proper validation set ---
    X_trainval, X_test, y_trainval, y_test, idx_trainval, idx_test = train_test_split(
        fused, labels, np.arange(len(labels)), test_size=0.15, stratify=labels, random_state=seed
    )
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_trainval, y_trainval, idx_trainval, test_size=0.15 / 0.85, stratify=y_trainval, random_state=seed
    )
    np.savez(outdir / "split_70_15_15.npz",
             X_train=X_train, X_val=X_val, X_test=X_test,
             y_train=y_train, y_val=y_val, y_test=y_test,
             idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)
    logger.info(f"Split 70/15/15: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    # --- Optional: stratified 5-fold CV indices ---
    if kfold and kfold > 1:
        skf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=seed)
        folds = list(skf.split(fused, labels))
        np.save(outdir / f"kfold_{kfold}_indices.npy", np.array(folds, dtype=object), allow_pickle=True)
        logger.info(f"Saved {kfold}-fold stratified CV indices.")

    return fused, labels


def build_parser():
    p = argparse.ArgumentParser(description="Fuse structural + visual + lexical features and split.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--structural", type=Path, required=True)
    p.add_argument("--visual", type=Path, required=True)
    p.add_argument("--lexical", type=Path, required=True)
    p.add_argument("--evasion", type=Path, default=None,
                    help="Optional: evasion_features.csv from evasion_features.py, "
                         "fused as an additional 4th branch")
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--test-size", type=float, default=0.30, help="Primary split, e.g. 0.30 for 70/30")
    p.add_argument("--also-test-sizes", type=float, nargs="*", default=[0.20],
                    help="Additional splits to also generate, e.g. 0.20 for 80/20")
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.structural, args.visual, args.lexical, args.outdir,
        args.test_size, args.also_test_sizes, args.kfold, args.seed, args.evasion)
