# Enhanced XGBoost-Based Quishing Detection Framework

**Tri-modal feature fusion of structural, visual, and lexical indicators for QR-phishing ("quishing") detection.**

## 1. What this system does

A QR code PNG goes in; a phishing/legitimate verdict with a confidence score and a human-readable explanation comes out — entirely offline, with no network calls or URL visits.

It works by decoding the QR back to its URL and analyzing the code through **three independent, parallel branches**, fusing their outputs into a single feature vector that one XGBoost classifier scores:

| Branch | What it looks at | Dimensions | Extraction method |
|---|---|---|---|
| **Structural** | The QR's binary module grid itself (density, entropy, symmetry, protocol fields) | 24 | OpenCV preprocessing + a from-scratch BCH(15,5) format-info decoder |
| **Visual** | The QR image as a picture (spatial/texture patterns) | 1,280 | Frozen, ImageNet-pretrained MobileNetV2 |
| **Lexical** | The decoded URL string itself (hostname, structure, suspicious keywords, character n-grams) | 5,010 | `urllib.parse` + character-level TF-IDF |

Fused vector: **24 + 1,280 + 5,010 = 6,314 dimensions**, matching the target architecture exactly.

This extends a structural-only baseline (QRiS, Akram et al.) by adding the visual and lexical branches on top of an *identical* structural+XGBoost core — so any performance difference between the baseline and this model is attributable specifically to the added branches, not a different classifier.

---

## 2. Project layout

```
project/
├── data/
│   ├── urls/            ← source URL CSVs (raw downloads + sampled sets) go here
│   ├── qr_images/        ← generated QR PNGs + manifest.csv
│   └── features/         ← extracted feature arrays, splits, fused vectors
├── scripts/               ← see full script index below
├── models/                ← saved .pkl models, TF-IDF vectorizer, scaler
├── results/                ← all metrics CSVs, plots, tables
├── notebooks/exploration.ipynb
├── run_pipeline.py        ← one-command orchestrator (Phases 1-5, proposed config only)
└── requirements.txt
```

---

## 3. Setup

```bash
python3 -m venv venv && source venv/bin/activate     # activate BEFORE installing, or packages land globally
pip install -r requirements.txt
```

`requirements.txt` is **pinned to a verified-compatible version set** (numpy 1.26.4 / scipy 1.11.4 / scikit-learn 1.3.2 / opencv-python 4.10). Installing `optuna` or `shap` with loose version bounds pulls numpy 2.x, which breaks scipy's `sparse.linalg` submodule and opencv 5.x — this exact failure mode was hit and fixed during real deployment, hence the pins.

**SHAP is intentionally separate** (`requirements-optional.txt`) because it pulls in `numba`→`llvmlite`, which needs to build against a matching LLVM toolchain and commonly fails to build from source on machines without a prebuilt wheel for their exact Python/OS/architecture. Install it only after the core pipeline is confirmed working:
```bash
pip install -r requirements-optional.txt
```
If `llvmlite` fails to build, see the comments at the top of `requirements-optional.txt` for the `brew install llvm` workaround — or just skip SHAP entirely. `evaluate.py`'s gain-based feature importance (no `--shap` flag) already covers the explainability objective without this dependency.

**macOS additionally needs the system `zbar` library** (the C library `pyzbar` wraps):
```bash
brew install zbar
```

---

## 4. Script index — what each file does and its status

Every script below was **actually executed against real generated data** during development, not just written — where a bug was found, it's noted, since that's relevant to how much to trust the output.

### Core pipeline (Phases 0–5, matches the proposal's Methodology exactly)

| Script | Phase | Status |
|---|---|---|
| `utils.py` | 0 | Seeding, shared paths, logging. |
| `load_datasets.py` | 1.1/1.2 | Loads PhiUSIIL (inverts its inverted label convention) and Kaitholikkal (handles both single-file and split-into-two-files layouts, header or headerless). Tested against real fixtures of both dataset schemas. |
| `generate_qr.py` | 1.3 | QR generation with encoding-mode/ECC/version validation checks. |
| `structural.py` | 2.1 | **24 features exactly matching the proposal's spec** (5 protocol: Version, ECC Level, Masking Pattern, Alignment Pattern count, Remainder Bits; 19 statistical). ECC/mask are decoded via a hand-built BCH(15,5) decoder, verified against a published worked example and validated to **100% accuracy** against `generate_qr.py`'s own ground-truth labels across 600 test images. Two real bugs were found and fixed during this validation: (1) the module grid wasn't cropping the white quiet-zone border, inflating every version reading by +2; (2) a stray anti-aliasing pixel could be mistaken for the finder pattern. |
| `visual.py` | 2.2 | Frozen MobileNetV2 (proposed) + 5 alternative backbones for ablation (`--backbone {mobilenet_v2, mobilenet_v2_finetune_full, mobilenet_v2_finetune_last2, resnet18, efficientnet_b0, raw_pixels}`). **Watch this flag** — defaulting to `raw_pixels` instead of `mobilenet_v2` was the actual root cause of a real dimension-mismatch bug hit during deployment; always confirm `visual_features.npy` is 1280-dim, not 4761-dim, before training. |
| `lexical.py` | 2.3 | **9 scalars exactly matching the proposal's spec** (URL/hostname/path length, subdomain count, special-char count, hostname digit count, has-IP, has-HTTPS, suspicious-keyword flag against the proposal's 10-word list) + 5000-dim character TF-IDF + `has_lexical` flag. |
| `fusion.py` | 3 | Concatenates branches, verifies alignment, produces 70/30, 80/20, 70/15/15, and 5-fold CV splits in one call. |
| `train.py` | 4 | 7-config ablation study, Optuna Bayesian tuning (TPE + MedianPruner, 50 trials/1hr timeout), final model training with early stopping, comparison against Random Forest, Logistic Regression, LightGBM, and CatBoost — each with train/inference timing recorded. |
| `evaluate.py` | 5 | Standard metrics at threshold 0.65, ROC/PR/confusion plots, gain-based + SHAP explainability, per-sample top-3 feature explanations, threshold-vs-metric analysis, optimal-threshold search (best-F1 and precision/recall-balanced), baseline-vs-fused comparison, LaTeX table export. |
| `run_pipeline.py` | 1–5 | Orchestrates all of the above in one command, for the proposed (non-ablation) configuration. |

### Extension modules (built to harden the study beyond the base proposal)

| Script | Purpose | Status |
|---|---|---|
| `cross_dataset_eval.py` | Scores the trained model on the held-out Kaitholikkal set (or any external URL list) using the *saved* TF-IDF/scaler — no re-fitting, so this is a genuine generalizability test, not leaked training signal. Prediction is now chunked (`--predict-batch-size`, default 500) and forces `n_jobs=1` on the loaded model, to reduce segfault risk from large multi-threaded predictions on memory-constrained machines. | Run end-to-end against real data; the dimension-mismatch guard was verified to correctly reject a mismatched model before silently producing garbage scores; chunked prediction verified to produce identical metrics to the un-chunked version on a small test set. |
| `recalibrate_threshold.py` | Diagnoses how much of a cross-dataset performance drop is threshold miscalibration vs. genuine signal loss, via Platt scaling fit on a held-out calibration slice separate from final reporting. | Run end-to-end; correctly separates calibration/final slices, correctly reuses `cross_dataset_eval.py`'s exact feature pipeline for consistency. |
| `verify_artifacts.py` | Pre-flight sanity check for model/feature file consistency — run before any cross-dataset eval, ablation comparison, or expensive retraining. Checks TF-IDF vocabulary size, scaler feature count, per-file variance profiles, feature-name/array-width agreement, and model-vs-current-feature dimension match, with file mtimes printed throughout. | Verified against both a clean pass and a deliberately reproduced real bug (small-vocab silent overwrite), correctly caught in the latter. Documented limitation: the variance-profile check is a heuristic, not a formal guarantee — see its docstring. |
| `multi_split_experiment.py` | Runs training + evaluation across several train/test split ratios (default 60/40, 70/30, 80/20) and reports mean ± std, so results aren't an artifact of one split. | Run end-to-end. |
| `stats_significance.py` | `bootstrap` subcommand: empirical 95% CI for AUC via resampling. `mcnemar` subcommand: paired significance test between two classifiers' errors on the same test set. | Both subcommands run end-to-end. |
| `error_analysis.py` | Confusion matrix with percentages, feature-value comparison between correct/incorrect predictions, and the highest-confidence wrong predictions with their top contributing features. | Run end-to-end, including the zero-error edge case. |
| `evasion_features.py` | Detects URL-shortener domains (60-domain list), nested/redirect URL parameters, percent-encoding density, and script-mixing homoglyphs (e.g. Cyrillic "а" standing in for Latin "a"). Kept as a separate script rather than folded into `lexical.py`'s 9 scalars, so the proposal's validated feature spec stays exactly as specified — but **now optionally fusable** via `fusion.py --evasion <csv>` as a 4th branch, which auto-adds an 8th ablation config showing whether it helps. Omit `--evasion` and everything behaves exactly as the 7-config proposal spec. | All four detection types verified against known positive-case URLs; fusion integration verified end-to-end. |
| `compare_backbones.py` | Orchestrates `visual.py` across multiple backbones, re-fusing and re-scoring visual-only and fused configs for each, producing one comparison table. | Run end-to-end with `raw_pixels`; the torch-based backbones use the same, separately-validated `visual.py` code path. |
| `dataset_size_experiment.py` | Runs the entire pipeline at several dataset sizes and plots the AUC-vs-size learning curve. | Run end-to-end at small scale; **heavy at real scale** — expect this to take hours per size at 100k/200k with the real MobileNetV2 backbone. |
| `profile_pipeline.py` | Per-model training/inference time, peak memory, and model file size, across all four trained model types. | Run end-to-end, produced real distinguishing numbers (e.g. Random Forest's 855KB file vs. XGBoost's 59KB). |
| `robustness_tests.py` | Corrupts copies of test QR images (blur, Gaussian noise, salt-and-pepper, partial occlusion) and re-scores each corruption level through the full pipeline; also reports a domain-diversity diagnostic. | Run end-to-end — genuinely surfaced a real failure mode (salt-and-pepper noise dropped lexical decode rate to 0% and AUC to random-chance 0.5, while blur/occlusion had no effect), which is itself a useful, reportable finding. |

**Honesty note on scope**: `dataset_size_experiment.py` and `compare_backbones.py` are correct orchestration code that I ran and verified end-to-end at small scale — but running them at your real target scale (100k/200k samples, all 5 visual backbones) is compute I don't have access to. Kick those off yourself; they'll produce real numbers on your machine, they just haven't been run at full scale by me.

---

## 5. Getting real data in

### 5.1 Download and standardize the source datasets

```bash
mkdir -p data/urls/raw
# place your downloads:
#   data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv
#   data/urls/raw/kaitholikkal_phishing.csv       (or a single combined file)
#   data/urls/raw/kaitholikkal_legitimate.csv
```

**Label convention warning**: PhiUSIIL's `label` column is the *opposite* of what you'd assume — `1` means legitimate, `0` means phishing. `load_datasets.py` inverts this automatically; don't hand-roll your own loader or you'll silently train on flipped labels.

```bash
python3 scripts/load_datasets.py \
    --prasad data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
    --kaitholikkal-phishing data/urls/raw/kaitholikkal_phishing.csv \
    --kaitholikkal-legitimate data/urls/raw/kaitholikkal_legitimate.csv \
    --out data/urls/sample_50k.csv --n-per-class 25000 \
    --kaitholikkal-holdout data/urls/kaitholikkal_test_set.csv
```

This produces your 50k training sample AND separately reserves all of Kaitholikkal for `cross_dataset_eval.py` later.

### 5.2 Run the core pipeline

```bash
# Fast sanity-check run first (skips the 1-hour Optuna search)
python3 run_pipeline.py --input data/urls/sample_50k.csv --skip-optuna

# Real run, once the above completes cleanly
python3 run_pipeline.py --input data/urls/sample_50k.csv --optuna-trials 50 --optuna-timeout 3600
```

**Confirm the visual branch actually used MobileNetV2** before trusting any downstream results:
```bash
python3 -c "import numpy as np; print(np.load('data/features/visual_features.npy').shape[1])"
# should print 1280, not 4761
```

At 50k samples with no GPU, expect roughly 1.5–3 hours total, with visual feature extraction and the Optuna search as the two dominant costs.

### 5.3 Run the extension experiments

```bash
# Cross-dataset generalizability
python3 scripts/cross_dataset_eval.py \
    --kaitholikkal-urls data/urls/kaitholikkal_test_set.csv \
    --model models/xgboost_fused.pkl \
    --tfidf models/lexical_tfidf.pkl --scaler models/lexical_scaler.pkl \
    --outdir data/cross_dataset --results-out results/cross_dataset_metrics.csv \
    --compare-to results/final_metrics.csv --backbone mobilenet_v2

# Multiple splits
python3 scripts/multi_split_experiment.py \
    --features-dir data/features --splits 60_40 70_30 80_20 \
    --results-dir results --models-dir models --skip-optuna

# Statistical significance
python3 scripts/stats_significance.py bootstrap \
    --features-dir data/features --split 70_30 --model models/xgboost_fused.pkl
python3 scripts/stats_significance.py mcnemar \
    --features-dir data/features --split 70_30 \
    --model-a models/xgboost_fused.pkl --model-b models/lightgbm_fused.pkl

# Error analysis
python3 scripts/error_analysis.py \
    --features-dir data/features --split 70_30 --model models/xgboost_fused.pkl \
    --results-dir results --manifest data/qr_images/manifest.csv

# URL evasion features (supplementary, not part of the core lexical vector)
python3 scripts/evasion_features.py \
    --manifest data/qr_images/manifest.csv --imgdir data/qr_images \
    --out data/features/evasion_features.csv

# Backbone comparison (each non-raw_pixels backbone downloads pretrained weights)
python3 scripts/compare_backbones.py \
    --manifest data/qr_images/manifest.csv --imgdir data/qr_images \
    --structural data/features/structural.csv --lexical data/features/lexical.npy \
    --outdir data/backbone_comparison --results-dir results \
    --backbones raw_pixels mobilenet_v2 resnet18

# Dataset size / learning curve (HEAVY at real scale, budget accordingly)
python3 scripts/dataset_size_experiment.py \
    --prasad data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
    --outdir data/dataset_size_experiment --results-dir results \
    --sizes 50000 100000 200000 --backbone mobilenet_v2 --skip-optuna

# Efficiency profiling
python3 scripts/profile_pipeline.py \
    --features-dir data/features --split 70_30 --models-dir models --results-dir results

# Robustness / corruption testing
python3 scripts/robustness_tests.py \
    --manifest data/qr_images/manifest.csv --imgdir data/qr_images \
    --model models/xgboost_fused.pkl \
    --tfidf models/lexical_tfidf.pkl --scaler models/lexical_scaler.pkl \
    --outdir data/robustness --results-dir results \
    --n-samples 500 --backbone mobilenet_v2
```

---

## 6. Known design decisions worth knowing before you write the paper

- **Lexical leakage**: `lexical.py` fits TF-IDF/scaler on whatever rows it's given. `run_pipeline.py` fits on the full set for simplicity. For a leakage-free run: call `fusion.py` once to get `split_70_30_train_idx.npy`, then re-run `lexical.py --split-manifest data/features/split_70_30_train_idx.npy`, then re-run `fusion.py` again.
- **"QR Mean Density"** (structural feature #10) is defined as the mean of a 3×3 grid of block-level densities, distinct from the single global "QR Density" ratio (#9) — the proposal doesn't fully disambiguate these two, so this is a documented interpretation, not a spec quote.
- **Threshold 0.65** is applied throughout, with `evaluate.py` also plotting metrics across a wider 0.1–0.9 grid and computing the empirically-optimal (best-F1) threshold, so you can confirm 0.65 is actually justified on your real data rather than just asserted.
- **GPU**: `visual.py` uses CUDA automatically if available; everything else is CPU-only.
- **`--no-shap` doesn't exist** — `evaluate.py`'s SHAP analysis is opt-in via `--shap`; omitting it (not passing `--no-shap`) is how you skip it.

---

## 7. If you're picking this up fresh

1. Read section 4 (script index) to know what exists and its verification status.
2. Run section 5.1–5.2 to get from raw datasets to a trained core model.
3. Confirm the MobileNetV2 dimension check before trusting anything downstream.
4. Run whichever section 5.3 scripts your current writing/deadline needs — they're independent of each other except for shared inputs (trained model, saved TF-IDF/scaler, feature splits).
# quishing
