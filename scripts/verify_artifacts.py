"""
verify_artifacts.py
--------------------
Sanity-check every model/feature artifact in the project for dimension
consistency BEFORE running anything expensive (cross-dataset eval,
retraining, a multi-hour dataset-size sweep, etc).

This exists because of a real failure mode: running lexical.py multiple
times against different data (a small demo set, an interrupted combined
run, the real 50k run) silently overwrites models/lexical_tfidf.pkl each
time with whatever ran LAST -- there's no warning, no version stamp, and
the file that results loads and "works" (transform() doesn't error) even
when its vocabulary is tiny and wrong. The only way to catch this is to
actually check the vocabulary size against what you expect, which is
exactly what this script automates.

Checks performed
-----------------
  1. lexical_tfidf.pkl has a vocabulary size close to --expected-max-features
     (catches "fit on the wrong/smaller dataset" silently overwriting the
     real vectorizer)
  2. lexical_scaler.pkl expects exactly 9 input features (the proposal's
     9 scalars -- catches a scaler fit on the wrong feature set)
  3. xgboost_fused.pkl's n_features_in_ matches structural + visual +
     lexical dims actually present in data/features/ (catches training
     on one feature configuration and evaluating against another)
  4. data/features/feature_names.txt line count matches the fused
     array's column count
  5. No .npy feature file is suspiciously all-zero or has near-zero
     variance (catches the "zero-padded fake features" failure mode)
  6. Reports file modification times for every artifact checked, so you
     can spot at a glance which files are stale relative to each other
     (e.g. a model trained BEFORE the lexical vectorizer was last
     overwritten is definitely inconsistent, even if dimensions happen
     to match by coincidence)

Known limitation: the near-zero-variance heuristic (check 5) is a
statistical smell test, not a guarantee -- it reliably catches the two
failure modes actually observed in real use (a vectorizer silently
overwritten by a small/wrong run, and a feature file's variance profile
diverging from what its paired vectorizer predicts), but a corrupted
file that happens to preserve a similar variance profile could slip
through. Treat a "PASS" here as "no red flags found," not as a formal
correctness proof -- the file-mtime timestamps this script also prints
are your other, complementary signal: if a model's mtime is OLDER than
the lexical_tfidf.pkl currently on disk, that model was trained before
this vectorizer existed and cannot be trusted regardless of what the
dimension checks say.

Usage
-----
    python verify_artifacts.py --features-dir data/features --models-dir models \
        --expected-max-features 5000 --expected-visual-dims 1280
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger  # noqa: E402

logger = get_logger("verify_artifacts")


def _mtime(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def check_lexical_tfidf(models_dir: Path, expected_max_features: int, tolerance: float = 0.5):
    path = models_dir / "lexical_tfidf.pkl"
    print(f"\n--- lexical_tfidf.pkl ({_mtime(path)}) ---")
    if not path.exists():
        print("  ❌ MISSING")
        return False, None

    tfidf = joblib.load(path)
    vocab_size = len(tfidf.vocabulary_)
    ngram_range = getattr(tfidf, "ngram_range", None)
    analyzer = getattr(tfidf, "analyzer", None)
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Expected (max_features): {expected_max_features}")
    print(f"  analyzer={analyzer}, ngram_range={ngram_range}")

    # A small vocabulary on a supposedly large training set has TWO
    # distinct possible causes, and the fix is completely different
    # depending on which one it is:
    #   (a) ngram_range == (1, 1) (single characters): the vocabulary is
    #       HARD-CAPPED at roughly the size of the URL-safe character set
    #       (~60-70 tokens) NO MATTER HOW MUCH DATA you feed it. This is
    #       a configuration bug in how the vectorizer was built, not a
    #       "wrong dataset" problem -- re-fitting on more/different data
    #       will not fix it. Requires ngram_range=(3,5) (or similar) to
    #       ever exceed ~70 vocab entries, and single characters cannot
    #       distinguish typosquatting variants (e.g. "paypal.com" vs
    #       "paypa1.com" have nearly identical single-char frequencies).
    #   (b) ngram_range is already >(1,1) but vocab is STILL small: this
    #       is the "fit on a small/wrong dataset" symptom -- re-running
    #       lexical.py against the real, full training manifest is the
    #       correct fix here.
    if vocab_size < expected_max_features * tolerance:
        if ngram_range == (1, 1):
            print(f"  ❌ ROOT CAUSE FOUND: ngram_range=(1,1) means this vectorizer tokenizes")
            print(f"     single characters only. Vocabulary is capped at ~60-70 tokens (the size")
            print(f"     of the URL-safe character set) REGARDLESS OF DATASET SIZE -- this is NOT")
            print(f"     a 'wrong/small dataset' problem, and re-fitting on more data will not fix")
            print(f"     it. It also cannot distinguish typosquatting (e.g. 'paypal.com' vs")
            print(f"     'paypa1.com' have nearly identical single-character frequencies).")
            print(f"     FIX: re-fit with ngram_range=(3,5) (analyzer='char_wb'), not more data.")
        else:
            print(f"  ❌ SUSPICIOUS: vocabulary is less than {tolerance:.0%} of expected max_features,")
            print(f"     with a normal ngram_range. This suggests lexical.py was last run against a")
            print(f"     SMALL dataset (a demo set, a failed/partial run, etc), silently overwriting")
            print(f"     the real vectorizer fit on your actual training data. Re-run lexical.py")
            print(f"     against your real training manifest before trusting downstream results.")
        return False, vocab_size

    print(f"  ✅ Vocabulary size looks consistent with a real, full-scale training run.")
    return True, vocab_size


def check_lexical_scaler(models_dir: Path):
    path = models_dir / "lexical_scaler.pkl"
    print(f"\n--- lexical_scaler.pkl ({_mtime(path)}) ---")
    if not path.exists():
        print("  ❌ MISSING")
        return False

    scaler = joblib.load(path)
    n_features = scaler.n_features_in_
    print(f"  Expects {n_features} input features (proposal spec: exactly 9)")
    if n_features != 9:
        print(f"  ❌ MISMATCH: expected 9 scalar features per the proposal's Methodology 4.2.3, "
              f"got {n_features}. This scaler was not fit by lexical.py as shipped -- check for "
              f"a modified/ad hoc script that changed the scalar feature set.")
        return False
    print(f"  ✅ Matches the proposal's 9 scalar features.")
    return True


def check_feature_files(features_dir: Path, expected_visual_dims: int, tfidf_vocab_size: int = None):
    print(f"\n--- data/features/*.npy dimension + sanity checks ---")
    ok = True

    files_to_check = {
        "struct_features.npy": None,     # dims vary (24, or 24+extended)
        "visual_features.npy": expected_visual_dims,
        "lexical_features.npy": None,    # depends on --max-features used
    }

    dims_found = {}
    for fname, expected_dim in files_to_check.items():
        path = features_dir / fname
        print(f"\n  {fname} ({_mtime(path)})")
        if not path.exists():
            print(f"    ⚠️  not found (may not have been saved by this fusion.py run -- not necessarily an error)")
            continue

        arr = np.load(path)
        dims_found[fname] = arr.shape[1] if arr.ndim > 1 else 1
        print(f"    Shape: {arr.shape}")

        if expected_dim is not None and arr.shape[1] != expected_dim:
            print(f"    ❌ MISMATCH: expected {expected_dim} dims, got {arr.shape[1]}. "
                  f"If checking visual_features.npy, this usually means the visual backbone "
                  f"used doesn't match what you think (raw_pixels=4761 vs mobilenet_v2=1280).")
            ok = False

        # Near-zero-variance check -- catches zero-padded/fake features.
        # For lexical_features.npy specifically, lexical.py itself
        # legitimately zero-pads when the real TF-IDF vocabulary comes in
        # smaller than --max-features (expected on small/demo datasets) --
        # that's benign. What's NOT benign is a near-zero fraction that
        # doesn't match what the actual fitted vocabulary size predicts,
        # which means a DIFFERENT (wrong) vectorizer than the one on disk
        # produced this specific .npy file.
        variances = arr.var(axis=0)
        frac_near_zero = float((variances < 1e-8).mean())

        if fname == "lexical_features.npy" and tfidf_vocab_size is not None and arr.shape[1] >= 10:
            # Expected non-zero-variance columns: 9 scalars + 1 flag +
            # up to tfidf_vocab_size TF-IDF columns.
            expected_nonzero_frac = min(1.0, (tfidf_vocab_size + 10) / arr.shape[1])
            expected_near_zero_frac = 1 - expected_nonzero_frac
            diff = abs(frac_near_zero - expected_near_zero_frac)
            print(f"    Near-zero-variance columns: {frac_near_zero:.1%} "
                  f"(predicted from current lexical_tfidf.pkl's vocab size: {expected_near_zero_frac:.1%})")
            if diff > 0.15:
                print(f"    ❌ SUSPICIOUS: actual near-zero fraction doesn't match what the "
                      f"CURRENTLY SAVED lexical_tfidf.pkl predicts. This means "
                      f"lexical_features.npy was produced by a DIFFERENT vectorizer than the "
                      f"one currently on disk -- likely stale, from an earlier/different run. "
                      f"Re-run lexical.py (or the full pipeline) fresh so the vectorizer and "
                      f"the feature file it produced are back in sync.")
                ok = False
            else:
                print(f"    ✅ Near-zero fraction matches this vectorizer's known vocabulary size "
                      f"-- padding (if any) is expected, not a sign of corruption.")
        elif frac_near_zero > 0.5:
            print(f"    ❌ SUSPICIOUS: {frac_near_zero:.0%} of columns have near-zero variance. "
                  f"This can be the signature of zero-padded fake features rather than genuinely "
                  f"extracted ones -- verify this is expected before trusting results from this file.")
            ok = False
        else:
            print(f"    ✅ Variance profile looks like real, extracted features "
                  f"({frac_near_zero:.1%} near-zero-variance columns).")

    # Feature names file line count vs fused array width
    names_path = features_dir / "feature_names.txt"
    fused_path = features_dir / "fused_features.npy"
    if names_path.exists() and fused_path.exists():
        with open(names_path) as f:
            n_names = sum(1 for line in f if line.strip())
        fused = np.load(fused_path)
        print(f"\n  feature_names.txt: {n_names} names ({_mtime(names_path)})")
        print(f"  fused_features.npy: {fused.shape} ({_mtime(fused_path)})")
        if n_names != fused.shape[1]:
            print(f"    ❌ MISMATCH: {n_names} names vs {fused.shape[1]} fused columns -- these "
                  f"were likely generated by two DIFFERENT fusion.py runs, not the same one. "
                  f"Re-run fusion.py fresh to regenerate both together.")
            ok = False
        else:
            print(f"    ✅ Names and fused array widths agree.")

    return ok, dims_found


def check_model_consistency(models_dir: Path, features_dir: Path):
    print(f"\n--- Model vs. feature dimension consistency ---")
    ok = True

    fused_path = features_dir / "fused_features.npy"
    if not fused_path.exists():
        print("  ⚠️  fused_features.npy not found -- skipping model consistency check.")
        return True

    fused_dims = np.load(fused_path).shape[1]

    for model_file in ["xgboost_fused.pkl", "random_forest_fused.pkl",
                        "logistic_regression_fused.pkl", "lightgbm_fused.pkl"]:
        path = models_dir / model_file
        if not path.exists():
            continue
        model = joblib.load(path)
        expected = getattr(model, "n_features_in_", None)
        print(f"\n  {model_file} ({_mtime(path)})")
        print(f"    Model expects: {expected} features")
        print(f"    Current fused_features.npy has: {fused_dims} features")
        if expected is not None and expected != fused_dims:
            print(f"    ❌ MISMATCH: this model was trained on a DIFFERENT feature configuration "
                  f"than what's currently in data/features/. Either retrain this model against "
                  f"the current features, or re-run fusion.py to regenerate the feature "
                  f"configuration this model actually expects. Scoring against mismatched "
                  f"features will either crash outright or (worse, via manual padding/truncation) "
                  f"silently produce garbage results.")
            ok = False
        else:
            print(f"    ✅ Consistent with current features.")

    return ok


def run(features_dir: Path, models_dir: Path, expected_max_features: int, expected_visual_dims: int):
    print("=" * 70)
    print("ARTIFACT CONSISTENCY CHECK")
    print("=" * 70)

    results = {}
    tfidf_ok, tfidf_vocab_size = check_lexical_tfidf(models_dir, expected_max_features)
    results["lexical_tfidf"] = tfidf_ok
    results["lexical_scaler"] = check_lexical_scaler(models_dir)
    feature_ok, dims_found = check_feature_files(features_dir, expected_visual_dims, tfidf_vocab_size)
    results["feature_files"] = feature_ok
    results["model_consistency"] = check_model_consistency(models_dir, features_dir)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    all_ok = all(results.values())
    for name, ok in results.items():
        print(f"  {'✅' if ok else '❌'} {name}")

    if all_ok:
        print("\n✅ All checks passed. Artifacts appear internally consistent.")
    else:
        print("\n❌ One or more checks failed. Do NOT trust downstream results (cross-dataset "
              "eval, ablation comparisons, etc) until these are resolved -- re-run the specific "
              "pipeline stage(s) flagged above against your real, intended dataset.")

    return all_ok


def build_parser():
    p = argparse.ArgumentParser(description="Check model/feature artifacts for dimension consistency.")
    p.add_argument("--features-dir", type=Path, default=Path("data/features"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--expected-max-features", type=int, default=5000,
                    help="max_features you intended lexical.py's TF-IDF to use")
    p.add_argument("--expected-visual-dims", type=int, default=1280,
                    help="1280 for mobilenet_v2/efficientnet_b0, 512 for resnet18, 4761 for raw_pixels")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    ok = run(args.features_dir, args.models_dir, args.expected_max_features, args.expected_visual_dims)
    sys.exit(0 if ok else 1)
