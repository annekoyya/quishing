"""
lexical.py
----------
Phase 2.3 — Lexical feature extraction, implementing the EXACT feature
set specified in the research proposal's Methodology section (4.2.3).

Pipeline:
  1. Decode the QR back into a URL string with pyzbar. No network
     request, DNS lookup, or URL visit is ever made.
  2. If decoding fails (or the payload isn't http/https), zero-pad all
     5009 lexical dims and set has_lexical = 0, so the model can learn
     to discount the region rather than crash on it.
  3. If decoding succeeds, extract:
       - 9 hand-crafted scalar features (URL length, hostname length,
         path length, subdomain count, special-char count, hostname
         digit count, has-IP flag, has-HTTPS flag, suspicious-keyword
         flag), computed with only urllib.parse + string ops (no
         network calls).
       - A 5000-dim character-level TF-IDF vector over the URL string.
  4. Concatenate: 9 scalars + 5000 TF-IDF + 1 has_lexical flag = 5010 dims.

Usage
-----
    python lexical.py --manifest data/qr_images/manifest.csv \
                       --imgdir data/qr_images \
                       --out data/features/lexical.npy \
                       --labels-out data/features/lexical_labels.npy \
                       --tfidf-out models/lexical_tfidf.pkl \
                       --scaler-out models/lexical_scaler.pkl \
                       --split-manifest data/features/split_train_idx.npy   # optional, avoids leakage
"""

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from pyzbar.pyzbar import decode as zbar_decode
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger  # noqa: E402

logger = get_logger("lexical")

# The proposal's exact 9 scalar features, in order.
SCALAR_FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "num_subdomains",
    "num_special_chars",
    "hostname_digit_count",
    "has_ip_address",
    "has_https",
    "has_suspicious_keyword",
]

SPECIAL_CHARS = set("-_@?=&%")
IP_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
SUSPICIOUS_KEYWORDS = (
    "login", "verify", "secure", "account", "update",
    "banking", "confirm", "paypal", "signin", "password",
)


def decode_qr(path: Path):
    """Decode a QR PNG back to its embedded string, returning None on
    failure or if the payload isn't an http(s) URL (out of scope)."""
    try:
        results = zbar_decode(Image.open(path))
    except Exception:
        return None
    if not results:
        return None
    try:
        text = results[0].data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text.lower().startswith(("http://", "https://")):
        return None
    return text


def extract_scalar_features(url: str) -> dict:
    parsed = urlparse(url)
    hostname = parsed.netloc.split(":")[0]  # strip port
    path = parsed.path or ""

    # Number of subdomains = dot count in hostname minus 1 (per proposal),
    # floored at 0 for bare/malformed hostnames.
    num_subdomains = max(0, hostname.count(".") - 1)

    url_lower = url.lower()
    has_suspicious = 1 if any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS) else 0

    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "num_subdomains": num_subdomains,
        "num_special_chars": sum(c in SPECIAL_CHARS for c in url),
        "hostname_digit_count": sum(c.isdigit() for c in hostname),
        "has_ip_address": 1 if IP_RE.match(hostname) else 0,
        "has_https": 1 if parsed.scheme == "https" else 0,
        "has_suspicious_keyword": has_suspicious,
    }


def decode_all(manifest: pd.DataFrame, imgdir: Path):
    decoded_urls = []
    has_lexical = []
    n_success = 0

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Decoding QR -> URL"):
        url = decode_qr(imgdir / row["filename"])
        if url is None:
            decoded_urls.append("")
            has_lexical.append(0)
        else:
            decoded_urls.append(url)
            has_lexical.append(1)
            n_success += 1

    rate = n_success / len(manifest) if len(manifest) else 0.0
    logger.info(f"Decode success rate: {n_success}/{len(manifest)} ({rate:.2%})")
    return decoded_urls, np.array(has_lexical), rate


def build_features(manifest: pd.DataFrame, imgdir: Path,
                    max_features: int = 5000, min_df: int = 1, existing_tfidf=None, existing_scaler=None):
    decoded_urls, has_lexical, decode_rate = decode_all(manifest, imgdir)

    scalar_rows = [extract_scalar_features(u) if u else {k: 0.0 for k in SCALAR_FEATURE_NAMES}
                   for u in decoded_urls]
    scalar_df = pd.DataFrame(scalar_rows)[SCALAR_FEATURE_NAMES]

    if existing_scaler is None:
        scaler = StandardScaler().fit(scalar_df.values)
    else:
        scaler = existing_scaler
    scalar_scaled = scaler.transform(scalar_df.values)

    # Character n-gram TF-IDF over the URL string (proposal 4.2.3: "the
    # lowercased URL string is tokenized at the character level" -- in
    # practice this must mean overlapping character N-GRAMS, not single
    # characters. ngram_range=(1,1) (the sklearn default) caps the
    # vocabulary at roughly the size of the URL-safe character set
    # (~60-70 tokens) REGARDLESS OF DATASET SIZE, and cannot distinguish
    # "paypal.com" from "paypa1.com" (both have nearly identical
    # single-character frequency profiles) -- which defeats the
    # typosquatting-detection purpose this branch exists for. Matches
    # the original checklist spec: analyzer='char_wb', ngram_range=(3,5).
    # min_df drops n-grams that appear in fewer than min_df training
    # documents -- rare n-grams are the most likely to be idiosyncratic
    # to THIS training corpus's specific URLs rather than generalizable
    # phishing/legitimate signal, so raising min_df above the default 1
    # is a direct lever against cross-dataset overfitting (see item 3,
    # "Lexical Features Are Dataset-Specific", in the deployment notes).
    if existing_tfidf is None:
        tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True,
                                  max_features=max_features, min_df=min_df)
        tfidf_matrix = tfidf.fit_transform(decoded_urls).toarray()
    else:
        tfidf = existing_tfidf
        tfidf_matrix = tfidf.transform(decoded_urls).toarray()

    # If the vocabulary came in under max_features (small train sets),
    # pad with zeros so the output dimensionality is always consistent.
    if tfidf_matrix.shape[1] < max_features:
        pad = np.zeros((tfidf_matrix.shape[0], max_features - tfidf_matrix.shape[1]))
        tfidf_matrix = np.concatenate([tfidf_matrix, pad], axis=1)

    features = np.concatenate(
        [scalar_scaled, tfidf_matrix, has_lexical.reshape(-1, 1)], axis=1
    )
    return features, tfidf, scaler, decode_rate


def run(manifest_path: Path, imgdir: Path, out_path: Path, labels_out: Path,
        tfidf_out: Path, scaler_out: Path, max_features: int, min_df: int,
        train_indices_path):
    manifest = pd.read_csv(manifest_path)

    if train_indices_path is not None and train_indices_path.exists():
        # Fit TF-IDF / scaler ONLY on the training split to avoid leakage,
        # then transform the full manifest.
        train_idx = np.load(train_indices_path)
        train_manifest = manifest.iloc[train_idx]
        _, tfidf, scaler, _ = build_features(train_manifest, imgdir, max_features, min_df)
        features, _, _, decode_rate = build_features(
            manifest, imgdir, max_features, min_df, existing_tfidf=tfidf, existing_scaler=scaler
        )
    else:
        logger.warning("No train-index file given; fitting TF-IDF/scaler on the FULL set. "
                        "For a leakage-free run, pass --split-manifest so fitting only uses "
                        "the training split.")
        features, tfidf, scaler, decode_rate = build_features(manifest, imgdir, max_features, min_df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, features)
    np.save(labels_out, manifest["label"].to_numpy())

    tfidf_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf, tfidf_out)
    joblib.dump(scaler, scaler_out)

    logger.info(f"Saved lexical features {features.shape} -> {out_path}")
    logger.info(f"Decode success rate: {decode_rate:.2%} (report this number in the paper)")
    return features


def build_parser():
    p = argparse.ArgumentParser(description="Extract lexical QR/URL features (proposal-exact 9 scalars + char TF-IDF).")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imgdir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels-out", type=Path, required=True)
    p.add_argument("--tfidf-out", type=Path, required=True)
    p.add_argument("--scaler-out", type=Path, required=True)
    p.add_argument("--max-features", type=int, default=5000,
                    help="Proposal-exact default is 5000 (5,010-dim lexical vector total). "
                         "Lower this (e.g. 1500-2000) ONLY as an explicit regularization "
                         "experiment against cross-dataset overfitting -- doing so changes "
                         "the model away from what the Methodology section specifies, so "
                         "report it explicitly as a variant/ablation, not as the main model.")
    p.add_argument("--min-df", type=int, default=1,
                    help="Drop n-grams appearing in fewer than this many training documents. "
                         "Raising this (e.g. 3-5) reduces dataset-specific overfitting in the "
                         "TF-IDF branch -- see the cross-dataset generalization notes.")
    p.add_argument("--split-manifest", type=Path, default=None,
                    help="Path to .npy of training-row indices, to fit TF-IDF/scaler "
                         "on train-only and avoid leakage")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.imgdir, args.out, args.labels_out, args.tfidf_out,
        args.scaler_out, args.max_features, args.min_df, args.split_manifest)
