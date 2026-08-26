"""
generate_qr.py
---------------
Phase 1.3 — Generate QR code PNG images from a CSV of [url, label] pairs.

Implements the three validation / diversity checks from the checklist:
  (a) Encoding-mode check       — alphanumeric vs byte mode, skip if the URL
                                   would exceed QR version-40 capacity.
  (b) ECC-level diversity       — randomly assign a valid ECC level
                                   (L/M/Q/H) per URL, weighted so shorter
                                   URLs can afford higher ECC.
  (c) Auto version / masking    — let the `qrcode` library choose the
                                   minimum version and optimal mask pattern.

Usage
-----
    python generate_qr.py --input data/urls/sample_50k.csv \
                           --outdir data/qr_images \
                           --manifest data/qr_images/manifest.csv

    # Baseline replication mode (Trad & Chehab style: fixed ECC=L, version=13)
    python generate_qr.py --input data/urls/sample_50k.csv \
                           --fixed-ecc L --fixed-version 13 \
                           --outdir data/qr_images_fixed \
                           --manifest data/qr_images_fixed/manifest.csv
"""

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import qrcode
from qrcode.constants import (
    ERROR_CORRECT_L,
    ERROR_CORRECT_M,
    ERROR_CORRECT_Q,
    ERROR_CORRECT_H,
)
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from utils import set_seed, get_logger, GLOBAL_SEED  # noqa: E402

logger = get_logger("generate_qr")

ECC_MAP = {
    "L": ERROR_CORRECT_L,  # ~7% recovery
    "M": ERROR_CORRECT_M,  # ~15% recovery
    "Q": ERROR_CORRECT_Q,  # ~25% recovery
    "H": ERROR_CORRECT_H,  # ~30% recovery
}

# Approximate max byte-mode capacity for QR version 40 at each ECC level.
# Used for the "(a) encoding mode check" — if a URL's UTF-8 byte length
# exceeds this we cannot encode it at all and must skip it.
MAX_BYTES_V40 = {
    "L": 2953,
    "M": 2331,
    "Q": 1663,
    "H": 1273,
}


def encoding_mode(url: str) -> str:
    """
    (a) Encoding-mode check.
    QR supports a cheaper 'alphanumeric' mode (digits, upper-case letters,
    and a small symbol set: space $ % * + - . / :) which packs ~2 chars per
    11 bits, versus 'byte' mode at 8 bits/char. URLs almost always contain
    lower-case letters, so in practice they fall back to byte mode — but we
    check explicitly so the choice is principled rather than assumed.
    """
    alphanumeric_charset = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:")
    if all(c in alphanumeric_charset for c in url.upper()) and url == url.upper():
        return "alphanumeric"
    return "byte"


def choose_ecc(url: str, rng: random.Random) -> str:
    """
    (b) ECC-level diversity.
    Randomly pick a valid ECC level for this URL, but only offer levels
    that can still fit the URL within version 40 capacity, so we never
    pick an ECC level that would silently fail.
    """
    n_bytes = len(url.encode("utf-8"))
    candidates = [ecc for ecc, cap in MAX_BYTES_V40.items() if n_bytes <= cap]
    if not candidates:
        return None
    return rng.choice(candidates)


def will_fit(url: str, ecc: str) -> bool:
    """Final capacity guard before attempting to build the QR code."""
    return len(url.encode("utf-8")) <= MAX_BYTES_V40[ecc]


def make_qr(url: str, ecc_level: str, fixed_version: int | None):
    """
    (c) Build the QR code, letting the library auto-assign the minimum
    version and optimal mask pattern unless a fixed version is requested
    (used for the baseline-replication experiment).
    """
    qr = qrcode.QRCode(
        version=fixed_version,  # None => auto-select smallest version that fits
        error_correction=ECC_MAP[ecc_level],
        box_size=10,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=fixed_version is None)
    img = qr.make_image(fill_color="black", back_color="white").convert("L")
    return img, qr.version, qr.best_mask_pattern() if hasattr(qr, "best_mask_pattern") else None


def generate(
    input_csv: Path,
    outdir: Path,
    manifest_path: Path,
    fixed_ecc: str | None,
    fixed_version: int | None,
    seed: int = GLOBAL_SEED,
):
    set_seed(seed)
    rng = random.Random(seed)

    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv)
    assert {"url", "label"}.issubset(df.columns), "input CSV needs url,label columns"

    records = []
    skipped = 0

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating QR codes"):
        url, label = str(row["url"]), row["label"]

        mode = encoding_mode(url)  # (a)
        ecc = fixed_ecc or choose_ecc(url, rng)  # (b)

        if ecc is None or not will_fit(url, ecc):
            skipped += 1
            continue

        try:
            img, version, mask = make_qr(url, ecc, fixed_version)  # (c)
        except Exception as e:  # capacity / encoding errors from the qrcode lib
            logger.debug(f"Skipping url (qrcode error): {url[:60]}... ({e})")
            skipped += 1
            continue

        filename = f"qr_{i:07d}.png"
        img.save(outdir / filename)
        records.append(
            {
                "filename": filename,
                "url": url,
                "label": label,
                "ecc": ecc,
                "version": version,
                "mode": mode,
            }
        )

    manifest = pd.DataFrame.from_records(records)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    logger.info(f"Generated {len(manifest)} QR images, skipped {skipped} (too long / encode error).")
    logger.info(f"Manifest written to {manifest_path}")
    return manifest, skipped


def build_parser():
    p = argparse.ArgumentParser(description="Generate QR code images from a URL CSV.")
    p.add_argument("--input", type=Path, required=True, help="CSV with columns [url, label]")
    p.add_argument("--outdir", type=Path, required=True, help="Directory to save PNGs")
    p.add_argument("--manifest", type=Path, required=True, help="Output manifest CSV path")
    p.add_argument("--fixed-ecc", choices=["L", "M", "Q", "H"], default=None,
                    help="Use a single fixed ECC level instead of random diversity "
                         "(baseline-replication experiment)")
    p.add_argument("--fixed-version", type=int, default=None,
                    help="Use a single fixed QR version instead of auto-select "
                         "(baseline-replication experiment)")
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    generate(args.input, args.outdir, args.manifest, args.fixed_ecc, args.fixed_version, args.seed)
