"""
structural.py
-------------
Phase 2.1 — Structural feature extraction from QR code PNGs, implementing
the EXACT 24 features specified in the research proposal's Methodology
section (4.2.1), not a generic approximation.

Pipeline:
  1. Preprocessing: grayscale -> median blur -> Gaussian blur -> CLAHE ->
     binary threshold at 189.
  2. Module-size estimation from the top-left finder pattern (count
     consecutive black pixels vertically, divide by 7), then resampling
     into an NxN binary module matrix.
  3. Decode the 15-bit format-information string (BCH(15,5) code) directly
     from the module matrix to recover ECC level and mask pattern -- this
     mirrors what a real QR decoder does and is verified against the
     known thonky.com worked example (ECC=L, mask=4 -> "110011000101111")
     in this module's self-test.
  4. Look up alignment-pattern count and required remainder bits from the
     standard ISO/IEC 18004 tables (reproduced below, sourced from
     thonky.com's QR Code Tutorial), keyed by the decoded version.
  5. Extract the 19 statistical features from the binary module matrix.

Protocol-level features (5): Version, ECC Level, Masking Pattern,
Number of Alignment Patterns, Required Remainder Bits.

Statistical features (19): Number of Black Modules, Number of White
Modules, Black-to-White Ratio, QR Density, QR Mean Density, Std Dev
Row-wise, Std Dev Column-wise, Row Transitions Total, Column Transitions
Total, QR Entropy (Shannon), Vertical Asymmetry, Horizontal Asymmetry,
4x Quadrant Densities (TL/TR/BL/BR), Center Density, Row-wise Histogram
Peaks, Column-wise Histogram Peaks.

Usage
-----
    python structural.py --manifest data/qr_images/manifest.csv \
                          --imgdir data/qr_images \
                          --out data/features/structural.csv
"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger  # noqa: E402

logger = get_logger("structural")

FEATURE_NAMES = [
    # --- 5 protocol-level features ---
    "version",
    "ecc_level",              # 0=L, 1=M, 2=Q, 3=H
    "masking_pattern",        # 0-7
    "num_alignment_patterns",
    "required_remainder_bits",
    # --- 19 statistical features ---
    "num_black_modules",
    "num_white_modules",
    "black_white_ratio",
    "qr_density",
    "qr_mean_density",
    "std_dev_row_wise",
    "std_dev_col_wise",
    "row_transitions_total",
    "col_transitions_total",
    "qr_entropy",
    "vertical_asymmetry",
    "horizontal_asymmetry",
    "quadrant_density_tl",
    "quadrant_density_tr",
    "quadrant_density_bl",
    "quadrant_density_br",
    "center_density",
    "row_histogram_peaks",
    "col_histogram_peaks",
]
assert len(FEATURE_NAMES) == 24

# ----------------------------------------------------------------------
# ISO/IEC 18004 standard reference tables (source: thonky.com QR Code
# Tutorial, "Alignment Pattern Locations" and remainder-bits tables).
# ----------------------------------------------------------------------
ALIGNMENT_POSITIONS = {
    2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
    7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
    11: [6, 30, 54], 12: [6, 32, 58], 13: [6, 34, 62],
    14: [6, 26, 46, 66], 15: [6, 26, 48, 70], 16: [6, 26, 50, 74],
    17: [6, 30, 54, 78], 18: [6, 30, 56, 82], 19: [6, 30, 58, 86],
    20: [6, 34, 62, 90],
    21: [6, 28, 50, 72, 94], 22: [6, 26, 50, 74, 98],
    23: [6, 30, 54, 78, 102], 24: [6, 28, 54, 80, 106],
    25: [6, 32, 58, 84, 110], 26: [6, 30, 58, 86, 114],
    27: [6, 34, 62, 90, 118],
    28: [6, 26, 50, 74, 98, 122], 29: [6, 30, 54, 78, 102, 126],
    30: [6, 26, 52, 78, 104, 130], 31: [6, 30, 56, 82, 108, 134],
    32: [6, 34, 60, 86, 112, 138], 33: [6, 30, 58, 86, 114, 142],
    34: [6, 34, 62, 90, 118, 146],
    35: [6, 30, 54, 78, 102, 126, 150], 36: [6, 24, 50, 76, 102, 128, 154],
    37: [6, 28, 54, 80, 106, 132, 158], 38: [6, 32, 58, 84, 110, 136, 162],
    39: [6, 26, 54, 82, 110, 138, 166], 40: [6, 30, 58, 86, 114, 142, 170],
}


def num_alignment_patterns(version: int) -> int:
    """n positions -> n^2 total combos, minus the 3 that overlap the
    top-left/top-right/bottom-left finder patterns (always excluded)."""
    if version < 2:
        return 0
    n = len(ALIGNMENT_POSITIONS[version])
    return n * n - 3


def required_remainder_bits(version: int) -> int:
    if version == 1:
        return 0
    if 2 <= version <= 6:
        return 7
    if 7 <= version <= 13:
        return 0
    if 14 <= version <= 20:
        return 3
    if 21 <= version <= 27:
        return 4
    if 28 <= version <= 34:
        return 3
    return 0  # 35-40


# ----------------------------------------------------------------------
# Format-information (BCH(15,5)) decode
# ----------------------------------------------------------------------
FORMAT_MASK = 0b101010000010010
BCH_GENERATOR = 0b10100110111  # degree-10 generator polynomial (11 bits)

# ECC-level bit pattern -> ordinal encoding used as the feature value.
ECC_BITS_TO_ORDINAL = {0b01: 0, 0b00: 1, 0b11: 2, 0b10: 3}  # L=0, M=1, Q=2, H=3


def _bch_encode(data5: int) -> int:
    """Encode a 5-bit (ECC level 2 bits + mask 3 bits) value into the
    full 15-bit masked format string, per ISO/IEC 18004. Verified against
    the worked example on thonky.com: ECC=L, mask=4 -> 110011000101111."""
    d = data5 << 10
    for i in range(4, -1, -1):
        if d & (1 << (i + 10)):
            d ^= BCH_GENERATOR << i
    codeword = (data5 << 10) | d
    return codeword ^ FORMAT_MASK


# Precompute all 32 valid (ECC, mask) -> 15-bit masked format strings once.
_ALL_FORMAT_STRINGS = {_bch_encode(d5): d5 for d5 in range(32)}


def _nearest_format_string(bits15: int):
    """Find the closest of the 32 valid format strings by Hamming
    distance (the BCH(15,5) code corrects up to 3-bit errors, which
    covers minor thresholding/rasterization noise)."""
    best_dist, best_d5 = 99, None
    for candidate, d5 in _ALL_FORMAT_STRINGS.items():
        dist = bin(candidate ^ bits15).count("1")
        if dist < best_dist:
            best_dist, best_d5 = dist, d5
    ecc_bits = (best_d5 >> 3) & 0b11
    mask_bits = best_d5 & 0b111
    return ECC_BITS_TO_ORDINAL[ecc_bits], mask_bits, best_dist


# Bit-read order (MSB=bit14 first) for the primary (top-left) copy of the
# 15-bit format string, per the standard module-placement layout.
def _format_copy_a_coords(n: int):
    coords = [(8, c) for c in range(6)]        # (8,0)..(8,5)
    coords += [(8, 7), (8, 8)]
    coords += [(7, 8)]
    coords += [(r, 8) for r in range(5, -1, -1)]  # (5,8)..(0,8)
    return coords  # 15 coords, bit14 -> bit0


def decode_format_info(matrix: np.ndarray):
    """Read the primary format-info strip and decode ECC level + mask
    pattern via nearest-valid-codeword matching."""
    n = matrix.shape[0]
    coords = _format_copy_a_coords(n)
    bits = 0
    for (r, c) in coords:
        bits = (bits << 1) | int(matrix[r, c])
    ecc_ordinal, mask_pattern, _dist = _nearest_format_string(bits)
    return ecc_ordinal, mask_pattern


# ----------------------------------------------------------------------
# Preprocessing (identical to the proposal's stated 4-step sequence)
# ----------------------------------------------------------------------
def preprocess(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.medianBlur(img, 3)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    _, binary = cv2.threshold(img, 189, 255, cv2.THRESH_BINARY)
    return crop_to_content(binary)


def crop_to_content(binary: np.ndarray) -> np.ndarray:
    """Crop away the white quiet-zone border around the QR code so the
    module grid starts exactly at module (0,0) of the actual symbol.
    Without this, the border gets counted as extra modules and every
    downstream feature (version, format-info coordinates, density, ...)
    is computed on a shifted, wrong-sized grid."""
    black_mask = binary == 0
    if not black_mask.any():
        return binary
    rows = np.any(black_mask, axis=1)
    cols = np.any(black_mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return binary[r0:r1 + 1, c0:c1 + 1]


def estimate_module_size(binary: np.ndarray) -> int:
    """After crop_to_content(), the top-left finder pattern's solid black
    border starts exactly at row 0. Measure the black run length starting
    at row 0 across the first several columns and take the max -- this
    is robust to a stray 1-2px anti-aliasing artifact appearing in any
    single column near the crop boundary, which would otherwise be
    mistaken for the finder pattern itself."""
    h, w = binary.shape
    inverted = binary == 0  # True where black
    best_run = 0
    for col in range(min(30, w)):
        col_pixels = inverted[:, col]
        if not col_pixels[0]:
            continue  # this column's top pixel isn't part of the finder pattern
        run = 0
        for v in col_pixels:
            if v:
                run += 1
            else:
                break
        best_run = max(best_run, run)
    if best_run > 0:
        return max(1, round(best_run / 7))
    return max(1, h // 25)


def to_module_matrix(binary: np.ndarray, module_px: int) -> np.ndarray:
    h, w = binary.shape
    n = min(h // module_px, w // module_px)
    matrix = np.zeros((n, n), dtype=np.int16)
    inverted = (binary == 0).astype(np.float32)
    for r in range(n):
        for c in range(n):
            cell = inverted[r * module_px:(r + 1) * module_px, c * module_px:(c + 1) * module_px]
            if cell.size:
                matrix[r, c] = 1 if cell.mean() > 0.5 else 0
    return matrix


# ----------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------
def _shannon_entropy(bits: np.ndarray) -> float:
    if bits.size == 0:
        return 0.0
    p1 = bits.mean()
    p0 = 1 - p1
    return float(-sum(p * np.log2(p) for p in (p0, p1) if p > 0))


def _count_peaks(profile: np.ndarray) -> int:
    """Count local maxima in a 1D profile (a simple peak detector: a
    point is a peak if it's strictly greater than both neighbors)."""
    if len(profile) < 3:
        return 0
    peaks = 0
    for i in range(1, len(profile) - 1):
        if profile[i] > profile[i - 1] and profile[i] > profile[i + 1]:
            peaks += 1
    return peaks


def extract_features(matrix: np.ndarray) -> dict:
    n = matrix.shape[0]
    feats = {}

    # --- Protocol-level (5) ---
    version = max(1, round((n - 17) / 4))
    feats["version"] = version
    ecc_ordinal, mask_pattern = decode_format_info(matrix)
    feats["ecc_level"] = ecc_ordinal
    feats["masking_pattern"] = mask_pattern
    feats["num_alignment_patterns"] = num_alignment_patterns(version)
    feats["required_remainder_bits"] = required_remainder_bits(version)

    # --- Statistical (19) ---
    flat = matrix.flatten()
    n_black = int(flat.sum())
    n_white = int(flat.size - n_black)
    feats["num_black_modules"] = n_black
    feats["num_white_modules"] = n_white
    feats["black_white_ratio"] = float(n_black / n_white) if n_white > 0 else 0.0
    feats["qr_density"] = float(n_black / flat.size)

    # "QR Mean Density": mean of block-wise local densities (3x3 grid of
    # blocks), distinct from the single global ratio above -- this
    # captures how evenly black modules are distributed rather than just
    # their overall proportion.
    block_edges_r = np.array_split(np.arange(n), 3)
    block_edges_c = np.array_split(np.arange(n), 3)
    block_densities = []
    for rb in block_edges_r:
        if len(rb) == 0:
            continue
        for cb in block_edges_c:
            if len(cb) == 0:
                continue
            block = matrix[rb[0]:rb[-1] + 1, cb[0]:cb[-1] + 1]
            block_densities.append(block.mean())
    feats["qr_mean_density"] = float(np.mean(block_densities))

    row_densities = matrix.mean(axis=1)
    col_densities = matrix.mean(axis=0)
    feats["std_dev_row_wise"] = float(row_densities.std())
    feats["std_dev_col_wise"] = float(col_densities.std())

    feats["row_transitions_total"] = int(sum(np.abs(np.diff(matrix[r, :])).sum() for r in range(n)))
    feats["col_transitions_total"] = int(sum(np.abs(np.diff(matrix[:, c])).sum() for c in range(n)))

    feats["qr_entropy"] = _shannon_entropy(flat)

    # Asymmetry: fraction of modules that differ from their mirrored
    # counterpart (0 = perfectly symmetric, higher = more asymmetric).
    feats["vertical_asymmetry"] = float(np.abs(matrix - np.flipud(matrix)).mean())
    feats["horizontal_asymmetry"] = float(np.abs(matrix - np.fliplr(matrix)).mean())

    half = n // 2
    tl = matrix[:half, :half]
    tr = matrix[:half, n - half:]
    bl = matrix[n - half:, :half]
    br = matrix[n - half:, n - half:]
    feats["quadrant_density_tl"] = float(tl.mean()) if tl.size else 0.0
    feats["quadrant_density_tr"] = float(tr.mean()) if tr.size else 0.0
    feats["quadrant_density_bl"] = float(bl.mean()) if bl.size else 0.0
    feats["quadrant_density_br"] = float(br.mean()) if br.size else 0.0

    c0, c1 = n // 3, 2 * n // 3
    center = matrix[c0:c1, c0:c1]
    feats["center_density"] = float(center.mean()) if center.size else 0.0

    feats["row_histogram_peaks"] = _count_peaks(row_densities)
    feats["col_histogram_peaks"] = _count_peaks(col_densities)

    return feats


def run(manifest_path: Path, imgdir: Path, out_path: Path):
    manifest = pd.read_csv(manifest_path)
    rows = []
    n_errors = 0

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Structural features"):
        img_path = imgdir / row["filename"]
        try:
            binary = preprocess(img_path)
            module_px = estimate_module_size(binary)
            matrix = to_module_matrix(binary, module_px)
            feats = extract_features(matrix)
        except Exception as e:
            logger.warning(f"Failed on {row['filename']}: {e}")
            n_errors += 1
            feats = {k: 0.0 for k in FEATURE_NAMES}

        feats["filename"] = row["filename"]
        feats["label"] = row["label"]
        rows.append(feats)

    df = pd.DataFrame(rows)[["filename"] + FEATURE_NAMES + ["label"]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    logger.info(f"Wrote {len(df)} rows x {len(FEATURE_NAMES)} features -> {out_path} ({n_errors} errors)")
    logger.info("Sanity check — mean feature value by class (phish vs legit):")
    try:
        print(df.groupby("label")[FEATURE_NAMES].mean().T)
    except Exception:
        pass

    return df


def _self_test():
    """Verify the BCH encoder against the known thonky.com worked
    example before this module is used for real feature extraction."""
    result = _bch_encode(0b01100)  # ECC=L (01), mask=4 (100)
    expected = 0b110011000101111
    assert result == expected, f"BCH self-test FAILED: got {result:015b}, expected {expected:015b}"


_self_test()


def build_parser():
    p = argparse.ArgumentParser(description="Extract structural QR features (proposal-exact 24 features).")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imgdir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.imgdir, args.out)
