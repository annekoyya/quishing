"""
load_datasets.py
-----------------
Phase 1.1 / 1.2 — Load the two real source datasets into the common
[url, label] format the rest of the pipeline expects (label: 1 = phishing,
0 = legitimate), then sample down to a target size.

IMPORTANT — label conventions differ between the two source files and
neither matches the pipeline's convention out of the box:

  Prasad & Chandra (PhiUSIIL)
      Columns include FILENAME, URL, ..., label
      label == 1 means LEGITIMATE, label == 0 means PHISHING
      (confirmed on the UCI page: "Label 1 corresponds to a legitimate
      URL, label 0 to a phishing URL"). This is the OPPOSITE of what we
      want, so we invert it: pipeline_label = 1 - phiusiil_label.

  Kaitholikkal
      Sometimes a single file with `url` + a label column ("Type"/"type",
      string values "Phishing"/"legitimate", casing varies, comma OR tab
      separated) -- handled by load_kaitholikkal(). Sometimes distributed
      as TWO separate files instead, one all-phishing and one
      all-legitimate, with no label column at all (just a list of URLs,
      possibly headerless) -- handled by
      load_kaitholikkal_single_label_file(), pass both via
      --kaitholikkal-phishing / --kaitholikkal-legitimate.

Both loaders are defensive about column-name casing/whitespace because
in practice these files are not perfectly consistent release to release.

Usage
-----
    # Load + sample 50k (25k/25k) from PhiUSIIL only (the checklist's baseline)
    python load_datasets.py --prasad data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
        --out data/urls/sample_50k.csv --n-per-class 25000

    # Combine PhiUSIIL + a single-file Kaitholikkal (Phase 1.2 "full 200k" option)
    python load_datasets.py \
        --prasad data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
        --kaitholikkal data/urls/raw/Kaitholikkal.csv \
        --out data/urls/sample_100k.csv --n-per-class 50000 \
        --kaitholikkal-holdout data/urls/kaitholikkal_test_set.csv

    # Kaitholikkal distributed as two separate class files instead
    python load_datasets.py \
        --prasad data/urls/raw/PhiUSIIL_Phishing_URL_Dataset.csv \
        --kaitholikkal-phishing data/urls/raw/kaitholikkal_phishing.csv \
        --kaitholikkal-legitimate data/urls/raw/kaitholikkal_legitimate.csv \
        --out data/urls/sample_100k.csv --n-per-class 50000 \
        --kaitholikkal-holdout data/urls/kaitholikkal_test_set.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from utils import get_logger, set_seed, GLOBAL_SEED  # noqa: E402

logger = get_logger("load_datasets")


def load_prasad(path: Path) -> pd.DataFrame:
    """
    Load the Prasad & Chandra (PhiUSIIL) CSV and return a standardized
    [url, label] DataFrame with label 1 = phishing, 0 = legitimate.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    url_col = next((c for c in df.columns if c.strip().lower() == "url"), None)
    label_col = next((c for c in df.columns if c.strip().lower() == "label"), None)
    if url_col is None or label_col is None:
        raise ValueError(f"Prasad & Chandra file missing URL/label columns. Found: {list(df.columns)}")

    out = pd.DataFrame({
        "url": df[url_col].astype(str),
        "label": 1 - df[label_col].astype(int),  # INVERTED: PhiUSIIL 1=legit -> pipeline 1=phish
    })
    out = out.dropna(subset=["url"]).drop_duplicates(subset=["url"]).reset_index(drop=True)

    n_phish = int(out["label"].sum())
    n_legit = len(out) - n_phish
    logger.info(f"Loaded Prasad & Chandra: {len(out)} rows ({n_legit} legit, {n_phish} phish) from {path.name}")
    return out


def load_kaitholikkal(path: Path) -> pd.DataFrame:
    """
    Load a Kaitholikkal CSV/TSV and return a standardized [url, label]
    DataFrame with label 1 = phishing, 0 = legitimate. Auto-detects the
    separator (comma or tab) and is case-insensitive about both the
    label column name ("Type"/"type"/"label") and its string values
    ("Phishing"/"phishing", "legitimate"/"Legitimate"/"benign").
    """
    # Auto-detect separator by sniffing the header line.
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
    sep = "\t" if "\t" in header else ","

    df = pd.read_csv(path, sep=sep)
    df.columns = [c.strip() for c in df.columns]

    url_col = next((c for c in df.columns if c.strip().lower() == "url"), None)
    label_col = next(
        (c for c in df.columns if c.strip().lower() in ("type", "label")), None
    )
    if url_col is None or label_col is None:
        raise ValueError(f"Kaitholikkal file missing url/type column. Found: {list(df.columns)}")

    def map_label(v):
        s = str(v).strip().lower()
        if s in ("phishing", "phish", "1", "bad", "malicious"):
            return 1
        if s in ("legitimate", "legit", "0", "benign", "good"):
            return 0
        return None  # unrecognized value -> dropped below

    out = pd.DataFrame({
        "url": df[url_col].astype(str),
        "label": df[label_col].map(map_label),
    })
    n_dropped = out["label"].isna().sum()
    out = out.dropna(subset=["url", "label"]).drop_duplicates(subset=["url"]).reset_index(drop=True)
    out["label"] = out["label"].astype(int)

    n_phish = int(out["label"].sum())
    n_legit = len(out) - n_phish
    logger.info(f"Loaded Kaitholikkal: {len(out)} rows ({n_legit} legit, {n_phish} phish) from {path.name} "
                f"(sep={'tab' if sep == chr(9) else 'comma'}, {n_dropped} rows dropped for unrecognized label)")
    return out


def load_kaitholikkal_single_label_file(path: Path, forced_label: int) -> pd.DataFrame:
    """
    Load a Kaitholikkal file that is just a list of URLs for ONE class
    (no label column at all — common when the dataset is distributed as
    two separate files, e.g. `phishing.csv` and `legitimate.csv`).
    Every row in this file gets `forced_label` (1 = phishing, 0 = legit).

    Handles files with a header row (a column literally named "url",
    any casing) as well as headerless files that are just one URL per line.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip()
    sep = "\t" if "\t" in first_line else ","

    looks_like_url_already = first_line.lower().startswith(("http://", "https://"))
    if looks_like_url_already:
        # No header -- the first line is already data.
        df = pd.read_csv(path, sep=sep, header=None, names=["url"])
    else:
        df = pd.read_csv(path, sep=sep)
        df.columns = [c.strip() for c in df.columns]
        url_col = next((c for c in df.columns if c.strip().lower() == "url"), None)
        if url_col is None:
            if df.shape[1] == 1:
                # Single unnamed/odd-named column -- assume it's the URL.
                url_col = df.columns[0]
            else:
                raise ValueError(f"Couldn't find a URL column in {path.name}. Found: {list(df.columns)}")
        df = df.rename(columns={url_col: "url"})[["url"]]

    out = df.dropna(subset=["url"])
    out = out[out["url"].astype(str).str.strip() != ""].reset_index(drop=True)
    out["url"] = out["url"].astype(str)
    out["label"] = forced_label

    tag = "phishing" if forced_label == 1 else "legitimate"
    logger.info(f"Loaded Kaitholikkal ({tag} file): {len(out)} rows, all labeled {forced_label}, from {path.name}")
    return out


def sample_balanced(df: pd.DataFrame, n_per_class: int, seed: int = GLOBAL_SEED) -> pd.DataFrame:
    """Sample n_per_class rows from each label, shuffle, and return."""
    legit = df[df["label"] == 0]
    phish = df[df["label"] == 1]

    if len(legit) < n_per_class or len(phish) < n_per_class:
        logger.warning(
            f"Requested {n_per_class}/class but only have {len(legit)} legit, {len(phish)} phish. "
            f"Sampling min available instead."
        )
    n = min(n_per_class, len(legit), len(phish))

    sampled = pd.concat([
        legit.sample(n, random_state=seed),
        phish.sample(n, random_state=seed),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle

    logger.info(f"Sampled {len(sampled)} rows ({n} legit, {n} phish)")
    return sampled


def run(prasad_path: Path, kaitholikkal_path: Path, out_path: Path, n_per_class: int,
        kaitholikkal_holdout_path: Path, seed: int = GLOBAL_SEED,
        kaitholikkal_phishing_path: Path = None, kaitholikkal_legit_path: Path = None):
    set_seed(seed)
    frames = []

    if prasad_path is not None:
        frames.append(load_prasad(prasad_path))

    kait_df = None
    if kaitholikkal_path is not None:
        kait_df = load_kaitholikkal(kaitholikkal_path)
    elif kaitholikkal_phishing_path is not None or kaitholikkal_legit_path is not None:
        if kaitholikkal_phishing_path is None or kaitholikkal_legit_path is None:
            raise ValueError("Kaitholikkal split across two files requires BOTH "
                              "--kaitholikkal-phishing and --kaitholikkal-legitimate.")
        phish_df = load_kaitholikkal_single_label_file(kaitholikkal_phishing_path, forced_label=1)
        legit_df = load_kaitholikkal_single_label_file(kaitholikkal_legit_path, forced_label=0)
        kait_df = pd.concat([phish_df, legit_df], ignore_index=True)

    if kait_df is not None:
        if kaitholikkal_holdout_path is not None:
            # Reserve Kaitholikkal entirely for the Phase 6 generalizability
            # test rather than mixing it into the training sample.
            kaitholikkal_holdout_path.parent.mkdir(parents=True, exist_ok=True)
            kait_df.to_csv(kaitholikkal_holdout_path, index=False)
            logger.info(f"Reserved Kaitholikkal as held-out generalizability test set -> {kaitholikkal_holdout_path}")
        else:
            frames.append(kait_df)

    if not frames:
        raise ValueError("Provide at least --prasad, or a Kaitholikkal source (with no holdout flag).")

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["url"]).reset_index(drop=True)
    logger.info(f"Combined pool: {len(combined)} unique URLs "
                f"({(combined['label'] == 0).sum()} legit, {(combined['label'] == 1).sum()} phish)")

    sampled = sample_balanced(combined, n_per_class, seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(out_path, index=False)
    logger.info(f"Saved sampled URL set -> {out_path}")
    return sampled


def build_parser():
    p = argparse.ArgumentParser(description="Load and sample the Prasad & Chandra / Kaitholikkal datasets.")
    p.add_argument("--prasad", type=Path, default=None, help="Path to the PhiUSIIL CSV")
    p.add_argument("--kaitholikkal", type=Path, default=None,
                    help="Path to a SINGLE Kaitholikkal CSV/TSV that already has both classes "
                         "with a url + type/label column")
    p.add_argument("--kaitholikkal-phishing", type=Path, default=None,
                    help="Path to a Kaitholikkal file containing ONLY phishing URLs "
                         "(use together with --kaitholikkal-legitimate instead of --kaitholikkal, "
                         "if your download is split into two class files)")
    p.add_argument("--kaitholikkal-legitimate", type=Path, default=None,
                    help="Path to a Kaitholikkal file containing ONLY legitimate URLs "
                         "(use together with --kaitholikkal-phishing)")
    p.add_argument("--out", type=Path, required=True, help="Output sampled [url,label] CSV")
    p.add_argument("--n-per-class", type=int, default=25000,
                    help="Rows per class to sample (25000 -> 50k baseline, 50000 -> 100k, 100000 -> 200k)")
    p.add_argument("--kaitholikkal-holdout", type=Path, default=None,
                    help="If set, Kaitholikkal is saved here in full and NOT mixed into --out "
                         "(use this for the Phase 6 generalizability test)")
    p.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.prasad, args.kaitholikkal, args.out, args.n_per_class, args.kaitholikkal_holdout, args.seed,
        args.kaitholikkal_phishing, args.kaitholikkal_legitimate)
