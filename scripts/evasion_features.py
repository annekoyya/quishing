"""
evasion_features.py
--------------------
Item 8 — URL evasion-technique detection: shorteners, nested/redirect
URLs, percent-encoding, homoglyphs.

DESIGN CHOICE: this is a SEPARATE, ADDITIVE module rather than a change
to lexical.py. lexical.py's 9 scalars + TF-IDF are validated against
your proposal's exact Methodology (4.2.3) spec -- adding columns there
would break that 1-to-1 correspondence. This script instead produces a
supplementary CSV of 8 extra evasion features per URL, which you can
either (a) report and discuss separately as an ablation/robustness
extension, or (b) concatenate onto the lexical vector yourself if you
decide to extend the proposal's feature count.

No network calls are made -- shortener detection is a static domain
list, not a live redirect-follow (following redirects would defeat the
"offline, no server contact" design goal stated in your proposal).

Usage
-----
    python evasion_features.py --manifest data/qr_images/manifest.csv \
                                --imgdir data/qr_images \
                                --out data/features/evasion_features.csv
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from lexical import decode_qr  # reuse the same pyzbar decode logic
from utils import get_logger  # noqa: E402

logger = get_logger("evasion_features")

# A representative (not exhaustive) list of known URL-shortener domains.
# Extend this list from a maintained source if you need broader coverage.
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bl.ink", "cutt.ly", "rebrand.ly", "shorte.st", "tiny.cc",
    "rb.gy", "shorturl.at", "s.id", "v.gd", "clck.ru", "qr.ae", "lnkd.in",
    "soo.gd", "y2u.be", "youtu.be", "amzn.to", "fb.me", "wp.me", "dlvr.it",
    "trib.al", "po.st", "mcaf.ee", "chart.io", "zpr.io", "tny.im", "kutt.it",
    "shrtco.de", "linktr.ee", "smarturl.it", "urlz.fr", "tr.im", "x.co",
    "vur.me", "twurl.nl", "u.to", "1url.com", "hyperurl.co", "gg.gg",
    "shorturl.com", "clicky.me", "bitly.com", "shortlink.co", "tiny.pl",
    "ln.run", "surl.li", "spoo.me", "shrtn.ly", "flip.it", "tiny.ie",
    "cli.re", "l.ead.me", "reurl.cc",
}

CYRILLIC_LATIN_LOOKALIKES = set("аеорсухАЕОРСУХ")  # common Cyrillic homoglyphs of Latin letters


def is_shortened(hostname: str) -> tuple:
    host = hostname.lower().lstrip("www.")
    if host in SHORTENER_DOMAINS:
        return True, host
    return False, ""


def has_homoglyphs(url: str) -> bool:
    """Detect mixed-script confusables (e.g. Cyrillic 'а' standing in for
    Latin 'a') -- a classic typosquatting technique that plain ASCII
    string checks miss entirely."""
    return any(c in CYRILLIC_LATIN_LOOKALIKES for c in url)


def extract_evasion_features(url: str) -> dict:
    parsed = urlparse(url)
    hostname = parsed.netloc.split(":")[0]

    shortened, shortener_domain = is_shortened(hostname)

    decoded_once = unquote(url)
    percent_encoding_count = url.count("%")

    query_params = parse_qs(parsed.query)
    nested_urls = []
    for values in query_params.values():
        for v in values:
            v_decoded = unquote(v)
            if v_decoded.lower().startswith(("http://", "https://")):
                nested_urls.append(v_decoded)

    has_redirect_param = any(
        k.lower() in ("url", "redirect", "next", "return", "returnto", "dest",
                      "destination", "continue", "target", "goto", "u", "r")
        for k in query_params.keys()
    )

    return {
        "is_shortened": int(shortened),
        "shortener_domain": shortener_domain,
        "percent_encoding_count": percent_encoding_count,
        "has_nested_url": int(len(nested_urls) > 0),
        "nested_url_depth": len(nested_urls),
        "has_redirect_param": int(has_redirect_param),
        "is_heavily_encoded": int(percent_encoding_count >= 5),
        "has_homoglyphs": int(has_homoglyphs(url)),
    }


def run(manifest_path: Path, imgdir: Path, out_path: Path):
    manifest = pd.read_csv(manifest_path)
    rows = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Evasion features"):
        url = decode_qr(imgdir / row["filename"])
        if url is None:
            feats = {k: 0 for k in [
                "is_shortened", "percent_encoding_count", "has_nested_url",
                "nested_url_depth", "has_redirect_param", "is_heavily_encoded",
                "has_homoglyphs",
            ]}
            feats["shortener_domain"] = ""
        else:
            feats = extract_evasion_features(url)
        feats["filename"] = row["filename"]
        feats["label"] = row["label"]
        rows.append(feats)

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    n_shortened = df["is_shortened"].sum()
    n_nested = df["has_nested_url"].sum()
    logger.info(f"Wrote {len(df)} rows -> {out_path}")
    logger.info(f"Shortened URLs detected: {n_shortened}/{len(df)}, "
                f"nested-URL params: {n_nested}/{len(df)}")
    return df


def build_parser():
    p = argparse.ArgumentParser(description="Detect URL evasion techniques (shorteners, nested URLs, encoding).")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imgdir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run(args.manifest, args.imgdir, args.out)
