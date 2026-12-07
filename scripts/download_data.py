"""Download the UCI "Default of Credit Card Clients" dataset.

Source : https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
License: CC BY 4.0 (Yeh, I. C. & Lien, C. H., 2009). No login needed.

The zip contains one Excel file. We convert it to CSV once so the rest of the
project only needs pandas (no Excel reader).

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CSV_PATH = RAW_DIR / "default_credit_card_clients.csv"
EXPECTED_ROWS = 30_000


def main() -> int:
    if CSV_PATH.exists():
        print(f"Already downloaded: {CSV_PATH}")
        return 0

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "credit-risk-model/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = resp.read()
    print(f"  got {len(payload) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        xls_names = [n for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx"))]
        if not xls_names:
            raise RuntimeError(f"No Excel file found in zip: {zf.namelist()}")
        with zf.open(xls_names[0]) as fh:
            # Row 0 holds generic names (X1..X23, Y); row 1 holds the real names.
            df = pd.read_excel(io.BytesIO(fh.read()), header=1)

    df = df.rename(columns={"default payment next month": "default"})
    if len(df) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")

    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} cols -> {CSV_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
