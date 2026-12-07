"""Download the UCI "Statlog (German Credit Data)" dataset.

Source : https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
License: CC BY 4.0 (Hofmann, H., 1994). No login needed. About 30 KB.

1,000 loan applicants from a German bank, each labelled good or bad credit risk.

Usage:
    python scripts/download_german.py
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "german.data"


def main() -> int:
    if OUT.exists():
        print(f"Already downloaded: {OUT}")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "credit-risk-model/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        OUT.write_bytes(zf.read("german.data"))
    rows = OUT.read_text().strip().splitlines()
    if len(rows) != 1000:
        raise RuntimeError(f"Expected 1000 rows, got {len(rows)}")
    print(f"Saved {len(rows)} rows -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
