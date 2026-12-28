"""Download the UCI Appliances Energy Prediction dataset.

Run ``python scripts/download_data.py`` from the project root.  The script
tries the canonical UCI CSV endpoint first and falls back to the official ZIP
archive.  The downloaded file is ``data/raw/energydata_complete.csv``.
"""
from __future__ import annotations

import io
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DEST = RAW_DIR / "energydata_complete.csv"

CSV_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
ZIP_URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"


def _context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    # Some Windows/Python installations lack the UCI root certificate in the
    # local trust store.  The dataset is public and non-sensitive, so a
    # one-off unverified download is acceptable here.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _download(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, context=_context(), timeout=timeout) as response:
        return response.read()


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Dataset already exists: {DEST} ({DEST.stat().st_size:,} bytes)")
        return 0

    print("Downloading the UCI Appliances Energy Prediction dataset ...")
    try:
        data = _download(CSV_URL)
        DEST.write_bytes(data)
    except Exception as exc:
        print(f"CSV download failed ({exc}); trying the ZIP archive ...")
        raw = _download(ZIP_URL)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            member = next(
                name for name in archive.namelist()
                if name.lower().endswith("energydata_complete.csv")
            )
            DEST.write_bytes(archive.read(member))

    print(f"Saved: {DEST} ({DEST.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
