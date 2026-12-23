#!/usr/bin/env python3
"""UCDDB (St. Vincent's University Hospital / UCD Sleep Apnea Database) downloader.

Dataset overview:
- 25 overnight PSG recordings from subjects with suspected sleep-disordered
  breathing (AHI 1.7-90.9).
- Channels and sampling rates: C3A2/C4A1 (128 Hz), ECG (128 Hz), EOG/EMG (64 Hz),
  Flow/ribcage/abdo (8 Hz), SpO2/Pulse (8 Hz).
- Annotations: `_stage.txt` (30 s R&K sleep stages) and `_respevt.txt`
  (respiratory events: O/C/M apneas, HYP hypopneas, PB/CS periodic breathing).

Usage:
    python scripts/download_ucddb.py                    # All 25 records (no Holter)
    python scripts/download_ucddb.py --records ucddb002 # Single record
    python scripts/download_ucddb.py --with-lifecard    # Include 3-lead Holter ECG

Downloads from the public AWS S3 mirror by default; pass `--web` for physionet.org.
License: ODC-BY 1.0.
"""

import argparse
import sys
from pathlib import Path

from download_physionet_utils import download_file as http_get

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw" / "ucddb"
BASE_S3 = "https://physionet-open.s3.amazonaws.com/ucddb/1.0.0"
BASE_WEB = "https://physionet.org/files/ucddb/1.0.0"


def load_record_ids(refresh: bool = False) -> list[str]:
    """Parse unique record IDs from the RECORDS file (e.g. ucddb002.rec / ucddb002_lifecard.edf)."""
    cache = DATA_DIR / "RECORDS"
    if refresh or not cache.exists():
        print("Fetching RECORDS list...")
        http_get(f"{BASE_WEB}/RECORDS", cache, force=refresh)
    ids = set()
    for line in cache.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        name = line.split("/")[-1].replace("_lifecard.edf", "").replace(".rec", "")
        ids.add(name)
    return sorted(ids)


def download_record(rec: str, base: str, with_lifecard: bool, force: bool = False) -> int:
    got = 0
    # Download smaller annotation files before the larger EDF recording
    files = [rec + "_stage.txt", rec + "_respevt.txt", rec + ".rec"]
    if with_lifecard:
        files.append(rec + "_lifecard.edf")
    for name in files:
        print(f"  {name}")
        got += http_get(f"{base}/{name}", DATA_DIR / name, force=force)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", default=None,
                    help="Record ID(s) to download, e.g. ucddb002 (default: all 25 records)")
    ap.add_argument("--with-lifecard", action="store_true", help="Also download 3-lead Holter ECG (_lifecard.edf)")
    ap.add_argument("--web", action="store_true", help="Download from physionet.org instead of the AWS S3 mirror")
    ap.add_argument("--force", action="store_true", help="Re-download existing files")
    ap.add_argument("--refresh", action="store_true", help="Force refresh of the cached RECORDS file")
    args = ap.parse_args()

    base = BASE_WEB if args.web else BASE_S3
    all_ids = load_record_ids(args.refresh)
    if args.records:
        missing = [r for r in args.records if r not in all_ids]
        if missing:
            print(f"Records not found: {missing} (available: {all_ids[:5]}...)", file=sys.stderr)
            return 2
        chosen = args.records
    else:
        chosen = all_ids

    # Download subject metadata table (age/BMI/AHI covariates)
    meta = DATA_DIR / "SubjectDetails.xls"
    if not meta.exists():
        print("Fetching metadata SubjectDetails.xls")
        http_get(f"{BASE_WEB}/SubjectDetails.xls", meta)

    print(f"Downloading {len(chosen)} records to {DATA_DIR}")
    total = 0
    for i, rec in enumerate(chosen, 1):
        print(f"[{i}/{len(chosen)}] {rec}")
        total += download_record(rec, base, args.with_lifecard, force=args.force)
    print(f"Done: downloaded {total / 1e9:.2f} GB to {DATA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
