#!/usr/bin/env python3
"""PhysioNet Challenge 2018 ("You Snooze, You Win") open dataset downloader.

Dataset overview:
- Source: 1,983 overnight PSG recordings from MGH Sleep Lab, 13 channels at 200 Hz:
  6x EEG (F3-M2/F4-M1/C3-M2/C4-M1/O1-M2/O2-M1), EOG, chin EMG,
  ABD, CHEST, AIRFLOW, SaO2, ECG.
- Partitions: training (994 records with sleep stage and arousal annotations),
  test (989 records, signals only).
- License: ODC-BY 1.0 (cite Ghassemi et al., 2018).

Per-record files:
    {rec}.hea            WFDB header (channels, gains, units)
    {rec}.mat            Signal matrix (MATLAB v4; readable via wfdb.rdrecord)
    {rec}.arousal        WFDB annotations (sleep stages and arousal/respiratory events)
    {rec}-arousal.mat    Challenge scoring mask (skipped by default)

Usage:
    python scripts/download_challenge2018.py --list
    python scripts/download_challenge2018.py --record tr03-0005
    python scripts/download_challenge2018.py --subjects 100
    python scripts/download_challenge2018.py --subjects 100 --seed 0
    python scripts/download_challenge2018.py --subjects 5 --test-set

Downloads from the public AWS S3 mirror by default; pass `--web` to use
physionet.org directly. Existing non-empty files are skipped automatically,
and downloads write to `.part` files before atomic rename.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from download_physionet_utils import download_file as http_get

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw" / "challenge2018"
# Use S3 mirror for large files; fetch small metadata files directly from PhysioNet.
BASE_S3 = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0"
BASE_WEB = "https://physionet.org/files/challenge-2018/1.0.0"


def load_records(refresh: bool = False) -> list[str]:
    """Load the RECORDS index (e.g. training/tr14-0276/tr14-0276), cached locally."""
    cache = DATA_DIR / "RECORDS"
    if refresh or not cache.exists():
        print("Fetching RECORDS list...")
        http_get(f"{BASE_WEB}/RECORDS", cache, force=refresh)
    return [l.strip() for l in cache.read_text().splitlines() if l.strip()]


def download_record(line: str, base: str, with_mask: bool, force: bool = False) -> int:
    """Download all requested files for one record path (e.g. training/tr14-0276/tr14-0276)."""
    rec = line.split("/")[-1]
    exts = [".hea", ".mat", ".arousal"] + (["-arousal.mat"] if with_mask else [])
    got = 0
    for ext in exts:
        name = rec + ext
        dest = DATA_DIR / line.split("/")[0] / rec / name
        print(f"  {name}")
        got += http_get(f"{base}/{line}{ext}", dest, force=force)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="Print record counts and prefix distribution")
    ap.add_argument("--record", action="append", default=None,
                    help="Download specific record ID(s) (repeatable), e.g. tr03-0005")
    ap.add_argument("--subjects", type=int, default=None, metavar="N",
                    help="Download N records (first N by default, or random sample with --seed)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed for reproducible subject sampling")
    ap.add_argument("--test-set", action="store_true", help="Download from the test partition (signals only, no annotations)")
    ap.add_argument("--with-mask", action="store_true", help="Include the challenge scoring mask (-arousal.mat)")
    ap.add_argument("--web", action="store_true", help="Download from physionet.org instead of the AWS S3 mirror")
    ap.add_argument("--force", action="store_true", help="Re-download existing files")
    ap.add_argument("--refresh", action="store_true", help="Force refresh of the cached RECORDS file")
    args = ap.parse_args()

    base = BASE_WEB if args.web else BASE_S3

    lines = load_records(args.refresh)
    part = "test" if args.test_set else "training"
    pool = [l for l in lines if l.startswith(part + "/")]
    names = [l.split("/")[-1] for l in pool]

    if args.list:
        print(f"Total {len(lines)} records ("
              f"training: {sum(l.startswith('training/') for l in lines)}, "
              f"test: {sum(l.startswith('test/') for l in lines)})")
        print(f"{part} prefix distribution:", dict(Counter(n.split('-')[0] for n in names)))
        print("First 5:", names[:5])
        return 0

    # Download subject metadata (age/sex) once
    meta = DATA_DIR / "age-sex.csv"
    if not meta.exists():
        print("Fetching metadata age-sex.csv")
        http_get(f"{BASE_WEB}/age-sex.csv", meta)

    if args.record:
        want = set(args.record)
        chosen = [l for l in pool if l.split("/")[-1] in want]
        missing = want - {l.split("/")[-1] for l in chosen}
        if missing:
            print(f"Records not found: {sorted(missing)}", file=sys.stderr)
            return 2
    elif args.subjects:
        n = min(args.subjects, len(pool))
        if args.seed is not None:
            chosen = random.Random(args.seed).sample(pool, n)
        else:
            chosen = pool[:n]
    else:
        ap.print_help()
        return 0

    print(f"Downloading {len(chosen)} records ({part} partition) to {DATA_DIR}")
    total = 0
    for i, line in enumerate(chosen, 1):
        print(f"[{i}/{len(chosen)}] {line}")
        total += download_record(line, base, args.with_mask, force=args.force)
    print(f"Done: downloaded {total / 1e9:.2f} GB to {DATA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
