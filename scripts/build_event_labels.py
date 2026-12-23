"""Build epoch-level binary respiratory event labels for auxiliary supervision.

An epoch (30 s) is labeled 1 if its union overlap with any `resp_*` event
(central, obstructive, mixed apnea, or hypopnea) is >= `--min-overlap` seconds
(default 15 s, half an epoch), and 0 otherwise. Unscored epochs (stage == -1)
are written as 0 and filtered downstream via the `keep` mask.

Output: data/processed/event_labels/{rec}.npy (int8, length = number of epochs in HDF5).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from utils.io import atomic_save_npy  # noqa: E402

EVENTS = ROOT / "results" / "arousal_events.json"
H5_DIRS = [ROOT / "data" / "processed" / "tri_epoch" / "train",
           ROOT / "data" / "processed" / "tri_epoch" / "official"]
OUT = ROOT / "data" / "processed" / "event_labels"
EPOCH = 30.0


def find_h5(rec: str) -> Path | None:
    for d in H5_DIRS:
        p = d / f"{rec}.h5"
        if p.exists():
            return p
    return None


def _merged_overlap(intervals: list[tuple[float, float]]) -> float:
    """Compute union length of (lo, hi) intervals inside one epoch."""
    if not intervals:
        return 0.0
    intervals.sort()
    tot = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi:
            if hi > cur_hi:
                cur_hi = hi
        else:
            tot += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return tot + (cur_hi - cur_lo)


def build_one(rec: str, ev: dict, min_overlap: float) -> np.ndarray | None:
    p = find_h5(rec)
    if p is None:
        return None
    with h5py.File(p, "r") as f:
        n_ep = int(f["stage"].shape[0])
    y = np.zeros(n_ep, dtype=np.int8)
    by_ep: dict[int, list[tuple[float, float]]] = {}
    spans = [(a, b) for k, v in ev["events"].items() if k.startswith("resp_")
             for a, b in v]
    for t0, t1 in spans:
        e0 = max(int(np.floor(t0 / EPOCH)), 0)
        e1 = min(int(np.ceil(t1 / EPOCH)), n_ep)
        for e in range(e0, e1):
            lo = max(t0, e * EPOCH)
            hi = min(t1, (e + 1) * EPOCH)
            if hi > lo:
                by_ep.setdefault(e, []).append((lo, hi))
    for e, ivs in by_ep.items():
        if _merged_overlap(ivs) >= min_overlap:
            y[e] = 1
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-overlap", type=float, default=15.0)
    ap.add_argument("--n-records", type=int, default=10 ** 6)
    ap.add_argument("--redo", action="store_true", help="Overwrite existing .npy files instead of skipping")
    args = ap.parse_args()

    ev = json.loads(EVENTS.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    recs = sorted(ev)[: args.n_records]
    n_pos = n_tot = n_made = 0
    made_paths: list[Path] = []
    for i, rec in enumerate(recs, 1):
        out_p = OUT / f"{rec}.npy"
        if out_p.exists() and not args.redo:
            y = np.load(out_p)
        else:
            y = build_one(rec, ev[rec], args.min_overlap)
            if y is None:
                continue
            atomic_save_npy(out_p, y)
        made_paths.append(out_p)
        n_pos += int(y.sum())
        n_tot += int(y.size)
        n_made += 1
        if i % 200 == 0:
            print(f"  {i}/{len(recs)}  cumulative positive rate {n_pos/max(n_tot,1)*100:.2f}%",
                  flush=True)

    print(f"\nDone {n_made} records -> {OUT}")
    print(f"Total epochs {n_tot:,}, event-positive {n_pos:,} ({n_pos/max(n_tot,1)*100:.2f}%)")
    if made_paths:
        rates = [float(np.load(p).mean()) for p in made_paths[:400]]
        print(f"Per-record positive rate: median {np.median(rates)*100:.2f}%  "
              f"p10 {np.percentile(rates,10)*100:.2f}%  "
              f"p90 {np.percentile(rates,90)*100:.2f}%")


if __name__ == "__main__":
    main()
