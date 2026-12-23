#!/usr/bin/env python3
"""Build 128 Hz thoracic effort (CHEST) epoch cache for respiratory event detection.

Aligned with `build_epoch_dataset.py --pipeline train`:
- Reads the CHEST channel from `data/raw/challenge2018/training/{rec}/{rec}.mat`
  via MAT v4 memmap after resolving its channel index from `{rec}.hea` (200 Hz).
- Resamples with `scipy.signal.resample_poly(x, 16, 25)[:(len(x)*128)//200]`.
- Applies record-wise z-scoring, replaces non-finite values with 0, clips to
  [-20, 20], and saves float16 `(n_epochs, 3840)` matching `tri_epoch/train/{rec}.h5`.
- Uses atomic writes (`.tmp.npy` + `os.replace`) and skips valid existing outputs.

Output: data/processed/chest_epoch/{rec}.npy
Usage:
    python scripts/build_chest_dataset.py --smoke 3
    python scripts/build_chest_dataset.py --workers 6
"""
from __future__ import annotations

import argparse
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
import scipy.signal as ss

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "challenge2018" / "training"
H5_TRAIN = ROOT / "data" / "processed" / "tri_epoch" / "train"
OUT = ROOT / "data" / "processed" / "chest_epoch"

FS = 128.0
FS_IN = 200.0
EPOCH_N = 3840  # 30 s @ 128 Hz


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_hea_channel(hea_path: Path, target: str = "CHEST") -> tuple[int, int]:
    """Parse a WFDB .hea header, validate 200 Hz sampling rate, and return (n_ch, target_idx)."""
    lines = [ln.strip() for ln in hea_path.read_text(encoding="utf-8", errors="ignore").splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    header = lines[0].split()
    n_ch = int(header[1])
    fs = float(header[2].split("/")[0])
    if abs(fs - FS_IN) > 1e-3:
        raise ValueError(f"{hea_path.name}: unexpected fs={fs}")
    ch_names = []
    for ln in lines[1: 1 + n_ch]:
        parts = ln.split()
        ch_names.append(parts[-1])
    if target not in ch_names:
        raise ValueError(f"{hea_path.name}: missing {target} in {ch_names}")
    return n_ch, ch_names.index(target)


def read_mat_v4_channel(mat_path: Path, ch: int, n_ch: int) -> np.ndarray:
    with open(mat_path, "rb") as f:
        _typ, rows, _cols, _imagf, namelen = struct.unpack("<5i", f.read(20))
        f.read(namelen)
    if rows != n_ch:
        raise ValueError(f"{mat_path.name}: rows={rows} != n_ch={n_ch}")
    data = np.memmap(mat_path, dtype="<i2", mode="r", offset=20 + namelen)
    return np.asarray(data[ch::n_ch], dtype=np.float64)


def resample_train(x: np.ndarray) -> np.ndarray:
    n_out = (len(x) * 128) // 200
    y = ss.resample_poly(x, 16, 25)
    return y[:n_out]


def zscore(x: np.ndarray) -> np.ndarray:
    m, s = float(np.nanmean(x)), float(np.nanstd(x))
    return (x - m) / s if s > 0 else (x - m)


def build_one(rec: str, redo: bool = False) -> tuple[str, str]:
    h5_path = H5_TRAIN / f"{rec}.h5"
    out_path = OUT / f"{rec}.npy"
    with h5py.File(h5_path, "r") as f:
        n_ep = int(f["stage"].shape[0])

    if out_path.exists() and not redo:
        try:
            arr = np.load(out_path, mmap_mode="r")
            if arr.shape == (n_ep, EPOCH_N) and arr.dtype == np.float16:
                return rec, "skip"
        except Exception:
            pass

    rec_dir = RAW / rec
    hea_path = rec_dir / f"{rec}.hea"
    mat_path = rec_dir / f"{rec}.mat"
    n_ch, ch_idx = parse_hea_channel(hea_path, "CHEST")
    raw = read_mat_v4_channel(mat_path, ch_idx, n_ch)
    y = zscore(resample_train(raw))
    y = np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)
    need = n_ep * EPOCH_N
    if len(y) < need:
        raise RuntimeError(f"{rec}: CHEST len {len(y)} < need {need}")
    ep = np.ascontiguousarray(y[:need].reshape(n_ep, EPOCH_N), dtype=np.float16)

    tmp = out_path.with_name(f"{rec}.tmp.npy")
    np.save(tmp, ep)
    os.replace(tmp, out_path)
    return rec, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="Process only the first N records as a smoke check")
    ap.add_argument("--workers", type=int, default=6, help="Number of worker processes (each capped at 1 BLAS thread)")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    recs = sorted(p.stem for p in H5_TRAIN.glob("*.h5"))
    if args.smoke > 0:
        recs = recs[: args.smoke]

    _log(f"Building CHEST 128 Hz epoch cache: {len(recs)} records, workers={args.workers}")
    t0 = time.time()
    n_ok = n_skip = 0
    errors = []

    if args.workers <= 1 or len(recs) <= 3:
        for i, rec in enumerate(recs, 1):
            _, st = build_one(rec, args.redo)
            n_ok += (st == "ok")
            n_skip += (st == "skip")
            if i % 50 == 0 or i == len(recs):
                _log(f"Progress {i}/{len(recs)} (ok={n_ok}, skip={n_skip}, {time.time()-t0:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(build_one, rec, args.redo): rec for rec in recs}
            done = 0
            for fut in as_completed(futs):
                rec = futs[fut]
                try:
                    _, st = fut.result()
                    n_ok += (st == "ok")
                    n_skip += (st == "skip")
                except Exception as exc:
                    errors.append((rec, f"{type(exc).__name__}: {exc}"))
                done += 1
                if done % 100 == 0 or done == len(recs):
                    _log(f"Progress {done}/{len(recs)} (ok={n_ok}, skip={n_skip}, err={len(errors)}, {time.time()-t0:.1f}s)")

    if errors:
        _log(f"[ERROR] {len(errors)} records failed, first 5: {errors[:5]}")
        raise SystemExit(1)

    # Spot-check finiteness and scale on the first and last built files
    for rec in (recs[0], recs[-1]):
        a = np.load(OUT / f"{rec}.npy")
        assert np.isfinite(a).all(), f"{rec}: non-finite values detected"
        af = a.astype(np.float32)
        _log(f"  Check {rec}: shape={a.shape} dtype={a.dtype} mean={af.mean():.3f} std={af.std():.3f}")

    _log(f"Completed: ok={n_ok}, skip={n_skip}, elapsed={time.time()-t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
