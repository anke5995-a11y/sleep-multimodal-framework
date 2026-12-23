"""Build supplemental 7-channel epoch tensors (F3/F4/C3/O1/O2/EOG/EMG).

Reads epoch counts, sleep stage labels, and QC masks from existing single-channel
`tri_epoch/official/*.h5` files so multi-channel models align epoch-for-epoch with
single-channel baselines. Resamples and record-wise z-scores the 7 additional
channels (C4-M1 is already stored in the base HDF5) into shape (n_epochs, 7, 3840).

Outputs:
    data/processed/multi_npy/{rec}.npy   (--format npy, default)
    data/processed/multi_epoch/{rec}.h5  (--format h5, dataset: eeg_extra + stage/keep)

Usage:
    python scripts/build_multichannel_dataset.py [--n-records 994]
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from utils.io import atomic_save_npy, log as _log  # noqa: E402
from utils.signal import (  # noqa: E402
    FS_OUT as FS,
    read_mat_v4_channel,
    resample_official,
    resample_train,
    zscore_clip,
)

EPOCH_S = 30.0
EPOCH_N = int(FS * EPOCH_S)

RAW = ROOT / "data" / "raw" / "challenge2018" / "training"
H5 = ROOT / "data" / "processed" / "tri_epoch" / "official"
OUT_NPY = ROOT / "data" / "processed" / "multi_npy"
OUT_H5 = ROOT / "data" / "processed" / "multi_epoch"
EXTRA = {"F3": 0, "F4": 1, "C3": 2, "O1": 4, "O2": 5, "EOG": 6, "EMG": 7}


def read_channel(path: Path, ch: int, n_ch: int = 13):
    return read_mat_v4_channel(path, ch)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-records", type=int, default=10 ** 6)
    ap.add_argument("--shard", type=int, default=0, help="Shard index (0..nshard-1)")
    ap.add_argument("--nshard", type=int, default=1, help="Total number of shards")
    ap.add_argument("--format", choices=["npy", "h5"], default="npy",
                    help="Output format: npy -> multi_npy or h5 -> multi_epoch")
    ap.add_argument("--pipeline", choices=["official", "train"], default="official",
                    help="Resampling pipeline: official (60 Hz Butterworth + linear interp) or train (resample_poly)")
    args = ap.parse_args()
    import h5py

    out_dir = OUT_NPY if args.format == "npy" else OUT_H5
    out_dir.mkdir(parents=True, exist_ok=True)
    resamp = resample_official if args.pipeline == "official" else resample_train
    recs = sorted(p.stem for p in H5.glob("*.h5"))
    recs = recs[: args.n_records]
    if args.nshard > 1:
        recs = recs[args.shard:: args.nshard]
    t0 = time.time()
    done = 0
    for rec in recs:
        ext_suf = ".npy" if args.format == "npy" else ".h5"
        out_path = out_dir / f"{rec}{ext_suf}"
        if out_path.exists():
            done += 1
            continue
        src = RAW / rec / f"{rec}.mat"
        if not src.exists():
            continue
        with h5py.File(H5 / f"{rec}.h5", "r") as f:
            n_ep = int(f.attrs["n_epochs"])
            stage = f["stage"][:]
            keep = f["keep"][:]
        chans = []
        for name, idx in EXTRA.items():
            x = read_channel(src, idx)
            y = zscore_clip(resamp(x), clip=20.0)
            need = n_ep * EPOCH_N
            if len(y) < need:
                raise RuntimeError(f"{rec}: {name} insufficient samples {len(y)} < {need}")
            chans.append(y[:need].reshape(n_ep, EPOCH_N).astype(np.float16))
        X = np.stack(chans, axis=1)
        if args.format == "npy":
            atomic_save_npy(out_path, X)
        else:
            tmp = out_path.with_suffix(".h5.tmp")
            with h5py.File(tmp, "w") as f:
                f.create_dataset("eeg_extra", data=X, compression=None)
                f.create_dataset("stage", data=stage)
                f.create_dataset("keep", data=keep)
                f.attrs.update({"subject": rec, "fs": FS, "n_epochs": n_ep,
                                "channels": ",".join(EXTRA), "source": str(src), "pipeline": args.pipeline})
            os.replace(tmp, out_path)
        done += 1
        if done % 20 == 0:
            _log(f"{done}/{len(recs)} ({time.time()-t0:.0f}s, {(time.time()-t0)/done:.1f}s/rec)")
    _log(f"Done {done} records -> {out_dir} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
