"""Compute 5-minute block respiration-EEG coupling features across all recordings.

Organizes outputs by contiguous valid blocks and stores each block's starting
index within the subject's retained epoch sequence (`keep & (stage >= 0)` in
ascending order) so block features align directly with epoch-level embeddings.

Output: results/_cache/coupling_blocks.npz
  rec        : subject ID per block
  pos        : block start index in the retained (`keep & stage >= 0`) sequence
  n          : number of epochs in the block
  feats      : [N, 15] coupling features (zero-lag corr x5, best-lag corr x5, PAC x5)
  feats_surr : [N, 15] circularly shifted respiration surrogate features
  smode      : modal sleep stage within the block

Note: `pos` indexes the retained (`keep & stage >= 0`) sequence rather than raw
HDF5 epoch indices.
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import model_cross_attention_fusion as caf  # noqa: E402

DATA = ROOT / "data" / "processed" / "tri_epoch" / "train"
OUT = ROOT / "results" / "_cache" / "coupling_blocks.npz"
BLOCK = 10
MAX_BLOCKS = 240         # Cap well above a full night (240 x 5 min = 1200 min)
# Circular-shift surrogate: shift respiration by half a block to preserve its
# amplitude spectrum while breaking temporal alignment with EEG.
SHIFT_FRAC = 0.5


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, length) tuples for contiguous True runs in a boolean mask."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - start)); start = None
    if start is not None:
        out.append((start, len(mask) - start))
    return out


def worker(rec: str):
    torch.set_num_threads(1)
    ex = caf.CouplingExtractor()
    p = DATA / f"{rec}.h5"
    try:
        with h5py.File(p, "r") as f:
            if not {"eeg", "resp", "stage", "keep"} <= set(f):
                return rec, None
            stage = f["stage"][:].astype(np.int64)
            keep = f["keep"][:].astype(bool)
            ok = keep & (stage >= 0)
            if not ok.any():
                return rec, None
            eeg = f["eeg"][:].astype(np.float32)
            resp = f["resp"][:].astype(np.float32)
    except Exception as exc:  # Skip unreadable files without aborting the batch
        return rec, f"ERR {exc}"

    kept_prefix = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])   # Prefix count of valid epochs
    rows = []
    n_blk = 0
    for rs, rl in runs_of(ok):
        nb = rl // BLOCK
        for b in range(nb):
            if n_blk >= MAX_BLOCKS:
                break
            s = rs + b * BLOCK
            e = torch.from_numpy(eeg[s:s + BLOCK]).reshape(1, -1)
            r = torch.from_numpy(resp[s:s + BLOCK]).reshape(1, -1)
            with torch.no_grad():
                c = ex(e, r)[0].numpy().astype(np.float32)
                r_s = torch.roll(r, shifts=int(SHIFT_FRAC * r.shape[-1]), dims=-1)
                c_s = ex(e, r_s)[0].numpy().astype(np.float32)
            pos_in_kept = int(kept_prefix[s])          # Start index in the retained sequence
            seg = stage[s:s + BLOCK]
            smode = int(np.bincount(seg[seg >= 0], minlength=5).argmax())
            rows.append((pos_in_kept, BLOCK, c, smode, c_s))
            n_blk += 1
        if n_blk >= MAX_BLOCKS:
            break
    if not rows:
        return rec, None
    return rec, rows


def main() -> None:
    recs = sorted(p.stem for p in DATA.glob("*.h5"))
    print(f"Records={len(recs)}, BLOCK={BLOCK}, MAX_BLOCKS={MAX_BLOCKS}", flush=True)
    all_rec, all_pos, all_n, all_f, all_s, all_fs = [], [], [], [], [], []
    done = bad = 0
    with Pool(processes=8) as pool:
        for rec, rows in pool.imap_unordered(worker, recs, chunksize=4):
            done += 1
            if isinstance(rows, str):
                print("  ", rec, rows, flush=True); bad += 1; continue
            if rows is None:
                bad += 1; continue
            for s, n, c, sm, cs in rows:
                all_rec.append(rec); all_pos.append(s); all_n.append(n)
                all_f.append(c); all_s.append(sm); all_fs.append(cs)
            if done % 100 == 0:
                print(f"  {done}/{len(recs)} blocks={len(all_rec)}", flush=True)

    np.savez_compressed(
        OUT,
        rec=np.array(all_rec),
        pos=np.array(all_pos, dtype=np.int32),
        n=np.array(all_n, dtype=np.int8),
        feats=np.stack(all_f).astype(np.float32),
        feats_surr=np.stack(all_fs).astype(np.float32),
        smode=np.array(all_s, dtype=np.int8),
    )
    print(f"\nDone: {done} records (skipped/failed: {bad}), blocks={len(all_rec)}")
    print(f"Saved -> {OUT}  ({OUT.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
