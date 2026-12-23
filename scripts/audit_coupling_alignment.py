"""Expand block-level coupling features to per-epoch rows and verify alignment.

Uses a single shared indexing convention across downstream scripts:
  pos = starting index of the block within kept (keep & stage >= 0) epochs
  row = subject row offset + pos .. pos + n
Self-check compares block modal stage (`smode`) against epoch stage labels;
shift=0 must yield the highest agreement rate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent.parent / "results" / "_cache"
BLOCKS = CACHE / "coupling_blocks.npz"


def load_blocks(rec_names: list[str], counts: np.ndarray, key: str = "feats"):
    """Load block features (`feats` for real coupling or `feats_surr` for shifted surrogate)."""
    z = np.load(BLOCKS, allow_pickle=True)
    if key not in z.files:
        raise KeyError(f"{key} not found in {BLOCKS.name} (rerun build_coupling_blocks.py)")
    rec, pos, n, feats = z["rec"], z["pos"], z["n"], z[key]
    smode = z["smode"] if "smode" in z.files else None
    offset = np.concatenate([[0], np.cumsum(counts)])
    index = {str(r): i for i, r in enumerate(rec_names)}
    N = int(counts.sum())
    C = np.full((N, feats.shape[1]), np.nan, dtype=np.float32)
    BLK = np.full(N, -1, dtype=np.int32)
    SM = np.full(N, -1, dtype=np.int8)
    miss = 0
    for bi, (r, p, k, f) in enumerate(zip(rec, pos, n, feats)):
        i = index.get(str(r))
        if i is None:
            miss += int(k); continue
        s = int(offset[i]) + int(p)
        e = min(s + int(k), int(offset[i + 1]))
        if e <= s:
            miss += int(k); continue
        C[s:e] = f
        BLK[s:e] = bi
        if smode is not None:
            SM[s:e] = int(smode[bi])
        miss += int(k) - (e - s)
    return C, BLK, SM, miss


def check_alignment(SMODE: np.ndarray, stage: np.ndarray,
                    shifts=(0, 5, 17, 41, 97)) -> tuple[float, int, dict]:
    """Compare block modal stage against epoch stage labels across circular shifts.

    Blocks can span transitions so shift=0 is below 1.0, but shift=0 must exceed
    every non-zero shift. Returns (agree0, n_rows, {shift: agree}).
    """
    m = SMODE >= 0
    if not m.any():
        return float("nan"), 0, {}
    out = {}
    for sh in shifts:
        st = np.roll(stage, sh) if sh else stage
        out[sh] = float((SMODE[m] == st[m]).mean())
    return out[0], int(m.sum()), out
