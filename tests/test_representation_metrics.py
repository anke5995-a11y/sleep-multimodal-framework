"""Unit tests for chunked retrieval & near-neighbor audit in src/analysis/representation_metrics.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src" / "analysis") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "analysis"))

import representation_metrics as rm  # noqa: E402


def test_chunked_retrieval_matches_dense_and_audits_neighbors():
    rng = np.random.default_rng(42)
    n, d = 120, 16
    zq = rng.normal(size=(n, d)).astype(np.float32)
    zg = zq + 0.4 * rng.normal(size=(n, d)).astype(np.float32)
    # Create deliberately identical adjacent neighbor (i+1) for every even index of same subject
    meta = [(i // 20, i % 20) for i in range(n)]
    for i in range(0, n, 2):
        zg[i + 1] = zq[i] * 1.0  # closer than noisy true pair zg[i]

    # Even indices match zg[i] (noisy) AND zg[i+1] (identical neighbor); odd indices match zg[i] only via noise
    # With masking enabled (exclude_radius=10): near_neighbor_top1_rate MUST be 0.0 and even indices match true pair
    res_masked = rm.retrieval(zq, zg, q_meta=meta, g_meta=meta, exclude_radius=10, chunk_size=17)
    assert res_masked["near_neighbor_top1_rate"] == 0.0
    assert res_masked["top1"] >= 0.45

    # With masking disabled (exclude_radius=None): near_neighbor_top1_rate MUST detect leakage (> 0.3)
    res_unmasked = rm.retrieval(zq, zg, q_meta=meta, g_meta=meta, exclude_radius=None, chunk_size=17)
    assert res_unmasked["near_neighbor_top1_rate"] > 0.30
    assert res_masked["top1"] > res_unmasked["top1"] + 0.30

    # Chunk-size invariance: chunk_size=7 vs chunk_size=500 must match identically
    res_small = rm.retrieval(zq, zg, q_meta=meta, g_meta=meta, exclude_radius=10, chunk_size=7)
    res_full = rm.retrieval(zq, zg, q_meta=meta, g_meta=meta, exclude_radius=10, chunk_size=500)
    for k in ("top1", "top5", "median_rank", "mrr", "near_neighbor_top1_rate"):
        assert np.isclose(res_small[k], res_full[k], atol=1e-9)
