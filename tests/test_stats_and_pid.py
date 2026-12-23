"""Unit tests for tie-safe partial Spearman, LOSO jackknife, and MMI-PID identities."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.stats import loso_jackknife, partial_spearman  # noqa: E402
from audit_association_redundancy import regression_pid_bootstrap  # noqa: E402


def test_partial_spearman_invariant_to_row_order_under_heavy_ties():
    """Integer peak times with heavy ties must yield identical partial r regardless of row ordering."""
    rng = np.random.default_rng(7)
    x = rng.integers(-5, 6, size=100).astype(float)
    z = rng.integers(10, 60, size=100).astype(float)
    y = x + rng.integers(-2, 3, size=100).astype(float)

    r_orig = partial_spearman(x, y, z)
    for seed in range(5):
        perm = np.random.default_rng(seed + 100).permutation(len(x))
        r_perm = partial_spearman(x[perm], y[perm], z[perm])
        assert np.isclose(r_orig, r_perm, atol=1e-12), f"Order-dependent tie bug: {r_orig} vs {r_perm}"


def test_loso_jackknife_exact_se():
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    folds = np.array([np.delete(vals, i).mean() for i in range(len(vals))])
    res = loso_jackknife(float(vals.mean()), folds)
    # Jackknife SE of sample mean equals exact s / sqrt(n)
    expected_se = float(vals.std(ddof=1) / np.sqrt(len(vals)))
    assert np.isclose(res["jackknife_se"], expected_se, atol=1e-4)
    assert res["n_folds"] == 5


def test_regression_pid_rank_calibrated_survives_scale_offset_shift():
    """Cross-cohort linear scale/offset shift should NOT clamp rank-calibrated PID to 0 bits."""
    rng = np.random.default_rng(11)
    y = rng.normal(2.5, 0.9, size=40)
    # Shift predictions by -2.0 and scale by 0.25 (as in CinC arousal AHI -> UCDDB clinical AHI)
    p1 = 0.25 * (y + 0.3 * rng.normal(size=40)) - 2.0
    p2 = 0.25 * (y + 0.8 * rng.normal(size=40)) - 2.0
    p12 = 0.25 * (y + 0.32 * rng.normal(size=40)) - 2.0

    raw = regression_pid_bootstrap(p1, p2, p12, y, n_boot=200, seed=1, rank_calibrate=False)
    cal = regression_pid_bootstrap(p1, p2, p12, y, n_boot=200, seed=1, rank_calibrate=True)
    assert raw["I_M1_bits"] == 0.0  # raw R2 collapses under large offset shift
    assert cal["I_M1_bits"] > 0.5   # rank-calibrated PID preserves true rank information
    assert cal["I_M2_bits"] > 0.1
    assert abs((cal["unique_M1_bits"] + cal["unique_M2_bits"] + cal["redundancy_bits"] + cal["synergy_bits"]) - cal["I_joint_bits"]) < 1e-3
