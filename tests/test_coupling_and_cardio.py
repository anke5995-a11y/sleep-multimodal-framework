"""Unit tests for src/analysis/resp_eeg_coupling.py and cardio_coupling.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src" / "analysis"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cardio_coupling as cardio  # noqa: E402
import resp_eeg_coupling as rc  # noqa: E402


def test_circular_shift_indices_uniform_coverage():
    """Verify circular_shift_indices covers the entire [lo, hi] range (no lower-third sort bias)."""
    rng = np.random.default_rng(123)
    length = 30000  # 300 s @ 100 Hz
    shifts = rc.circular_shift_indices(length=length, sfreq=100.0, n_shift=200, breath_period_s=4.0, rng=rng)
    assert len(shifts) == 200
    lo = int(round(rc.T_DECORR_S * 100.0))
    hi = length - lo
    mid = 0.5 * (lo + hi)
    # With uniform sampling across [lo, hi], ~50% should exceed midpoint (old bug gave ~0%)
    frac_upper = float((shifts > mid).mean())
    assert 0.35 <= frac_upper <= 0.65, f"Biased shift distribution: frac_upper={frac_upper:.3f}"


def test_tachogram_hf_power_exact_sine_integral():
    """Verify tachogram_hf_power integrates PSD * df (true variance A^2/2, scale-invariant to length)."""
    fs = 4.0
    amp = 10.0  # ms -> theoretical sine variance = A^2 / 2 = 50.0 ms^2
    t_long = np.arange(0, 600, 1.0 / fs)
    sig_long = 1000.0 + amp * np.sin(2.0 * np.pi * 0.25 * t_long)
    p_long = cardio.tachogram_hf_power(sig_long, fs=fs, band=(0.15, 0.40))
    assert 45.0 <= p_long <= 55.0, f"Expected ~50.0 ms^2, got {p_long:.2f}"

    # Shorter segment (<256 samples) must stay on the same variance scale (~50 ms^2), not shrink with nperseg
    t_short = np.arange(0, 40, 1.0 / fs)  # 160 samples
    sig_short = 1000.0 + amp * np.sin(2.0 * np.pi * 0.25 * t_short)
    p_short = cardio.tachogram_hf_power(sig_short, fs=fs, band=(0.15, 0.40))
    assert 40.0 <= p_short <= 60.0, f"Length-dependent scaling bug: {p_short:.2f}"


def test_detect_rpeaks_robust_to_dc_and_nan():
    """R-peak refinement on bandpass-filtered signal handles large DC offset & isolated NaNs."""
    fs = 128.0
    n = int(60 * fs)
    t = np.arange(n) / fs
    ecg = np.full(n, 500.0)  # huge DC offset
    true_peaks = np.arange(int(0.5 * fs), n - int(0.5 * fs), int(1.0 * fs))
    for p in true_peaks:
        lo, hi = max(0, p - 4), min(n, p + 5)
        k = np.arange(lo, hi) - p
        ecg[lo:hi] += 10.0 * np.exp(-0.5 * (k / 1.2) ** 2)
    ecg[100] = np.nan  # isolated NaN must not wipe out entire signal
    det = cardio.detect_rpeaks(ecg, sfreq=fs)
    assert abs(len(det) - len(true_peaks)) <= 2
    assert np.median(np.abs(det[: min(len(det), len(true_peaks))] - true_peaks[: min(len(det), len(true_peaks))])) <= 2


def test_permutation_pvalue_never_zero():
    v = np.ones(30) * 5.0
    res = rc.sign_flip_test(v, n_perm=999, rng=np.random.default_rng(0))
    assert res["p_value"] >= 1.0 / 1000.0
    assert np.isclose(res["p_value"], 1.0 / 1000.0)


def test_envelope_correlation_respects_smooth_s():
    rng = np.random.default_rng(7)
    x = np.sin(np.linspace(0, 10, 300)) + 0.8 * rng.normal(size=300)
    y = np.sin(np.linspace(0, 10, 300)) + 0.8 * rng.normal(size=300)
    r1 = rc.envelope_correlation(x, y, smooth_s=1)
    r9 = rc.envelope_correlation(x, y, smooth_s=9)
    assert r9 > r1 + 0.15
