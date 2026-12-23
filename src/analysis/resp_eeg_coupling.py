"""Respiration-EEG cross-frequency coupling and surrogate significance analysis.

Design principles:
1. Cross-frequency modulation rather than same-frequency coherence: standard EEG
   preprocessing applies a 0.5-45 Hz bandpass filter, removing energy in the
   respiratory band (<0.5 Hz). Coupling is therefore quantified as respiratory
   modulation of EEG band-power envelopes and amplitudes.
2. Surrogate null calibration: coupling and coherence estimators exhibit upward
   finite-sample bias, so every observed metric should be calibrated against
   surrogate null distributions.

Implemented surrogate families:
- `circular_shift_indices`: circular time shifts within `[T_decorr, L - T_decorr]`
  excluding integer multiples (+/- 1 sample) of the respiratory period, preserving
  marginal spectra and autocorrelation while breaking temporal alignment.
- `phase_randomized`: Fourier phase randomization preserving the power spectrum.
- `sinusoidal_surrogate`: pure sinusoid at the median breathing rate to test
  sensitivity to respiratory waveform shape.
"""

from typing import Iterable, Optional

import numpy as np
import scipy.signal as ss

# EEG frequency bands (Hz); delta lower bound matches the 0.5 Hz high-pass cutoff.
EEG_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "sigma": (12.0, 16.0),
    "beta": (13.0, 30.0),
}

RESP_LOWPASS = 0.5      # Upper respiratory bandwidth limit (Nyquist of 1 Hz native rate)
T_DECORR_S = 60.0       # Minimum shift (s) to decorrelate slow amplitude envelopes


# ------------------------ Signal Preparation ------------------------


def prepare_respiration(resp_100hz: np.ndarray, sfreq: float = 100.0) -> np.ndarray:
    """Zero-phase SOS Butterworth low-pass filter of respiration at 0.5 Hz.

    Removes high-frequency interpolation artifacts (>0.5 Hz) that would otherwise
    leak into EEG delta/theta bands and survive circular-shift surrogates.
    """
    x = np.nan_to_num(np.asarray(resp_100hz, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    sos = ss.butter(4, RESP_LOWPASS / (sfreq / 2.0), btype="low", output="sos")
    return ss.sosfiltfilt(sos, x)


def resp_phase_envelope(resp_lp: np.ndarray, sfreq: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract instantaneous phase and amplitude envelope via the analytic signal (Hilbert transform)."""
    analytic = ss.hilbert(resp_lp)
    return np.angle(analytic), np.abs(analytic)


def band_amplitude(eeg: np.ndarray, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """Bandpass-filter EEG into a target frequency band and extract its Hilbert amplitude.

    Filtering uses second-order sections (`output="sos"`) with zero-phase `sosfiltfilt`
    for numerical stability on narrow low-frequency normalized passbands.
    """
    low, high = band
    nyq = sfreq / 2.0
    sos = ss.butter(4, [low / nyq, min(high, nyq * 0.95) / nyq], btype="band",
                    output="sos")
    return np.abs(ss.hilbert(ss.sosfiltfilt(sos, eeg)))


def decimate_to(x: np.ndarray, sfreq: float, target_sfreq: float) -> np.ndarray:
    """Integer-factor decimation without anti-aliasing (caller must band-limit input first)."""
    step = int(round(sfreq / target_sfreq))
    return x[::step]


def smooth_envelope(env: np.ndarray, sfreq: float, win_s: float = 1.0) -> np.ndarray:
    """Apply a moving-average smoothing filter to an amplitude envelope.

    Required before decimation to a slow grid (e.g., 1 Hz) to prevent aliasing of
    fast EEG envelope fluctuations.
    """
    from scipy.ndimage import uniform_filter1d
    win = max(int(round(win_s * sfreq)), 1)
    return uniform_filter1d(env, size=win, mode="nearest")


def slow_envelope(env: np.ndarray, sfreq: float, target_sfreq: float = 1.0,
                  win_s: float = 1.0) -> np.ndarray:
    """Smooth and decimate an envelope onto a slower sampling grid for correlation/coherence."""
    return decimate_to(smooth_envelope(env, sfreq, win_s), sfreq, target_sfreq)


# ------------------------ Coupling Metrics ------------------------


def pac_mvl(resp_phase: np.ndarray, eeg_amp: np.ndarray) -> float:
    """Compute phase-amplitude coupling via mean vector length (MVL).

    MVL = |mean((A / mean(A)) * exp(1j * phi))|, where higher values indicate
    stronger phase locking. Returns NaN when `mean(A) < 1e-9 * rms(A)` to prevent
    division-by-near-zero inflation on zero-mean or degenerate inputs.
    """
    if len(resp_phase) < 100:
        return float("nan")
    amp = np.asarray(eeg_amp, dtype=float)
    m = float(amp.mean())
    rms = float(np.sqrt((amp ** 2).mean()))
    if not np.isfinite(m) or m < 1e-9 * max(rms, 1e-12):
        return float("nan")        # Near-zero mean input: MVL undefined
    a = amp / m
    return float(np.abs(np.mean(a * np.exp(1j * resp_phase))))


def envelope_correlation(resp_env: np.ndarray, eeg_env: np.ndarray,
                         smooth_s: int = 1) -> float:
    """Compute Pearson correlation between slow-grid respiration and EEG band envelopes.

    If `smooth_s > 1`, applies equal-width moving-average smoothing to both series first.
    """
    if len(resp_env) < 10:
        return float("nan")
    r = np.asarray(resp_env, dtype=float)
    e = np.asarray(eeg_env, dtype=float)
    if smooth_s is not None and int(smooth_s) > 1:
        from scipy.ndimage import uniform_filter1d
        w = int(smooth_s)
        r = uniform_filter1d(r, size=w, mode="nearest")
        e = uniform_filter1d(e, size=w, mode="nearest")
    x = r - r.mean()
    y = e - e.mean()
    denom = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / denom) if denom > 1e-12 else float("nan")


def envelope_coherence(resp_env: np.ndarray, eeg_env: np.ndarray, sfreq: float,
                       nperseg: Optional[int] = None,
                       band: tuple[float, float] = (0.01, 0.1)) -> float:
    """Compute band-averaged Welch coherence between respiration and EEG envelopes.

    Requires at least two segments (`len >= 2 * nperseg`) with 50% overlap because
    single-segment Welch coherence is identically 1.0, collapsing null variance to zero.
    Defaults to `(0.01, 0.1)` Hz (matching the CPC-LFC band), which can be subdivided
    into very-low-frequency `(0.01, 0.04)` Hz and faster `(0.04, 0.1)` Hz sub-bands.
    """
    if nperseg is None:
        nperseg = max(16, min(len(resp_env) // 4, int(round(64 * sfreq))))
    if len(resp_env) < 2 * nperseg:
        return float("nan")
    f, cxy = ss.coherence(resp_env, eeg_env, fs=sfreq, nperseg=nperseg,
                          noverlap=nperseg // 2)
    m = (f >= band[0]) & (f <= band[1])
    return float(cxy[m].mean()) if m.any() else float("nan")


def cycle_envelope_correlation(resp_lp: np.ndarray, resp_env: np.ndarray,
                               eeg_env: np.ndarray) -> tuple[float, int]:
    """Compute breath-by-breath envelope correlation binned over respiratory cycles.

    Segments both full-rate envelopes using respiratory peaks from `resp_lp`, averages
    within each breath cycle (~4 s timescale), and computes Pearson correlation across
    cycles. Returns `(r, n_cycles)`, or `(nan, n_cycles)` when fewer than 30 cycles are
    available or either series has zero variance.
    """
    pk, _ = ss.find_peaks(np.asarray(resp_lp))
    if len(pk) < 5:
        return float("nan"), 0
    resp_c = np.array([resp_env[a:b].mean() for a, b in zip(pk[:-1], pk[1:])])
    eeg_c = np.array([eeg_env[a:b].mean() for a, b in zip(pk[:-1], pk[1:])])
    n = len(resp_c)
    if n < 30:
        return float("nan"), n
    x = resp_c - resp_c.mean()
    y = eeg_c - eeg_c.mean()
    denom = float(np.sqrt((x ** 2).sum() * (y ** 2).sum()))
    return (float((x * y).sum() / denom) if denom > 1e-12 else float("nan")), n


def window_metric(fn, resp_phase: np.ndarray, resp_env: np.ndarray, eeg_amp: np.ndarray,
                  eeg_env: np.ndarray, sfreq: float, win_s: float) -> np.ndarray:
    """Evaluate a coupling metric `fn(resp_phase, eeg_amp)` over fixed-length windows."""
    step = int(round(win_s * sfreq))
    n_win = len(resp_phase) // step
    vals = []
    for i in range(n_win):
        sl = slice(i * step, (i + 1) * step)
        vals.append(fn(resp_phase[sl], eeg_amp[sl]))
    return np.array(vals, dtype=float)


# ------------------------ Surrogate Data ------------------------


def circular_shift_indices(length: int, sfreq: float, n_shift: int,
                           breath_period_s: float, t_decorr_s: float = T_DECORR_S,
                           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Sample valid circular-shift offsets (in samples) for surrogate generation.

    Constraints:
    - Offsets lie in `[T_decorr, length - T_decorr]` to break slow-envelope alignment.
    - Excludes integer multiples (+/- 1 sample) of the respiratory period so periodic
      breathing signals do not realign with themselves and shrink null variance.
    - When `period <= 3` samples (where the +/- 1 guard has no integer solutions),
      relaxes to excluding exact multiples (`resid > 0`). Returns an empty array if
      no valid shifts exist (e.g., `period == 1`).
    """
    rng = rng or np.random.default_rng(0)
    lo = int(round(t_decorr_s * sfreq))
    hi = length - lo
    if hi <= lo:
        return np.array([], dtype=int)
    cand = rng.integers(lo, hi, size=n_shift * 3)
    period = max(int(round(breath_period_s * sfreq)), 1)
    resid = np.abs(cand % period)
    keep = (resid > 1) & (resid < period - 1)
    if not keep.any():
        keep = resid > 0          # Relax +/- 1 exclusion when period <= 3 samples
    cand = np.unique(cand[keep])
    if len(cand) > n_shift:
        cand = rng.choice(cand, size=n_shift, replace=False)
    return np.sort(cand)


def phase_randomized(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate a Fourier phase-randomized surrogate preserving the amplitude spectrum."""
    n = len(x)
    X = np.fft.rfft(x - x.mean())
    phase = rng.uniform(0, 2 * np.pi, len(X))
    phase[0] = 0
    if n % 2 == 0:
        phase[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * phase), n=n)


def sinusoidal_surrogate(length: int, sfreq: float, rate_hz: float,
                         amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Generate a pure sinusoid at the specified respiratory rate to test waveform-shape effects.

    Note: Do not use constant-rate random-phase sinusoids as an MVL null distribution,
    since `MVL = |mean(.)|` is invariant to global phase shifts (yielding zero null SD).
    """
    t = np.arange(length) / sfreq
    return amplitude * np.sin(2 * np.pi * rate_hz * t + phase)


# ------------------------ Group Statistics ------------------------


def sign_flip_test(values: np.ndarray, n_perm: int = 10000,
                   rng: Optional[np.random.Generator] = None) -> dict:
    """Two-sided one-sample group permutation test via random sign flips.

    Operates directly on subject-level centered values (where 0 corresponds to the
    null hypothesis) without distributional assumptions.
    """
    rng = rng or np.random.default_rng(0)
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return {"n": int(len(v)), "stat": float("nan"), "p_value": float("nan")}
    obs = float(v.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(v)))
    null = (signs * v).mean(axis=1)
    p = float(((np.abs(null) >= abs(obs)).sum() + 1) / (n_perm + 1))
    return {
        "n": int(len(v)), "stat": obs,
        "effect_size_d": float(obs / (v.std(ddof=1) + 1e-12)),
        "p_value": p,
    }


def fdr_bh(p_values: Iterable[float]) -> np.ndarray:
    """Apply Benjamini-Hochberg false discovery rate (FDR) correction, preserving NaNs."""
    p = np.asarray(list(p_values), dtype=float)
    ok = np.isfinite(p)
    q = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q
