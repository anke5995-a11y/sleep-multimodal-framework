"""ECG, respiration, and EEG coupling metrics.

Provides tools to analyze cardiorespiratory and autonomic interactions during sleep:
1. Extract heart rate variability (HRV) and respiratory sinus arrhythmia (RSA)
   from RR intervals as measurable proxies of autonomic tone.
2. Compute cardiopulmonary coupling (CPC) via coherence between the RR tachogram
   and respiration across HFC/LFC frequency bands (Thomas et al., 2005).
3. Perform partial correlation and permutation-based mediation tests to assess
   whether respiration-EEG coupling persists after controlling for RSA.

Implementation safeguards:
- Smooth envelopes prior to decimation to avoid aliasing.
- Use multi-segment Welch coherence (>= 2 segments; single-segment coherence is identically 1).
- Treat subjects, rather than epochs or windows, as the independent statistical unit.
"""

from typing import Optional

import numpy as np
import scipy.signal as ss

# CPC frequency bands (Thomas et al., 2005)
CPC_BANDS = {
    "HFC": (0.1, 0.4),    # High-frequency coupling: stable sleep / normal RSA
    "LFC": (0.01, 0.1),   # Low-frequency coupling: unstable sleep / periodic breathing
}


# ------------------------ ECG -> RR Intervals ------------------------


def detect_rpeaks(ecg: np.ndarray, sfreq: float) -> np.ndarray:
    """Detect R-peaks using a simplified Pan-Tompkins pipeline.

    Pipeline: 5-15 Hz bandpass filter -> first difference -> squaring ->
    0.12 s moving-window integration -> adaptive peak detection and local
    extremum refinement on the filtered ECG.

    Thresholding scales to the 99.9th percentile rather than the global maximum
    so isolated electrode-artifact spikes do not suppress normal QRS complexes.
    If detected beats fall below 40 bpm or >3% of RR intervals exceed 1.6x the
    median (indicating missed beats), the threshold fraction steps down through
    an adaptive ladder (0.30 -> 0.02) until coverage stabilizes.
    """
    arr = np.asarray(ecg, dtype=float)
    fin = np.isfinite(arr)
    fill = float(np.median(arr[fin])) if fin.any() else 0.0
    ecg_clean = np.where(fin, arr, fill)
    nyq = sfreq / 2.0
    sos = ss.butter(3, [5.0 / nyq, min(15.0, nyq * 0.9) / nyq], btype="band", output="sos")
    x = ss.sosfiltfilt(sos, ecg_clean)

    diff = np.ediff1d(x, to_begin=0.0)
    squared = diff ** 2
    win = max(int(round(0.12 * sfreq)), 1)
    integrated = np.convolve(squared, np.ones(win) / win, mode="same")

    refractory = int(round(0.25 * sfreq))     # Physiological refractory period (RR >= 250 ms)
    base = float(np.percentile(integrated, 99.9))
    if not np.isfinite(base) or base <= 0:
        return np.array([], dtype=int)        # Flat or all-NaN signal
    min_beats = int(len(ecg) / sfreq / 60.0 * 40)   # Lower bound: >= 40 bpm

    peaks = np.array([], dtype=int)
    ladder = (0.30, 0.20, 0.10, 0.05, 0.03, 0.02)
    for frac in ladder:
        peaks, _ = ss.find_peaks(integrated, height=frac * base, distance=refractory)
        if len(peaks) < min_beats:
            continue
        rr = np.diff(peaks)
        gap_frac = float((rr > 1.6 * np.median(rr)).mean()) if len(rr) > 10 else 1.0
        if gap_frac <= 0.03 or frac == ladder[-1]:
            break

    # Refine each peak to the local extremum of the bandpass-filtered ECG
    half = max(int(round(0.05 * sfreq)), 1)
    refined = []
    for p in peaks:
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.unique(np.array(refined, dtype=int))


def rr_intervals(peaks: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute RR intervals (ms) and beat midpoint timestamps (s) from R-peaks."""
    if len(peaks) < 3:
        return np.array([]), np.array([])
    rr_ms = np.diff(peaks) / sfreq * 1000.0
    t = (peaks[:-1] + peaks[1:]) / 2.0 / sfreq
    # Reject physiologically implausible intervals (ectopic beats or missed detections)
    ok = (rr_ms > 250) & (rr_ms < 3000)
    return rr_ms[ok], t[ok]


def tachogram(rr_ms: np.ndarray, t: np.ndarray, fs_out: float = 4.0
              ) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate unevenly sampled RR intervals onto a uniform time grid.

    A 4 Hz sampling rate (Nyquist 2 Hz) safely covers the 0.4 Hz HF upper bound.
    """
    if len(rr_ms) < 4:
        return np.array([]), np.array([])
    t_uni = np.arange(t[0], t[-1], 1.0 / fs_out)
    return t_uni, np.interp(t_uni, t, rr_ms)


def hrv_indices(rr_ms: np.ndarray) -> dict:
    """Compute time-domain HRV indices (SDNN, RMSSD, and mean RR in ms)."""
    if len(rr_ms) < 3:
        return {"sdnn": float("nan"), "rmssd": float("nan"), "mean_rr": float("nan")}
    d = np.diff(rr_ms)
    return {
        "sdnn": float(rr_ms.std(ddof=1)),
        "rmssd": float(np.sqrt((d ** 2).mean())),
        "mean_rr": float(rr_ms.mean()),
    }


# ------------------------ Cardiorespiratory Coupling ------------------------


def interp_resp_to(t_resp: np.ndarray, resp: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    """Linearly interpolate respiration onto the uniform tachogram time grid."""
    return np.interp(t_out, t_resp, resp)


def rsa_amplitude(resp_phase: np.ndarray, tach_rr: np.ndarray) -> float:
    """Compute RSA phase-amplitude coupling via mean vector length (MVL).

    Measures modulation of RR-interval length by instantaneous respiratory phase.
    Uses standard deviation normalization with a zero-variance guard (`sd < 1e-9`)
    so constant RR series return 0.0 instead of amplifying numerical noise.
    Under pure sinusoidal modulation, the theoretical maximum is ~0.707.
    """
    if len(resp_phase) != len(tach_rr) or len(resp_phase) < 50:
        return float("nan")
    a = tach_rr - tach_rr.mean()
    sd = a.std()
    if sd < 1e-9:            # No RR variability -> zero RSA (avoid noise amplification)
        return 0.0
    return float(np.abs(np.mean((a / sd) * np.exp(1j * resp_phase))))


def cpc_coherence(tach_rr: np.ndarray, resp: np.ndarray, fs: float,
                  nperseg: Optional[int] = None) -> dict:
    """Compute band-averaged Welch coherence (CPC) between RR tachogram and respiration.

    Requires at least two segments (`len >= 2 * nperseg`) because single-segment
    Welch coherence is identically 1.0. Defaults to `nperseg = len // 8`.
    """
    if len(tach_rr) != len(resp):
        return {k: float("nan") for k in CPC_BANDS}
    if nperseg is None:
        nperseg = max(16, len(tach_rr) // 8)
    if len(tach_rr) < 2 * nperseg:
        return {k: float("nan") for k in CPC_BANDS}
    f, cxy = ss.coherence(tach_rr, resp, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    out = {}
    for name, (lo, hi) in CPC_BANDS.items():
        m = (f >= lo) & (f <= hi)
        out[name] = float(cxy[m].mean()) if m.any() else float("nan")
    return out


def tachogram_hf_power(tach_rr: np.ndarray, fs: float, band=(0.15, 0.4)) -> float:
    """Compute classic frequency-domain HF power of the RR tachogram.

    Note: This index is not respiration-specific; true RSA requires coherence
    with respiration, so this metric serves as an auxiliary reference.
    """
    if len(tach_rr) < 32:
        return float("nan")
    f, pxx = ss.welch(tach_rr - tach_rr.mean(), fs=fs, nperseg=min(len(tach_rr), 256))
    m = (f >= band[0]) & (f <= band[1])
    if not m.any():
        return float("nan")
    if int(m.sum()) == 1:
        df = float(f[1] - f[0]) if len(f) > 1 else 1.0
        return float(pxx[m][0] * df)
    return float(np.trapezoid(pxx[m], f[m]))


def cardioresp_metrics(tach: np.ndarray, resp_at: np.ndarray, fs: float = 4.0,
                       nperseg: Optional[int] = None) -> dict:
    """Compute {rsa, cpc, hf_power} from an aligned tachogram and respiration pair.

    Both observed and surrogate respiration series should pass through this entry
    point to keep preprocessing identical under the null distribution. When
    specified, `nperseg` sets CPC spectral resolution (e.g., 256 at 4 Hz for
    300 s windows gives df ~ 0.016 Hz and >= 6 bins in LFC 0.01-0.1 Hz).
    """
    out = {"rsa": float("nan"), "cpc": {k: float("nan") for k in CPC_BANDS},
           "hf_power": float("nan")}
    if len(tach) < 4 or len(tach) != len(resp_at):
        return out
    ph = np.angle(ss.hilbert(resp_at))   # Respiration is band-limited; phase is well-defined
    out["rsa"] = rsa_amplitude(ph, tach)
    out["cpc"] = cpc_coherence(tach, resp_at, fs, nperseg=nperseg)
    out["hf_power"] = tachogram_hf_power(tach, fs)
    return out


# ------------------------ Confound Control: Partial Correlation & Mediation ------------------------


def partial_correlation(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Compute the partial Pearson correlation between x and y controlling for z.

    Supports 1D or 2D covariate arrays `z` of shape [n, k]. Used to test whether
    respiration-EEG coupling remains after removing shared autonomic drive (e.g., RSA).
    """
    z = np.atleast_2d(z)
    if z.shape[0] != len(x):
        z = z.T
    design = np.column_stack([np.ones(len(x)), z])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 1e-12 else float("nan")


def mediation_test(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                   n_perm: int = 2000, seed: int = 0) -> dict:
    """Test confounding/mediation of x -> y when controlling for z.

    Returns raw correlation, partial correlation, attenuation ratio, and a
    permutation null distribution obtained by shuffling x relative to (y, z).
    """
    rng = np.random.default_rng(seed)
    r_raw = float(np.corrcoef(x, y)[0, 1])
    r_partial = partial_correlation(x, y, z)

    z2 = np.atleast_2d(z)
    if z2.shape[0] != len(x):
        z2 = z2.T
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(len(x))
        null[i] = partial_correlation(x[perm], y, z2)
    p = float(((np.abs(null) >= abs(r_partial)).sum() + 1) / (n_perm + 1))
    return {
        "r_raw": r_raw,
        "r_partial": r_partial,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "p_value": p,
        # Fraction of |r_raw| explained by z (1.0 = fully attenuated)
        "attenuation": float(1.0 - abs(r_partial) / (abs(r_raw) + 1e-12)),
    }
