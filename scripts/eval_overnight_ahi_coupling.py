# -*- coding: utf-8 -*-
"""Overnight AHI sensor-ladder and multiscale coupling attribution benchmark.

Extracts 1 Hz physiological envelopes and bandpower series directly from raw
MAT v4 PSG recordings, computes univariate long-range fractal (DFA) features
and pairwise multiscale cross-channel coupling (lagged correlation + DCCA),
and evaluates three questions across sleep-onset aligned windows:
  1. Sensor ladder: AHI regression and classification performance across single
     and combined PSG sensors (EEG, ECG, SaO2, chest/abdomen effort, airflow).
  2. Univariate fractal contribution: `univariate_only` vs `univariate_no_dfa`.
  3. Cross-channel coupling attribution: incremental value of real coupling over
     univariate features relative to circular-shift surrogates (`uni+cpl_real`
     vs `uni+cpl_surr`).

Signal extraction (1 Hz):
- MAT v4 layout: 13 rows x N columns, column-major int16 (`offset = 20 + namelen`,
  channel slice `ch::13`): C4=3, ABD=8, CHEST=9, AIRFLOW=10, SaO2=11, ECG=12.
- C4 / ECG: per-second Hann-windowed rfft log bandpower (delta 0.5-4 Hz,
  alpha 8-13 Hz, QRS 5-15 Hz).
- CHEST / ABD / AIRFLOW: 20-sample block average to 10 Hz, 4th-order SOS
  bandpass (0.1-0.5 Hz), Hilbert envelope, and 10-sample average to 1 Hz.
- SaO2: `(raw + 32768) / 655.35`, mask values < 50 as NaN, 1 s median, linear
  interpolation, and 120 s median baseline filter.
- `ECG_qrs_var` (60 s rolling std of QRS bandpower) is kept as a univariate
  feature only and excluded from the coupling matrix to avoid long-range
  autocorrelation artifacts in circular-shift surrogates.

Windows and surrogates:
- Sleep-onset aligned windows: 10 min (600 s), 30 min (1800 s), 90 min (5400 s),
  and full night (onset to end), where `onset_s = onset * 30` from
  `results/_cache/official_raw_index.npz`. Windows with valid duration below
  `max(150, T_nominal // 4)` or >20% NaN/constant channels are marked NaN.
- `C_surr` shifts channel k circularly by `round(k * L / 6)` s, ensuring
  pairwise offset >= L / 6 while preserving marginal spectra and DFA.

Outputs:
- `results/_cache/e2_sensor_coupling_994.npz`: cached per-record window features.
- `results/osa_e2_sensors_coupling.json`: ladder metrics, attribution, and self-checks.

Usage:
    python scripts/eval_overnight_ahi_coupling.py
    python scripts/eval_overnight_ahi_coupling.py --smoke 90
    python scripts/eval_overnight_ahi_coupling.py --rebuild-cache
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Parent process uses multi-threaded BLAS for evaluation; workers cap BLAS threads to 1.
_NT = os.environ.get("OSA_BLAS_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", _NT)
os.environ.setdefault("OMP_NUM_THREADS", _NT)
os.environ.setdefault("MKL_NUM_THREADS", _NT)

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

RAW = ROOT / "data" / "raw" / "challenge2018" / "training"
DATA = ROOT / "data" / "processed" / "tri_epoch"
RES = ROOT / "results"
CACHE_DIR = RES / "_cache"
RAW_INDEX = CACHE_DIR / "official_raw_index.npz"
FEAT_CACHE = CACHE_DIR / "e2_sensor_coupling_994.npz"
OUT = RES / "osa_e2_sensors_coupling.json"

CACHE_VER = 3
E2_KEY = "881800b21fed"
ALPHAS = (10, 30, 100, 300, 1000, 3000)
CS = (0.01, 0.05, 0.2, 1.0, 5.0)
AHI_CUTS = (5, 15, 30)
SEED = 1

# ---- Raw MAT v4 channel row indices and 1 Hz extraction parameters
CH_C4, CH_ABD, CH_CHEST, CH_AIR, CH_SAO2, CH_ECG = 3, 8, 9, 10, 11, 12
FS = 200.0
N_CH = 13
NS = 200                       # Samples per second
DEC = 20                       # Decimation factor: 200 Hz -> 10 Hz
RESP_BAND = (0.1, 0.5)         # Hz
DELTA_BAND = (0.5, 4.0)        # Hz
ALPHA_BAND = (8.0, 13.0)       # Hz
QRS_BAND = (5.0, 15.0)         # Hz
SAO2_BASE_WIN = 120            # Median baseline window (s)
SAO2_DIP_PCT = 3.0             # Desaturation threshold (%)
ECG_VAR_WIN = 60               # Rolling std window for QRS bandpower (s; univariate only)
MAX_NAN_FRAC = 0.20            # Max allowed NaN fraction per series
MIN_STD = 1e-6                 # Constant-segment threshold
MIN_SEC = 32                   # Minimum 1 Hz length for coupling calculation
EQ_SEC = 5400                  # Common prefix length (s) for shift-vs-permutation self-check

# ---- Sleep-onset aligned analysis windows
WIN_NAMES = ("10min", "30min", "90min", "full")
WIN_SEC = {"10min": 600, "30min": 1800, "90min": 5400, "full": None}

# ---- Feature definitions
COUPLING_CH = ("C4_delta", "C4_alpha", "ECG_qrs", "CHEST_env", "AIRFLOW_env", "SaO2")
SERIES = COUPLING_CH + ("ECG_qrs_var", "ABD_env")          # Stored 8 x 1 Hz series
UNI_PHYS = ("C4_delta", "C4_alpha", "ECG_qrs", "ECG_qrs_var",
            "CHEST_env", "ABD_env", "AIRFLOW_env")         # 7 non-SaO2 univariate channels
UNI_FEATS = ("mean", "std", "cv", "p10", "p90", "lf_power_ratio", "hf_var", "dfa_alpha")
SAO2_FEATS = ("mean", "std", "min", "t90", "desat_burden", "max_dip", "dfa_alpha")
COUPLING_FEATS = ("r0", "rmax", "dcca_16", "dcca_64")
DFA_SCALES = (8, 16, 32, 64, 128)
DFA_MIN_SCALE = 8
DCCA_SCALES = (16, 64)
LAG_MAX = 15                   # Max cross-correlation lag (s)
LAG_STEP = 3                   # Cross-correlation lag step (s)
LF_BAND = (0.01, 0.05)         # Hz

N_PAIR = len(COUPLING_CH) * (len(COUPLING_CH) - 1) // 2
N_UNI = len(UNI_PHYS) * len(UNI_FEATS) + len(SAO2_FEATS)
N_COUP = N_PAIR * len(COUPLING_FEATS)

# ---- Sensor ladder subsets -> channel groups
CHANNEL_SETS = {
    "EEG_C4": ("C4",),
    "ECG": ("ECG",),
    "EEG_C4+ECG": ("C4", "ECG"),
    "SaO2": ("SaO2",),
    "ECG+SaO2": ("ECG", "SaO2"),
    "CHEST": ("CHEST",),
    "CHEST+ABD": ("CHEST", "ABD"),
    "CHEST+ECG": ("CHEST", "ECG"),
    "CHEST+SaO2": ("CHEST", "SaO2"),
    "AIRFLOW": ("AIRFLOW",),
    "Full_PSG": ("C4", "ECG", "CHEST", "ABD", "AIRFLOW", "SaO2"),
    "Full_PSG+A1_emb": ("C4", "ECG", "CHEST", "ABD", "AIRFLOW", "SaO2"),
}
SENSOR_ORDER = ("EEG_C4", "ECG", "EEG_C4+ECG", "SaO2", "ECG+SaO2", "CHEST", "CHEST+ABD",
                "CHEST+ECG", "CHEST+SaO2", "AIRFLOW", "Full_PSG", "Full_PSG+A1_emb")
CH_GROUP = {"C4": ("C4_delta", "C4_alpha"), "ECG": ("ECG_qrs", "ECG_qrs_var"),
            "CHEST": ("CHEST_env",), "ABD": ("ABD_env",), "AIRFLOW": ("AIRFLOW_env",),
            "SaO2": ("SaO2",)}

# ---- Coupling attribution tiers x 6 feature configurations
ATTR_ORDER = ("Full_PSG", "No-Airflow (CHEST+ECG+SaO2)", "No-Resp (EEG_C4+ECG)")
ATTR_SETS = {
    "Full_PSG": ("C4", "ECG", "CHEST", "ABD", "AIRFLOW", "SaO2"),
    "No-Airflow (CHEST+ECG+SaO2)": ("CHEST", "ECG", "SaO2"),
    "No-Resp (EEG_C4+ECG)": ("C4", "ECG"),
}
ATTR_ORDER_CONDS = ("univariate_only", "univariate_no_dfa", "coupling_real_only",
                    "coupling_surr_only", "univariate+coupling_real", "univariate+coupling_surr")
DELTA_CONDS = ("univariate+coupling_real", "univariate_no_dfa",
               "univariate+coupling_surr", "univariate_only")
DELTA_KEYS = ("r2_log", "spearman_ahi", "ridge_auroc_15", "auroc_15")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================================== Raw Extraction
def read_channel(path: Path, ch: int, n_ch: int = N_CH) -> np.ndarray:
    """Read one channel from a column-major int16 MAT v4 file via strided memmap."""
    with open(path, "rb") as f:
        _typ, rows, _cols, _imagf, namelen = struct.unpack("<5i", f.read(20))
    if rows != n_ch:
        raise ValueError(f"{Path(path).name}: rows={rows} != {n_ch}")
    data = np.memmap(path, dtype="<i2", mode="r", offset=20 + namelen)
    return np.asarray(data[ch::n_ch], dtype=np.float32)


def _sec_rfft_bandpower(x: np.ndarray, bands: dict) -> dict:
    """Compute 1 Hz log bandpower via per-second Hann-windowed rfft at 200 Hz."""
    n_sec = x.shape[0] // NS
    if n_sec == 0:
        return {k: np.zeros(0) for k in bands}
    y = x[: n_sec * NS].reshape(n_sec, NS)
    w = np.hanning(NS).astype(np.float32)
    X = np.fft.rfft(y * w, axis=1)
    Pw = (X.real ** 2 + X.imag ** 2).astype(np.float64)
    f = np.fft.rfftfreq(NS, d=1.0 / FS)
    out = {}
    for name, (lo, hi) in bands.items():
        idx = np.flatnonzero((f >= lo) & (f <= hi))
        if len(idx) == 0:
            raise ValueError(f"Frequency band {name} has no bins on rfft grid")
        out[name] = np.log(Pw[:, idx].mean(axis=1) + 1e-12)
    return out


def _resp_env(x: np.ndarray) -> np.ndarray:
    """Extract 1 Hz respiratory amplitude envelope via 10 Hz decimation, 0.1-0.5 Hz SOS bandpass, and Hilbert transform."""
    n10 = x.shape[0] // DEC
    n_sec = x.shape[0] // NS
    if n10 < 40:                      # Under 4 s at 10 Hz; bandpass is invalid
        return np.full(n_sec, np.nan)
    y = x[: n10 * DEC].astype(np.float64).reshape(-1, DEC).mean(axis=1)
    sos = butter(4, RESP_BAND, btype="band", fs=FS / DEC, output="sos")
    y = sosfiltfilt(sos, y, padlen=min(len(y) - 1, 300))
    env = np.abs(hilbert(y))
    env = env[: env.shape[0] // 10 * 10].reshape(-1, 10).mean(axis=1)
    return env[:n_sec] if len(env) >= n_sec else np.pad(env, (0, n_sec - len(env)), constant_values=np.nan)


def _saio2_series(x: np.ndarray):
    """Convert raw SaO2 to 1 Hz percentage, mask <50% as NaN, interpolate, and compute 120 s median baseline."""
    n_sec = x.shape[0] // NS
    if n_sec == 0:
        return np.zeros(0), np.zeros(0)
    pct = (x.astype(np.float64) + 32768.0) / 655.35
    s = np.median(pct[: n_sec * NS].reshape(n_sec, NS), axis=1)
    s = np.where(s < 50.0, np.nan, s)
    ok = np.isfinite(s)
    if ok.sum() < 2:
        return np.full(n_sec, np.nan), np.full(n_sec, np.nan)
    idx = np.arange(n_sec)
    s = np.interp(idx, idx[ok], s[ok])
    base = median_filter(s, size=max(min(SAO2_BASE_WIN, n_sec), 1), mode="nearest")
    return s, base


def extract_record(rec: str) -> dict:
    """Extract full-night 1 Hz series (8 channels) and SaO2 baseline for one record."""
    p = RAW / rec / f"{rec}.mat"
    c4 = read_channel(p, CH_C4)
    n_sec = c4.shape[0] // NS
    out: dict = {}
    bp = _sec_rfft_bandpower(c4, {"delta": DELTA_BAND, "alpha": ALPHA_BAND})
    out["C4_delta"], out["C4_alpha"] = bp["delta"], bp["alpha"]
    del c4

    qrs = _sec_rfft_bandpower(read_channel(p, CH_ECG), {"qrs": QRS_BAND})["qrs"]
    out["ECG_qrs"] = qrs
    # Rolling 60 s std of 1 Hz QRS log bandpower (strict sliding window; truncated window for initial <59 s).
    L_q = len(qrs)
    if L_q:
        k = min(ECG_VAR_WIN, L_q)
        # O(L) sliding mean and second moment via cumulative sums: sqrt(max(E[x^2] - E[x]^2, 0)).
        cs = np.concatenate(([0.0], np.cumsum(qrs, dtype=np.float64)))
        cs2 = np.concatenate(([0.0], np.cumsum(qrs * qrs, dtype=np.float64)))
        hi = np.arange(1, L_q + 1)                    # Inclusive right cumulative-sum index
        lo = np.maximum(0, np.arange(L_q) - k + 1)    # Exclusive left cumulative-sum index
        n = (hi - lo).astype(np.float64)
        m1 = (cs[hi] - cs[lo]) / n
        m2 = (cs2[hi] - cs2[lo]) / n
        out["ECG_qrs_var"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    else:
        out["ECG_qrs_var"] = np.zeros(0)

    for name, ch in (("CHEST_env", CH_CHEST), ("ABD_env", CH_ABD), ("AIRFLOW_env", CH_AIR)):
        out[name] = _resp_env(read_channel(p, ch))
    s, base = _saio2_series(read_channel(p, CH_SAO2))
    out["SaO2"] = s if len(s) else np.zeros(n_sec)
    return {"series": out, "base": base if len(base) else np.zeros(n_sec)}


def _init_worker() -> None:
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def _worker(rec: str):
    try:
        return rec, extract_record(rec), None
    except Exception as exc:                       # Skip corrupted files without aborting batch
        return rec, None, f"{type(exc).__name__}: {exc}"


# =========================================================================== Feature Extraction
def slice_window(x: np.ndarray, a: int, b: int, nominal_sec: int) -> np.ndarray:
    """Slice window [a, b); return all-NaN if valid duration < max(150, nominal // 4) or >20% NaN."""
    need = max(150, (nominal_sec // 4) if nominal_sec else 150)
    seg = np.asarray(x[a:b], dtype=np.float64) if b > a else np.zeros(0)
    if seg.shape[0] < need:
        return np.full(seg.shape[0], np.nan)
    fin = np.isfinite(seg)
    if (~fin).mean() > MAX_NAN_FRAC or fin.sum() < need:
        return np.full(seg.shape[0], np.nan)
    return seg if fin.all() else np.interp(np.arange(seg.shape[0]), np.flatnonzero(fin), seg[fin])


def dfa_alpha(x: np.ndarray, scales=DFA_SCALES) -> float:
    """Detrended fluctuation analysis scaling exponent alpha via log-log slope across scales s <= L/4."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    L = x.shape[0]
    if L < 4 * DFA_MIN_SCALE:
        return np.nan
    y = np.cumsum(x - x.mean())
    us, fs = [], []
    for s in scales:
        if s > L / 4 or s < 4 or L // s < 4:
            continue
        seg = y[: (L // s) * s].reshape(L // s, s)
        t = np.arange(s, dtype=np.float64)
        tc = t - t.mean()
        slope = (seg @ tc) / float(tc @ tc)
        trend = slope[:, None] * t[None, :] + (seg.mean(1) - slope * t.mean())[:, None]
        f2 = float(np.mean((seg - trend) ** 2))
        if not np.isfinite(f2) or f2 <= 0:
            return np.nan
        us.append(s)
        fs.append(np.sqrt(f2))
    if len(us) < 2:
        return np.nan
    return float(np.polyfit(np.log(us), np.log(fs), 1)[0])


def _band_ratio(x: np.ndarray, band=LF_BAND) -> float:
    """Fraction of 1 Hz Welch power in 0.01-0.05 Hz relative to (0, 0.5] Hz."""
    if x.shape[0] < 32:
        return np.nan
    f, P = welch(x - x.mean(), fs=1.0, nperseg=int(min(256, x.shape[0])), detrend="constant")
    tot = float(P[f > 0].sum())
    if not np.isfinite(tot) or tot <= 0:
        return np.nan
    return float(P[(f >= band[0]) & (f <= band[1])].sum() / tot)


def uni_feats(x: np.ndarray) -> np.ndarray:
    """Compute 8 univariate features: mean, std, cv, p10, p90, LF power ratio, diff std, DFA alpha."""
    out = np.full(len(UNI_FEATS), np.nan)
    if x.shape[0] < MIN_SEC or not np.isfinite(x).all() or x.std() < MIN_STD:
        return out
    mu, sd = float(x.mean()), float(x.std())
    out[0], out[1], out[2] = mu, sd, sd / (abs(mu) + 1e-6)
    out[3], out[4] = float(np.percentile(x, 10)), float(np.percentile(x, 90))
    out[5] = _band_ratio(x)
    out[6] = float(np.diff(x).std())
    out[7] = dfa_alpha(x)
    return out


def sao2_feats(s: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Compute 7 SaO2 features: mean, std, min, t90, desat_burden, p95 max dip, DFA alpha."""
    out = np.full(len(SAO2_FEATS), np.nan)
    if s.shape[0] < MIN_SEC or not np.isfinite(s).all() or s.std() < MIN_STD:
        return out
    if base.shape[0] != s.shape[0] or not np.isfinite(base).all():
        return out
    d = np.maximum(base - s, 0.0)
    out[0], out[1], out[2] = float(s.mean()), float(s.std()), float(s.min())
    out[3] = float((s < 90.0).mean())
    out[4] = float((s < base - SAO2_DIP_PCT).mean())
    out[5] = float(np.percentile(d, 95))
    out[6] = dfa_alpha(s)
    return out


def _detrend_seg(x: np.ndarray, s: int) -> np.ndarray | None:
    nb = x.shape[0] // s
    if nb < 4:
        return None
    seg = x[: nb * s].reshape(nb, s)
    t = np.arange(s, dtype=np.float64)
    tc = t - t.mean()
    slope = (seg @ tc) / float(tc @ tc)
    return (seg - (slope[:, None] * t[None, :] + (seg.mean(1) - slope * t.mean())[:, None])).ravel()


def _dcca_core(dx, dy) -> float:
    fx, fy = float(np.mean(dx ** 2)), float(np.mean(dy ** 2))
    if fx <= 0 or fy <= 0 or not np.isfinite(fx + fy):
        return np.nan
    return float(np.clip(float(np.mean(dx * dy)) / np.sqrt(fx * fy), -1.0, 1.0))


def dcca(x: np.ndarray, y: np.ndarray, s: int) -> float:
    """Detrended cross-correlation coefficient rho_DCCA(s) clipped to [-1, 1].

    Computes aligned non-overlapping s-second linearly detrended segments on
    equal-length, finite 1 Hz series.
    """
    n = min(x.shape[0], y.shape[0])
    if n < 4 * s:
        return np.nan
    X = np.cumsum(np.asarray(x[:n], np.float64) - np.mean(x[:n]))
    Y = np.cumsum(np.asarray(y[:n], np.float64) - np.mean(y[:n]))
    dx, dy = _detrend_seg(X, s), _detrend_seg(Y, s)
    if dx is None or dy is None:
        return np.nan
    return _dcca_core(dx, dy)


def coupling_row(X: np.ndarray) -> np.ndarray:
    """Compute 60-dim pairwise coupling vector (15 pairs x 4 features: r0, rmax, dcca_16, dcca_64).

    Validity is evaluated per pair so a single bad channel does not invalidate unrelated pairs.
    """
    n = X.shape[0]
    out = np.full((N_PAIR, len(COUPLING_FEATS)), np.nan)
    lag_range = range(-LAG_MAX, LAG_MAX + 1, LAG_STEP)
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = X[i], X[j]
            if not (np.isfinite(a).all() and np.isfinite(b).all()) \
                    or a.std() < MIN_STD or b.std() < MIN_STD:
                k += 1
                continue
            out[k, 0] = np.corrcoef(a, b)[0, 1]
            best = 0.0
            for lag in lag_range:
                if lag == 0:
                    r = abs(float(np.corrcoef(a, b)[0, 1]))
                else:
                    m = len(a) - abs(lag)
                    if m < MIN_SEC:
                        continue
                    p = a[lag: lag + m] if lag > 0 else a[:m]
                    q = b[:m] if lag > 0 else b[-lag: -lag + m]
                    r = abs(float(np.corrcoef(p, q)[0, 1]))
                if np.isfinite(r) and r > best:
                    best = r
            out[k, 1] = best
            out[k, 2] = dcca(a, b, DCCA_SCALES[0])
            out[k, 3] = dcca(a, b, DCCA_SCALES[1])
            k += 1
    return out.ravel()


def surrogate_shift(n: int, k: int) -> int:
    """Circular shift in seconds for channel k: round(k * L / 6), ensuring pairwise offset >= L/6."""
    return int(round(k * n / float(len(COUPLING_CH))))


def window_blocks(series: dict, base: np.ndarray, onset: int, L_total: int) -> dict:
    """Compute (uni, C_real, C_surr) across all 4 windows; all-NaN denotes an unavailable window."""
    res = {}
    for w in WIN_NAMES:
        uni = np.full(N_UNI, np.nan)
        c_real = np.full(N_COUP, np.nan)
        c_surr = np.full(N_COUP, np.nan)
        if onset >= 0:
            a = onset * 30
            b = L_total if WIN_SEC[w] is None else min(a + WIN_SEC[w], L_total)
            nominal = WIN_SEC[w] or (L_total - a)
            seg = {k: slice_window(series[k], a, b, nominal) for k in SERIES}
            segb = slice_window(base, a, b, nominal)
            uni = np.concatenate([uni_feats(seg[k]) for k in UNI_PHYS]
                                 + [sao2_feats(seg["SaO2"], segb)])
            X = np.vstack([seg[k] for k in COUPLING_CH])
            n_ok = X.shape[1]
            # Per-pair validity is handled inside coupling_row rather than gating on all univariate channels.
            if n_ok >= MIN_SEC:
                c_real = coupling_row(X)
                # Circular-shift surrogate preserves marginal distribution, spectrum, and DFA while breaking synchrony.
                Xs = np.vstack([np.roll(X[k], surrogate_shift(n_ok, k)) for k in range(X.shape[0])])
                c_surr = coupling_row(Xs)
        res[w] = (uni, c_real, c_surr)
    return res


# =========================================================================== Cache Management
def build_features(recs, onset_all, n_proc: int) -> dict:
    """Extract 1 Hz signals in parallel and compute 4-window features for caching.

    Full-night 1 Hz series are discarded after window extraction; only compact
    feature tensors and self-check scalars are stored.
    """
    n_rec = len(recs)
    series_len = np.zeros(n_rec, np.int64)
    U = np.full((n_rec, len(WIN_NAMES), N_UNI), np.nan, np.float32)
    CR = np.full((n_rec, len(WIN_NAMES), N_COUP), np.nan, np.float32)
    CS_ = np.full((n_rec, len(WIN_NAMES), N_COUP), np.nan, np.float32)
    ok = np.zeros(n_rec, bool)
    # Self-check accumulators (marginal std preservation and shift-vs-permutation r0) on first SELFCHK_N valid records
    SELFCHK_N = 20
    std_max_delta, std_n_series = 0.0, 0
    eq_real, eq_shift, eq_perm = [], [], []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_proc, initializer=_init_worker) as ex:
        for done, (rec, got, err) in enumerate(ex.map(_worker, recs, chunksize=4), start=1):
            if err is not None:
                _log(f"  !! {rec}: {err}")
                continue
            i = done - 1                        # ex.map preserves input order
            ser = got["series"]
            L = len(ser["C4_delta"])
            series_len[i] = L

            def fit_len(v, L=L):
                """Align array to length L via truncation or trailing NaN padding."""
                v = np.asarray(v, np.float32)
                return v if len(v) == L else (
                    v[:L] if len(v) > L else np.concatenate([v, np.full(L - len(v), np.nan, np.float32)]))

            S = {k: fit_len(ser[k]).astype(np.float64) for k in SERIES}
            base = fit_len(got["base"]).astype(np.float64)
            blocks = window_blocks(S, base, int(onset_all[i]), L)
            for wi, w in enumerate(WIN_NAMES):
                U[i, wi], CR[i, wi], CS_[i, wi] = blocks[w]
            ok[i] = True

            if std_n_series < SELFCHK_N * len(COUPLING_CH):
                n_sh = min(L, MIN_SEC * 4)
                for ck, k in enumerate(COUPLING_CH):
                    v = S[k][:n_sh]                      # Same-length segment as window_blocks surrogates
                    if not np.isfinite(v).all():
                        continue
                    # Circular shift over the full segment must preserve marginal standard deviation
                    vs = np.roll(v, surrogate_shift(n_sh, ck))
                    d = abs(float(np.std(v)) - float(np.std(vs)))
                    if np.isfinite(d):
                        std_max_delta = max(std_max_delta, d)
                        std_n_series += 1
            if len(eq_real) < SELFCHK_N:
                # Compare real, circular-shift, and permutation on an identical prefix of length EQ_SEC
                n_eq = min(L, EQ_SEC)
                if n_eq >= MIN_SEC:
                    Z = np.vstack([S[k][:n_eq] for k in COUPLING_CH])
                    if np.isfinite(Z).all() and (Z.std(1) >= MIN_STD).all():
                        Zsh = np.vstack([np.roll(Z[k], surrogate_shift(n_eq, k))
                                         for k in range(len(COUPLING_CH))])
                        rng = np.random.default_rng(SEED + i)
                        Zpm = np.vstack([rng.permutation(Z[k]) for k in range(len(COUPLING_CH))])

                        def mabs_r0(Q):
                            rc = coupling_row(Q)
                            return float(np.nanmean(np.abs(np.array(
                                [rc[p * 4] for p in range(N_PAIR)]))))
                        eq_real.append(mabs_r0(Z))
                        eq_shift.append(mabs_r0(Zsh))
                        eq_perm.append(mabs_r0(Zpm))
            del S, base, blocks, ser, got
            if done % 100 == 0 or done == n_rec:
                _log(f"  Extracted {done}/{n_rec} ({time.perf_counter() - t0:.1f}s, failed={int((~ok).sum())})")

    out = {"ver": np.int64(CACHE_VER), "recs": np.array(recs), "ok": ok,
           "series_len": series_len, "uni": U, "cr": CR, "cs": CS_,
           "selfchk": np.array([std_max_delta, float(std_n_series),
                                float(np.mean(eq_real)) if eq_real else np.nan,
                                float(np.mean(eq_shift)) if eq_shift else np.nan,
                                float(np.mean(eq_perm)) if eq_perm else np.nan], np.float64),
           "selfchk_n": np.int64(SELFCHK_N)}
    out["crc"] = np.array(feature_crc(out))
    return out


def feature_crc(z) -> str:
    h = zlib.crc32(np.ascontiguousarray(z["uni"]).tobytes())
    h = zlib.crc32(np.ascontiguousarray(z["cr"]).tobytes(), h)
    h = zlib.crc32(np.ascontiguousarray(z["cs"]).tobytes(), h)
    return f"{h:08x}"


def load_or_build(recs, onset, n_proc, smoke, rebuild) -> tuple:
    """Reuse validated feature cache if version, record list, and CRC match; otherwise extract."""
    if FEAT_CACHE.exists() and not rebuild:
        why = None
        try:
            z = np.load(FEAT_CACHE, allow_pickle=False)
            if int(z["ver"]) != CACHE_VER:
                why = f"ver {int(z['ver'])} != {CACHE_VER}"
            elif list(map(str, z["recs"])) != list(recs):
                why = "record list mismatch"
            elif feature_crc(z) != str(z["crc"]):
                why = "CRC checksum mismatch (corrupted cache)"
            elif not bool(np.asarray(z["ok"]).all()):
                why = f"{int((~np.asarray(z['ok'])).sum())} records failed extraction"
            if why is None:
                _log(f"Feature cache hit: {FEAT_CACHE.name} "
                     f"({FEAT_CACHE.stat().st_size / 1e6:.2f} MB), skipping raw extraction")
                return {k: z[k] for k in z.files}, False, 0.0
            _log(f"Feature cache invalidated ({why}); rebuilding")
        except Exception as exc:
            _log(f"Feature cache unreadable ({type(exc).__name__}: {exc}); rebuilding")

    t = time.perf_counter()
    z = build_features(recs, onset, n_proc)
    dt = time.perf_counter() - t
    _log(f"Feature extraction complete: {dt:.1f}s")
    if smoke:
        _log("Smoke mode: skipping cache and output file writes")
    else:
        tmp = FEAT_CACHE.with_name(FEAT_CACHE.stem + ".tmp.npz")
        np.savez(tmp, **z)
        os.replace(tmp, FEAT_CACHE)
        _log(f"Feature cache saved: {FEAT_CACHE.name} ({FEAT_CACHE.stat().st_size / 1e6:.2f} MB)")
    return z, True, dt


# =========================================================================== Evaluation
def _ridge_paths(Xs, yy, tr, va):
    """Solve all Ridge alphas in closed form via one eigendecomposition and select best on val."""
    A = Xs[tr]
    yc = yy[tr] - yy[tr].mean()
    w, V = np.linalg.eigh(A.T @ A)
    w = np.maximum(w, 0.0)
    vty = V.T @ (A.T @ yc)
    # Coefficient matrix B[a] = V (vty / (w + alpha_a)) of shape (n_alpha, d); preds = Xs[va] @ B.T
    B = (V @ (vty / (np.asarray(ALPHAS)[:, None] + w[None, :])).T).T
    pv = (Xs[va] @ B.T) + yy[tr].mean()                  # (n_va, n_alpha)
    k = int(np.argmin(((pv - yy[va][:, None]) ** 2).mean(0)))
    return ALPHAS[k], B[k], float(yy[tr].mean())


def ridge_fit(X, yy, tr, va):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    alpha, coef, icpt = _ridge_paths((X - mu) / sd, yy, tr, va)
    return {"mu": mu, "sd": sd, "coef": coef, "icpt": icpt, "alpha": alpha}


def ridge_pred(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["coef"] + m["icpt"]


def _au(y, s):
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) >= 2 else float("nan")


def _ap(y, s):
    y = np.asarray(y).astype(int)
    return float(average_precision_score(y, s)) if len(np.unique(y)) >= 2 else float("nan")


def _lr_fit(Xs, y, tr, va, prev: dict) -> dict:
    """Tune logistic regression C on val AUROC with warm-starting across windows."""
    best = (np.nan, CS[0])
    fitted = {}
    for c in CS:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, warm_start=True)
        init = prev.get(c)
        if init is not None and init["coef"].shape[1] == Xs.shape[1]:
            clf.classes_ = np.array([0, 1], dtype=np.int32)
            clf.coef_ = init["coef"].copy()
            clf.intercept_ = init["intercept"].copy()
            clf.n_features_in_ = Xs.shape[1]
        with np.errstate(all="ignore"):
            clf.fit(Xs[tr], y[tr])
        fitted[c] = {"coef": clf.coef_.copy(), "intercept": clf.intercept_.copy()}
        a = _au(y[va], clf.decision_function(Xs[va]))
        if np.isfinite(a) and not (best[0] >= a):
            best = (a, c)
    fin = fitted[best[1]]

    def score(X):
        return X @ fin["coef"][0] + fin["intercept"][0]
    return {"C": best[1], "val_auroc": best[0], "state": fitted, "score": score}


def evaluate(X, y, split, spo2, has_sao2: bool, prev_lr: dict | None) -> dict | None:
    """Fit on train, tune hyperparameters on val, and evaluate once on test."""
    ok = np.isfinite(y) & np.isfinite(X).all(1) & (split != "")
    tr, va, te = ok & (split == "train"), ok & (split == "val"), ok & (split == "test")
    if tr.sum() < 20 or va.sum() < 10 or te.sum() < 10:
        return None
    yy = np.log1p(y)
    m = ridge_fit(X, yy, tr, va)
    p = ridge_pred(m, X)
    den = float(((yy[te] - yy[tr].mean()) ** 2).sum())
    rho, pv = spearmanr(p[te], y[te])
    d = {"r2_log": round(float(1 - ((p[te] - yy[te]) ** 2).sum() / den), 4) if den > 0 else None,
         "spearman_ahi": round(float(rho), 4), "p_ahi": float(pv),
         "alpha": m["alpha"], "n_feat": int(X.shape[1]),
         "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
         "desat_independent": bool(not has_sao2), "spearman_desat": None}
    if not has_sao2:                              # Report independent SpO2 correlation only when SaO2 is excluded
        zz = spo2["desat_burden"][te]
        okz = np.isfinite(zz)
        if okz.sum() >= 8 and len(np.unique(p[te][okz])) > 1:
            rz, pz = spearmanr(p[te][okz], zz[okz])
            d["spearman_desat"], d["spearman_desat_p"] = round(float(rz), 4), float(pz)
            d["spearman_desat_n"] = int(okz.sum())
    yb15 = (y[te] >= 15).astype(int)
    if len(np.unique(yb15)) >= 2:
        d["ridge_auroc_15"] = round(_au(yb15, p[te]), 4)
        d["ridge_auprc_15"] = round(_ap(yb15, p[te]), 4)
    else:
        d["ridge_auroc_15"] = d["ridge_auprc_15"] = None

    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = (X - mu) / sd
    prev = prev_lr or {}
    next_state, d["clf"], d["auroc_15"], d["auprc_15"] = {}, {}, None, None
    for c in AHI_CUTS:
        yb = (y >= c).astype(float)
        trb, vab, teb = tr, va, te
        rec = {"n_test": int(teb.sum()),
               "pos_rate_test": round(float((y[teb] >= c).mean()), 4) if teb.any() else None,
               "auroc": None, "auprc": None, "C": None}
        if trb.sum() < 20 or vab.sum() < 10 or len(np.unique(yb[trb])) < 2 \
                or len(np.unique(yb[vab])) < 2 or len(np.unique(yb[teb])) < 2:
            d["clf"][f"ahi_ge{c}"] = rec
            continue
        mod = _lr_fit(Xs, yb, trb, vab, prev.get(c, {}))
        s = mod["score"](Xs[teb])
        rec.update({"auroc": round(_au(yb[teb], s), 4), "auprc": round(_ap(yb[teb], s), 4),
                    "C": mod["C"], "n_train": int(trb.sum()),
                    "val_auroc": round(float(mod["val_auroc"]), 4)
                    if np.isfinite(mod["val_auroc"]) else None})
        d["clf"][f"ahi_ge{c}"] = rec
        if c == 15:
            d["auroc_15"], d["auprc_15"] = rec["auroc"], rec["auprc"]
        next_state[c] = mod["state"]
    return {**d, "_next": next_state}


# =========================================================================== Main Pipeline
def build_targets(recs):
    """Compute overnight respiratory event rate (resp_* events per hour)."""
    ev = json.loads((RES / "arousal_events.json").read_text(encoding="utf-8"))
    idx = {r: i for i, r in enumerate(recs)}
    ahi = np.full(len(recs), np.nan)
    for r, e in ev.items():
        i = idx.get(r)
        if i is None:
            continue
        h = float(e["duration_s"]) / 3600.0
        if h > 0:
            ahi[i] = sum(len(v) for k, v in e["events"].items() if k.startswith("resp_")) / h
    return ahi


def load_spo2(recs):
    arr = {c: np.full(len(recs), np.nan) for c in ("desat_burden", "t90")}
    idx = {r: i for i, r in enumerate(recs)}
    with open(RES / "spo2_odi.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            i = idx.get(row["rec"])
            if i is None:
                continue
            for c in arr:
                try:
                    arr[c][i] = float(row[c])
                except (KeyError, TypeError, ValueError):
                    pass
    return arr


def window_a1_emb(recs, win_rows: dict) -> dict:
    """Compute per-window subject means of cached contrastive EEG + Resp embeddings.

    Maps global subject indices from `official_raw_index.npz` to the active
    record subset by record ID so smoke subsets and full runs share one code path.
    """
    from eval_subspace_probes import load_mod
    f_eeg, _st, subj = load_mod("eeg")
    f_resp, _st2, subj2 = load_mod("resp")
    assert np.array_equal(subj, subj2), "EEG/Resp embedding row alignment mismatch"
    z = np.load(RAW_INDEX, allow_pickle=False)
    recs_all = [str(r) for r in z["recs"]]
    pos = {r: i for i, r in enumerate(recs_all)}                  # Record ID -> global subject index
    loc = {r: i for i, r in enumerate(recs)}                      # Record ID -> active subset index
    remap = np.full(len(recs_all), -1, np.int64)
    for r, i in loc.items():
        remap[pos[r]] = i
    n_rec = len(recs)
    out = {}
    for w, rows in win_rows.items():
        s_loc = remap[subj[rows]]                                  # Global subject index -> active subset row
        keep = s_loc >= 0                                          # Drop rows outside active subset
        cnt = np.bincount(s_loc[keep], minlength=n_rec).astype(np.float64)
        parts = []
        for f in (f_eeg, f_resp):
            acc = np.zeros((n_rec, f.shape[1]), np.float64)
            np.add.at(acc, s_loc[keep], f[rows][keep].astype(np.float64))
            parts.append(acc)
        M = np.hstack(parts)
        M[cnt < 1] = np.nan
        M[cnt >= 1] /= cnt[cnt >= 1, None]
        out[w] = M
    return out


def key_row(d, has_sao2):
    if d is None:
        return {k: None for k in ("r2_log", "spearman_ahi", "p_ahi", "ridge_auroc_15",
                                  "auroc_15", "auprc_15")} | {
            "auroc_5": None, "auprc_5": None, "auroc_30": None, "auprc_30": None,
            "spearman_desat": None, "desat_independent": bool(not has_sao2),
            "n_test": 0, "n_feat": None}
    clf = d["clf"]
    return {"r2_log": d["r2_log"], "spearman_ahi": d["spearman_ahi"], "p_ahi": d["p_ahi"],
            "ridge_auroc_15": d["ridge_auroc_15"], "ridge_auprc_15": d["ridge_auprc_15"],
            "auroc_5": clf["ahi_ge5"]["auroc"], "auprc_5": clf["ahi_ge5"]["auprc"],
            "auroc_15": d["auroc_15"], "auprc_15": d["auprc_15"],
            "auroc_30": clf["ahi_ge30"]["auroc"], "auprc_30": clf["ahi_ge30"]["auprc"],
            "spearman_desat": d["spearman_desat"], "desat_independent": d["desat_independent"],
            "n_test": d["n_test"], "n_feat": d["n_feat"], "alpha": d["alpha"],
            "clf": {k: {kk: vv for kk, vv in v.items() if kk != "n_train"} for k, v in clf.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0,
                    help="Smoke test on N sampled records (train/val/test >= 15 each); skips cache/output writes")
    ap.add_argument("--n-proc", type=int, default=4)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--no-a1", action="store_true", help="Skip appending cached contrastive embeddings")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    t_start = time.time()

    z = np.load(RAW_INDEX, allow_pickle=False)
    recs_all = [str(r) for r in z["recs"]]
    onset_all = z["onset"].astype(np.int64)
    off = z["off"].astype(np.int64)
    raw_all = z["raw"].astype(np.int64)
    raw_parts = [raw_all[int(off[i]):int(off[i + 1])] for i in range(len(recs_all))]

    sp = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    lab = {r: k for k in ("train", "val", "test") for r in sp[k]}
    assert len(lab) == 994 and sp["n_records"] == 994 and sp.get("seed") == 1
    split_all = np.array([lab[r] for r in recs_all])

    keep = np.arange(len(recs_all))
    smoke = args.smoke > 0
    if smoke:
        rng = np.random.default_rng(SEED)
        n_test = 15
        n_val = 15
        n_train = max(args.smoke - n_test - n_val, 60)
        pick = np.concatenate([rng.permutation(np.flatnonzero(split_all == s))[:n]
                               for s, n in (("train", n_train), ("val", n_val), ("test", n_test))])
        keep = np.sort(pick)
    recs = [recs_all[i] for i in keep]
    onset = onset_all[keep]
    split = split_all[keep]
    _log(f"Records {len(recs)} ({'smoke' if smoke else 'full'}) split=" +
         ", ".join(f"{s}={int((split == s).sum())}" for s in ("train", "val", "test")))

    arr, rebuilt, ex_sec = load_or_build(recs, onset, args.n_proc, smoke, args.rebuild_cache)
    _log(f"Features: uni {arr['uni'].shape}, coupling {arr['cr'].shape}; "
         f"median series length {int(np.median(arr['series_len']))} s")
    assert list(map(str, arr["recs"])) == list(recs), "Cached record order mismatches active record order"
    L_arr = np.where(arr["series_len"] > 0, arr["series_len"] // 30, 0)

    ahi = build_targets(recs)
    spo2 = load_spo2(recs)
    _log(f"AHI available: {int(np.isfinite(ahi).sum())}, median {np.nanmedian(ahi):.1f}")

    # ------------------------------------------------------------- Self-checks
    selfchk = {"ver": CACHE_VER, "elapsed_extract_s": round(ex_sec, 1), "rebuilt": bool(rebuilt)}
    wi_full = WIN_NAMES.index("full")
    cr, cs = arr["cr"][:, wi_full], arr["cs"][:, wi_full]
    r0_idx = [k * len(COUPLING_FEATS) for k in range(N_PAIR)]
    ok_pair = np.isfinite(cr[:, r0_idx]).all(1) & np.isfinite(cs[:, r0_idx]).all(1)
    m_real = float(np.mean(np.abs(cr[ok_pair][:, r0_idx]))) if ok_pair.any() else float("nan")
    m_surr = float(np.mean(np.abs(cs[ok_pair][:, r0_idx]))) if ok_pair.any() else float("nan")
    ratio = m_surr / m_real if m_real and np.isfinite(m_real) else float("nan")
    selfchk["surrogate_break"] = {"window": "full", "n_records": int(ok_pair.sum()),
                                  "mean_abs_r0_real": round(m_real, 5),
                                  "mean_abs_r0_surr": round(m_surr, 5),
                                  "ratio_surr_over_real": round(ratio, 5),
                                  "passed": bool(np.isfinite(m_real) and m_real > m_surr)}
    assert selfchk["surrogate_break"]["passed"], \
        f"Circular-shift surrogate failed to reduce cross-channel coupling: |r0| real {m_real:.4f} <= surr {m_surr:.4f}"

    # ---- Self-checks 2/3: scalars accumulated during build_features before discarding 1 Hz series
    sc = np.asarray(arr["selfchk"], np.float64)
    max_dstd, n_chk = float(sc[0]), int(sc[1])
    selfchk["surrogate_std_preserved"] = {"n_series": n_chk, "max_abs_delta_std": max_dstd,
                                          "tol": 1e-5, "passed": bool(max_dstd < 1e-5)}
    assert selfchk["surrogate_std_preserved"]["passed"], f"Circular shift altered marginal std: {max_dstd:.3e}"
    if np.isfinite(sc[2]):
        selfchk["shift_vs_permutation_r0"] = {
            "n_records": int(arr["selfchk_n"]),
            "mean_abs_r0_real": round(float(sc[2]), 5),
            "mean_abs_r0_shift": round(float(sc[3]), 5),
            "mean_abs_r0_perm": round(float(sc[4]), 5),
            "note": f"Matched-segment comparison (first EQ_SEC={EQ_SEC} s): real {float(sc[2]):.3f} > "
                    f"circular shift {float(sc[3]):.3f} > strict permutation {float(sc[4]):.3f}. "
                    "Strict permutation destroys temporal autocorrelation and spectra, whereas circular shift "
                    "preserves marginal spectra/DFA and breaks only cross-channel synchrony, providing a tighter null."}
    for k, v in selfchk.items():
        if isinstance(v, dict) and "passed" in v:
            _log(f"  Self-check {k}: passed={v['passed']} {v}")
        elif isinstance(v, dict):
            _log(f"  Self-check {k}: {v}")

    # ------------------------------------------------------------- Availability
    avail = {}
    for wi, w in enumerate(WIN_NAMES):
        uni_ok = np.isfinite(arr["uni"][:, wi]).all(1)
        cpl_ok = uni_ok & np.isfinite(arr["cr"][:, wi]).all(1) & np.isfinite(arr["cs"][:, wi]).all(1)
        need_sec = max(150, (WIN_SEC[w] // 4) if WIN_SEC[w] else 150)
        # Check nominal window coverage from sleep onset to recording end
        valid_sec = np.where(onset >= 0, L_arr - np.maximum(onset, 0) * 1, 0)
        avail[w] = {"min_valid_sec": int(need_sec),
                    "n_reach_window": int((valid_sec >= need_sec).sum()),
                    "n_uni_valid": int(uni_ok.sum()),
                    "n_cpl_valid": int(cpl_ok.sum()),
                    "uni_by_split": {s: int((uni_ok & (split == s)).sum()) for s in ("train", "val", "test")},
                    "cpl_by_split": {s: int((cpl_ok & (split == s)).sum()) for s in ("train", "val", "test")}}
        _log(f"Window {w:6s}: univariate valid {int(uni_ok.sum())} (train {avail[w]['uni_by_split']['train']}"
             f"/val {avail[w]['uni_by_split']['val']}/test {avail[w]['uni_by_split']['test']}), "
             f"coupling valid {int(cpl_ok.sum())}")

    # ------------------------------------------------------------- Feature column indices
    ch_cols, p = {}, 0
    for k in UNI_PHYS:
        ch_cols[k] = np.arange(p, p + len(UNI_FEATS))
        p += len(UNI_FEATS)
    ch_cols["SaO2"] = np.arange(p, p + len(SAO2_FEATS))
    pair_cols, k = {}, 0
    for a in range(len(COUPLING_CH)):
        for b in range(a + 1, len(COUPLING_CH)):
            pair_cols[(COUPLING_CH[a], COUPLING_CH[b])] = np.arange(k * len(COUPLING_FEATS),
                                                                    (k + 1) * len(COUPLING_FEATS))
            k += 1
    dfa_cols = np.array([ch_cols[c][-1] for c in list(UNI_PHYS) + ["SaO2"]])

    def uni_cols(groups, with_dfa=True):
        cols = np.concatenate([ch_cols[c] for g in groups for c in CH_GROUP[g]])
        return np.sort(cols if with_dfa else cols[~np.isin(cols, dfa_cols)])

    def cpl_cols(groups):
        names = [c for g in groups for c in CH_GROUP[g]]
        cols = [v for (a, b), v in pair_cols.items() if a in names and b in names]
        return np.concatenate(cols) if cols else np.zeros(0, int)

    # ------------------------------------------------------------- Per-window contrastive embedding means
    emb = None
    if not args.no_a1:
        t = time.perf_counter()
        win_rows = {}
        pos = {r: j for j, r in enumerate(recs_all)}          # Record ID -> global index
        for w in WIN_NAMES:
            m = np.zeros(int(off[-1]), bool)
            for i, rec in enumerate(recs):
                if onset[i] < 0:
                    continue
                j = pos[rec]
                idx = raw_parts[j]
                mm = idx >= onset[i] if WIN_SEC[w] is None else \
                    (idx >= onset[i]) & (idx < onset[i] + WIN_SEC[w] // 30)
                m[int(off[j]):int(off[j + 1])] = mm
            win_rows[w] = m
        emb = window_a1_emb(recs, win_rows)
        _log(f"Per-window contrastive embedding means ({time.perf_counter() - t:.1f}s); "
             f"full dim={emb['full'].shape[1]}, valid={int(np.isfinite(emb['full']).all(1).sum())}")

    # ------------------------------------------------------------- Sensor ladder
    _log("=== Sensor ladder (within-subset univariate [with DFA] + real coupling) ===")
    ladder = {}
    for s in SENSOR_ORDER:
        groups = CHANNEL_SETS[s]
        ucols, ccols = uni_cols(groups), cpl_cols(groups)
        has_sao2 = "SaO2" in groups
        state = {}
        ladder[s] = {}
        for wi, w in enumerate(WIN_NAMES):
            blocks = [arr["uni"][:, wi][:, ucols], arr["cr"][:, wi][:, ccols]]
            if s == "Full_PSG+A1_emb" and emb is not None:
                blocks.append(emb[w])
            X = np.hstack(blocks)
            d = evaluate(X, ahi, split, spo2, has_sao2, state.get("prev"))
            ladder[s][w] = key_row(d, has_sao2)
            if d is not None:
                state["prev"] = d["_next"]
            r = ladder[s][w]
            _log(f"  {s:18s} {w:6s} R²={_fmt(r['r2_log'])} ρ={_fmt(r['spearman_ahi'])} "
                 f"AUROC15={_fmt(r['auroc_15'])} d={r['n_feat']} n_test={r['n_test']}")

    # ------------------------------------------------------------- Coupling attribution
    _log("=== Multiscale coupling attribution ablation ===")
    attribution = {}
    for s in ATTR_ORDER:
        groups = ATTR_SETS[s]
        has_sao2 = "SaO2" in groups
        ucols = uni_cols(groups, True)      # Univariate including DFA
        wcols = uni_cols(groups, False)     # Univariate excluding DFA alpha columns
        ccols = cpl_cols(groups)            # Within-subset cross-channel pairs
        attribution[s] = {}
        for cond in ATTR_ORDER_CONDS:
            attribution[s][cond] = {}
            state = {}                       # Independent warm-start per condition across windows (10->30->90->full)
            for wi, w in enumerate(WIN_NAMES):
                if cond == "univariate_only":
                    blocks = [arr["uni"][:, wi][:, ucols]]
                elif cond == "univariate_no_dfa":
                    blocks = [arr["uni"][:, wi][:, wcols]]
                elif cond == "coupling_real_only":
                    blocks = [arr["cr"][:, wi][:, ccols]]
                elif cond == "coupling_surr_only":
                    blocks = [arr["cs"][:, wi][:, ccols]]
                elif cond == "univariate+coupling_real":
                    blocks = [arr["uni"][:, wi][:, ucols], arr["cr"][:, wi][:, ccols]]
                else:  # univariate+coupling_surr
                    blocks = [arr["uni"][:, wi][:, ucols], arr["cs"][:, wi][:, ccols]]
                X = np.hstack(blocks)
                d = evaluate(X, ahi, split, spo2, has_sao2, state.get("prev"))
                attribution[s][cond][w] = key_row(d, has_sao2)
                if d is not None:
                    state["prev"] = d["_next"]
                r = attribution[s][cond][w]
                _log(f"  {s:28s} {cond:24s} {w:6s} R²={_fmt(r['r2_log'])} "
                     f"ρ={_fmt(r['spearman_ahi'])} AUROC15={_fmt(r['auroc_15'])} d={r['n_feat']}")

    deltas = {}
    for s in ATTR_ORDER:
        A = attribution[s]
        deltas[s] = {}
        for w in WIN_NAMES:
            row = {}
            for k in DELTA_KEYS:
                def g(cond):
                    v = A[cond][w].get(k)
                    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and \
                        np.isfinite(v) else None
                if any(g(c) is None for c in DELTA_CONDS):
                    row[k] = {"delta_real": None, "delta_surr": None,
                              "delta_real_minus_surr": None, "dfa_contribution": None}
                    continue
                d_real = g("univariate+coupling_real") - g("univariate_only")
                d_surr = g("univariate+coupling_surr") - g("univariate_only")
                row[k] = {"delta_real": round(d_real, 4), "delta_surr": round(d_surr, 4),
                          "delta_real_minus_surr": round(d_real - d_surr, 4),
                          "dfa_contribution": round(g("univariate_only") - g("univariate_no_dfa"), 4)}
            deltas[s][w] = row
        _log(f"  Delta {s}: " + "; ".join(
            f"{w} Δreal−surr(r2)={deltas[s][w]['r2_log']['delta_real_minus_surr']}" for w in WIN_NAMES))

    # ------------------------------------------------------------- Summary
    out = {
        "meta": {"script": "scripts/eval_overnight_ahi_coupling.py",
                 "purpose": "Overnight AHI sensor ladder and multiscale fractal/coupling attribution",
                 "n_records": len(recs), "smoke": bool(smoke),
                 "split": {s: int((split == s).sum()) for s in ("train", "val", "test")},
                 "cache_ver": CACHE_VER, "rebuilt_cache": bool(rebuilt),
                 "extract_elapsed_s": round(ex_sec, 1),
                 "elapsed_s": round(time.time() - t_start, 1),
                 "env": {"OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                         "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                         "n_proc": args.n_proc}},
        "self_checks": selfchk,
        "windows": {"definitions": {w: (WIN_SEC[w] if WIN_SEC[w] else "onset→end (full night)") for w in WIN_NAMES},
                    "min_valid_sec_rule": "max(150, T_nominal//4)",
                    "availability": {w: {k: v for k, v in avail[w].items() if k != "n_reach_window"}
                                     for w in WIN_NAMES}},
        "features": {
            "series_1hz": list(SERIES),
            "coupling_channels": list(COUPLING_CH),
            "univariate_per_channel": {"phys": list(UNI_PHYS), "feats": list(UNI_FEATS),
                                       "sao2": list(SAO2_FEATS),
                                       "n_dims": int(N_UNI)},
            "coupling": {"pairs": N_PAIR, "feats": list(COUPLING_FEATS), "n_dims": int(N_COUP),
                         "dfa_scales": list(DFA_SCALES), "dcca_scales": list(DCCA_SCALES),
                         "lag_search_s": [-LAG_MAX, LAG_MAX, LAG_STEP],
                         "surrogate": "circular shift of channel k by round(k*L/6) s"},
            "selfcheck_image": {"surrogate_std_max_delta": float(sc[0]), "n_series_checked": int(sc[1]),
                                "shift_vs_perm_r0": [float(sc[2]), float(sc[3]), float(sc[4])]},
        },
        "sensor_ladder": ladder,
        "attribution": attribution,
        "deltas": deltas,
    }

    txt = json.dumps(out, indent=1, ensure_ascii=False, default=_np_default)
    if smoke:
        _log(f"Smoke run passed ({time.time() - t_start:.1f}s); output not written.")
        print(txt[:4000])
        return
    tmp = Path(args.out).with_name(Path(args.out).name + ".tmp")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, args.out)
    _log(f"Saved -> {args.out} (elapsed {time.time() - t_start:.1f}s)")
    _print_tables(ladder, deltas)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _fmt(v, nd=3):
    return "  —  " if v is None else f"{v:+.{nd}f}"


def _print_tables(ladder, deltas) -> None:
    print("\n=== Sensor ladder summary (R²_log / ρ_AHI / AUROC15) ===")
    hdr = f"{'subset':18s}" + "".join(f"{w:>22s}" for w in WIN_NAMES)
    print(hdr)
    for s in SENSOR_ORDER:
        cells = []
        for w in WIN_NAMES:
            r = ladder[s][w]
            cells.append(f"{_fmt(r['r2_log'], 2)}/{_fmt(r['spearman_ahi'], 2)}/"
                         f"{_fmt(r['auroc_15'], 2)}".rjust(21))
        print(f"{s:18s}" + "".join(c.rjust(22) for c in cells))
    print("\n=== Coupling attribution (Δ vs univariate_only: r2_log / ρ / AUROC15) ===")
    for s in ATTR_ORDER:
        print(f"-- {s}")
        for w in WIN_NAMES:
            row = deltas[s][w]
            d = row["r2_log"]
            print(f"   {w:6s} Δreal={_fmt(d['delta_real'])} Δsurr={_fmt(d['delta_surr'])} "
                  f"Δreal−surr={_fmt(d['delta_real_minus_surr'])} "
                  f"| Δrho_real−surr={_fmt(row['spearman_ahi']['delta_real_minus_surr'])} "
                  f"| DFA={_fmt(d['dfa_contribution'])}")


if __name__ == "__main__":
    main()
