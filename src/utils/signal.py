"""Unified signal preprocessing, bandpass envelope, and MAT v4 memmap utilities."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import butter, hilbert, resample_poly, sosfilt, sosfiltfilt

FS_OUT = 128.0
FS_CINC_RAW = 200.0


def clean_1d(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y


def target_len(n: int, fs_in: float = FS_CINC_RAW, fs_out: float = FS_OUT) -> int:
    return (int(n) * int(round(fs_out))) // int(round(fs_in))


def resample_train(x: np.ndarray, fs_in: float = FS_CINC_RAW, fs_out: float = FS_OUT) -> np.ndarray:
    """Polyphase rational resampling (matches tri_epoch/train pipeline)."""
    x = clean_1d(x)
    up, dn = int(round(fs_out)), int(round(fs_in))
    g = int(np.gcd(up, dn))
    y = resample_poly(x, up // g, dn // g)
    n_tgt = target_len(len(x), fs_in, fs_out)
    return y[:n_tgt]


def resample_official(x: np.ndarray, fs_in: float = FS_CINC_RAW, fs_out: float = FS_OUT) -> np.ndarray:
    """60 Hz 4th-order Butterworth SOS lowpass + linear interpolation (matches tri_epoch/official & multi_npy)."""
    x = clean_1d(x)
    cutoff = min(60.0, fs_in * 0.45)
    sos = butter(4, cutoff, btype="low", fs=fs_in, output="sos")
    xf = sosfiltfilt(sos, x)
    t_out = np.arange(target_len(len(x), fs_in, fs_out), dtype=np.float64) / fs_out
    return np.interp(t_out, np.arange(len(x), dtype=np.float64) / fs_in, xf)


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = float(np.nanmean(x))
    s = float(np.nanstd(x))
    return (x - m) / s if s > 0.0 else (x - m)


def zscore_clip(x: np.ndarray, clip: float = 20.0) -> np.ndarray:
    y = zscore(clean_1d(x))
    return np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -clip, clip)


def band_power_1d(
    x: np.ndarray,
    fs: float,
    lo: float,
    hi: float,
    causal: bool = False,
    is_env: bool = False,
    order: int = 3,
) -> np.ndarray:
    """Continuous 1D SOS bandpass -> instantaneous analytic power (or amplitude envelope)."""
    x = clean_1d(x)
    nyq = fs / 2.0
    hi_eff = min(hi, nyq * 0.95)
    sos = butter(order, [lo / nyq, hi_eff / nyq], btype="band", output="sos")
    if causal:
        y = sosfilt(sos, x)
        return np.abs(y) if is_env else (y * y)
    y = sosfiltfilt(sos, x)
    n = len(y)
    nf = next_fast_len(n)
    env = np.abs(hilbert(y, N=nf)[:n])
    return env if is_env else (env * env)


def parse_hea_channels(hea_path: Path | str) -> list[str]:
    """Parse WFDB .hea channel names in exact row order."""
    lines = [ln.strip() for ln in Path(hea_path).read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise ValueError(f"Empty header: {hea_path}")
    header_parts = lines[0].split()
    n_sig = int(header_parts[1])
    ch_names: list[str] = []
    for ln in lines[1 : 1 + n_sig]:
        parts = ln.split()
        ch_names.append(parts[-1] if parts else "")
    return ch_names


def read_mat_v4_channel(mat_path: Path | str, ch: int | str, hea_path: Path | str | None = None) -> np.ndarray:
    """Zero-copy strided memmap read of one channel from a WFDB MAT v4 int16 file (~50x faster than loadmat)."""
    p = Path(mat_path)
    with open(p, "rb") as f:
        hdr = f.read(20)
        _mtype, mrows, ncols, _imagf, namelen = struct.unpack("<5I", hdr)
    if isinstance(ch, str):
        hp = Path(hea_path) if hea_path is not None else p.with_suffix(".hea")
        names = parse_hea_channels(hp)
        if ch not in names:
            raise KeyError(f"Channel {ch!r} not found in {hp} (available: {names})")
        ch_idx = names.index(ch)
        if len(names) != mrows:
            raise ValueError(f"Header channels ({len(names)}) != MAT rows ({mrows}) in {p}")
    else:
        ch_idx = int(ch)
        if not (0 <= ch_idx < mrows):
            raise IndexError(f"Channel index {ch_idx} out of range [0, {mrows}) in {p}")
    mm = np.memmap(p, dtype="<i2", mode="r", offset=20 + namelen, shape=(ncols, mrows))
    return np.asarray(mm[:, ch_idx], dtype=np.float64)
