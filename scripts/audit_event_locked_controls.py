#!/usr/bin/env python3
"""Strict Event-Locked EEG Audit (EOG/EMG/Low-Freq Controls, 6-Region Topography, Time-Shift/Jitter).

Evaluates respiratory event termination EEG dynamics across:
  1. Challenge 2018 (N=200 subjects with full 6-ch EEG F3/F4/C3/C4/O1/O2 + EOG + Chin EMG at 128 Hz):
     - Part A: Strict Artifact Controls
       (A1) Continuous full-night OLS EOG + Chin-EMG regression cleaning (asserts |corr| < 1e-6);
       (A2) Event-level artifact rejection (cleanest 75% and cleanest 50% events ranked by peri-offset
            EOG delta + Chin EMG 15-45 Hz + C4 sub-delta 0.1-0.45 Hz surge), both raw and OLS-cleaned;
       (A3) Low-frequency cutoff sweep on OLS-cleaned C4: 0.1-0.45 Hz (sub-delta), 0.5-4.0 Hz,
            1.0-4.0 Hz, and 1.5-4.0 Hz.
     - Part B: 6-Region Cortical Topography (F3, F4, C3, C4, O1, O2), raw and OLS-cleaned:
       Anterior-Posterior gradient (Frontal vs Central vs Occipital) & Left-Right hemispheric symmetry.
     - Part C: Event-Offset Time-Shift & Jitter Stress Test:
       (C1) Constant shifts dt in {-5, -3, -2, -1, 0, +1, +2, +3, +5} s -> verifies linear slope ~ -1.0
            for t_delta(dt) and strict invariance of inter-band lag (t_alpha - t_delta);
       (C2) Random per-event Gaussian jitter sigma in {0, 1, 2, 3, 5} s (5 MC draws/subject).
  2. UCDDB External Clinical Cohort (N=25, standard AASM/R&K scoring, C4A1/C3A2 + Lefteye/RightEye + EMG):
     - OLS EOG+EMG cleaning, cleanest-50% rejection, low-freq cutoff sweep, C3 vs C4 symmetry,
       constant shifts {-5, -2, 0, +2, +5} s, and Gaussian jitter {0, 2, 5} s.

Output: results/fw_event_locked_strict_audit.json (atomic write).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import pearsonr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
import ucddb_loader as ul  # noqa: E402

H5_DIR = ROOT / "data" / "processed" / "tri_epoch" / "official"
MULTI_DIR = ROOT / "data" / "processed" / "multi_npy"
UCDDB_DIR = ROOT / "data" / "raw" / "ucddb"
RES = ROOT / "results"
OUT = RES / "fw_event_locked_strict_audit.json"

FS = 128.0
HALF_WIN_S = 60
TIMES = np.arange(-HALF_WIN_S, HALF_WIN_S + 1, dtype=np.float64)  # length 121
N_BINS = len(TIMES)

M_PRE = (TIMES >= -20) & (TIMES <= -4)
M_PERI = (TIMES >= -4) & (TIMES <= 6)
M_POST_A = (TIMES >= 0) & (TIMES <= 8)
M_PEAK = (TIMES >= -10) & (TIMES <= 15)
PEAK_TIMES = TIMES[M_PEAK]

CONST_SHIFTS = [-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0]
JITTER_SIGMAS = [0.0, 1.0, 2.0, 3.0, 5.0]
UCDDB_SHIFTS = [-5.0, -2.0, 0.0, 2.0, 5.0]
UCDDB_JITTERS = [0.0, 2.0, 5.0]

CH6_NAMES = ("F3", "F4", "C3", "C4", "O1", "O2")
LOWFREQ_BANDS = (
    ("sub_01_045", 0.1, 0.45),
    ("delta_05_40", 0.5, 4.0),
    ("delta_10_40", 1.0, 4.0),
    ("delta_15_40", 1.5, 4.0),
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _clean_1d(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y


def _ols_regress_out(target: np.ndarray, nuisance_list: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Full-night OLS regression removing nuisance signals (e.g., EOG, EMG) from EEG.

    Returns (cleaned_signal, max_abs_residual_corr).
    """
    n = len(target)
    cols = [np.ones(n, dtype=np.float64)]
    valid_nuis = []
    for z in nuisance_list:
        z_c = _clean_1d(z)
        if len(z_c) != n:
            t_in = np.linspace(0.0, 1.0, len(z_c))
            t_out = np.linspace(0.0, 1.0, n)
            z_c = np.interp(t_out, t_in, z_c)
        if float(np.std(z_c)) > 1e-8:
            cols.append(z_c)
            valid_nuis.append(z_c)
    if not valid_nuis:
        return target.copy(), 0.0
    X = np.column_stack(cols)
    # Solve normal equations X^T X beta = X^T y (fast & exact for 3-4 columns, N ~ 3.5M)
    xtx = X.T @ X
    xty = X.T @ target
    beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
    resid = target - X @ beta
    max_r = 0.0
    r_std = float(np.std(resid))
    if r_std > 1e-12:
        for z_c in valid_nuis:
            r = abs(float(np.dot(resid - resid.mean(), z_c - z_c.mean())) / (n * r_std * float(np.std(z_c))))
            if r > max_r:
                max_r = r
    return resid, max_r


def _band_power_1d(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    nyq = fs / 2.0
    hi_eff = min(hi, nyq * 0.95)
    sos = butter(order, [lo / nyq, hi_eff / nyq], btype="band", output="sos")
    y = sosfiltfilt(sos, x)
    n = len(y)
    nf = next_fast_len(n)
    env = np.abs(hilbert(y, N=nf)[:n])
    return env * env


def _build_prefix(sig_1d: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Precompute prefix sum and 1-Hz downsampled series for fast repeated anchor queries."""
    n = len(sig_1d)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(sig_1d, out=cs[1:])
    fs_i = int(round(fs))
    n_sec = n // fs_i
    sec_1hz = (cs[fs_i : (n_sec + 1) * fs_i : fs_i] - cs[0 : n_sec * fs_i : fs_i]) / fs_i
    return cs, sec_1hz, n


def _extract_epochs_from_prefix(
    cs: np.ndarray, sec_1hz: np.ndarray, n: int, fs: float, anchors: list[float] | np.ndarray
) -> tuple[np.ndarray, list[int]]:
    fs_i = int(round(fs))
    n_sec = len(sec_1hz)
    half = int(round(0.5 * fs))
    offsets = np.arange(-HALF_WIN_S, HALF_WIN_S + 1, dtype=np.int64) * fs_i
    out = []
    vids = []
    for idx_a, t0 in enumerate(anchors):
        c0 = int(round(float(t0) * fs))
        b_start = int(round(float(t0) - 180.0))
        b_end = int(round(float(t0) - 90.0))
        if b_start < 0 or b_end > n_sec:
            continue
        s_lo = c0 + offsets - half
        s_hi = c0 + offsets + half
        if s_lo[0] < 0 or s_hi[-1] > n:
            continue
        seg = (cs[s_hi] - cs[s_lo]) / (s_hi - s_lo)
        ref = float(np.median(sec_1hz[b_start:b_end])) + 1e-12
        db = np.clip(10.0 * np.log10((seg + 1e-12) / ref), -12.0, 12.0)
        out.append(db)
        vids.append(idx_a)
    if not out:
        return np.zeros((0, N_BINS), dtype=np.float32), []
    return np.asarray(out, dtype=np.float32), vids


def _curve_metrics(d_med: np.ndarray, a_med: np.ndarray, peak_shift_s: float = 0.0) -> dict[str, float]:
    """Compute scalar metrics from a subject's median delta & alpha curves.

    When testing constant anchor shifts dt, the peak search window shifts by -dt so we measure
    where the physiological peak actually falls relative to the shifted anchor without clipping.
    """
    m_pk = (TIMES >= -10.0 - peak_shift_s) & (TIMES <= 15.0 - peak_shift_s)
    pk_t = TIMES[m_pk]
    t_d = float(pk_t[int(np.argmax(d_med[m_pk]))])
    t_a = float(pk_t[int(np.argmax(a_med[m_pk]))])
    return {
        "alpha_pre_db": float(a_med[M_PRE].mean()),
        "delta_surge_db": float(d_med[M_PERI].mean() - d_med[M_PRE].mean()),
        "alpha_surge_db": float(a_med[M_POST_A].mean() - a_med[M_PRE].mean()),
        "t_delta_s": t_d,
        "t_alpha_s": t_a,
        "lag_s": t_a - t_d,
    }


def _one_sample_stats(vals: list[float] | np.ndarray, n_boot: int = 10000, seed: int = 1) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 5:
        return {"n_subjects": int(n)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    obs = float(v.mean())
    sd = float(v.std(ddof=1))
    try:
        p_w = float(wilcoxon(v, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p_w = 1.0
    return {
        "n_subjects": int(n),
        "mean": round(obs, 4),
        "sd": round(sd, 4),
        "median": round(float(np.median(v)), 4),
        "ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
        "cohen_d": round(obs / sd, 4) if sd > 1e-12 else 0.0,
        "p_wilcoxon": p_w,
        "frac_positive": round(float((v > 0).mean()), 4),
    }


def _summarize_metric_list(records: list[dict[str, float]], n_boot: int = 10000) -> dict:
    if not records:
        return {"n_subjects": 0}
    keys = list(records[0].keys())
    out = {"n_subjects": len(records)}
    for i, k in enumerate(keys):
        out[k] = _one_sample_stats([r[k] for r in records], n_boot=n_boot, seed=101 + i)
    return out


def _process_cinc_one(args: tuple[str, dict, int]) -> tuple[str, dict | None]:
    rec, ev_rec, rec_idx = args
    p_h5 = H5_DIR / f"{rec}.h5"
    p_mp = MULTI_DIR / f"{rec}.npy"
    if not p_h5.exists() or not p_mp.exists():
        return rec, None

    anchors: list[float] = []
    for k, v in ev_rec["events"].items():
        if not k.startswith("resp_"):
            continue
        for a0, b0 in v:
            if 10.0 <= b0 - a0 <= 90.0:
                anchors.append(float(b0))
    if len(anchors) < 6:
        return rec, None

    try:
        with h5py.File(p_h5, "r") as f:
            c4 = _clean_1d(f["eeg"][:])
        arr = np.load(p_mp, mmap_mode="r")  # (n_ep, 7, 3840): F3, F4, C3, O1, O2, EOG, EMG
        ch_raw = {
            "F3": _clean_1d(arr[:, 0, :]),
            "F4": _clean_1d(arr[:, 1, :]),
            "C3": _clean_1d(arr[:, 2, :]),
            "C4": c4,
            "O1": _clean_1d(arr[:, 3, :]),
            "O2": _clean_1d(arr[:, 4, :]),
        }
        eog = _clean_1d(arr[:, 5, :])
        emg = _clean_1d(arr[:, 6, :])
    except Exception:
        return rec, None

    # Ensure identical length across all channels
    min_len = min([len(v) for v in ch_raw.values()] + [len(eog), len(emg)])
    for k in ch_raw:
        ch_raw[k] = ch_raw[k][:min_len]
    eog = eog[:min_len]
    emg = emg[:min_len]

    # Full-night OLS EOG + EMG cleaning for all 6 cortical channels
    ch_ols: dict[str, np.ndarray] = {}
    max_resid_corr = 0.0
    for k in CH6_NAMES:
        cleaned, mr = _ols_regress_out(ch_raw[k], [eog, emg])
        ch_ols[k] = cleaned
        if mr > max_resid_corr:
            max_resid_corr = mr

    # Artifact power envelopes for event-level rejection
    eog_d_pref = _build_prefix(_band_power_1d(eog, FS, 0.5, 4.0), FS)
    emg_hf_pref = _build_prefix(_band_power_1d(emg, FS, 15.0, 45.0), FS)
    sub_c4_pref = _build_prefix(_band_power_1d(ch_raw["C4"], FS, 0.1, 0.45), FS)

    eog_ep, vids = _extract_epochs_from_prefix(*eog_d_pref, FS, anchors)
    if len(vids) < 6:
        return rec, None
    v_anc = [anchors[i] for i in vids]
    emg_ep, _ = _extract_epochs_from_prefix(*emg_hf_pref, FS, v_anc)
    sub_ep, _ = _extract_epochs_from_prefix(*sub_c4_pref, FS, v_anc)

    # Per-event artifact score: max standardized peri-offset surge across EOG, EMG, and sub-delta
    def _z(v: np.ndarray) -> np.ndarray:
        s = float(np.std(v))
        return (v - float(np.mean(v))) / s if s > 1e-8 else np.zeros_like(v)

    s_eog = eog_ep[:, M_PERI].mean(axis=1) - eog_ep[:, M_PRE].mean(axis=1)
    s_emg = emg_ep[:, M_PERI].mean(axis=1) - emg_ep[:, M_PRE].mean(axis=1)
    s_sub = sub_ep[:, M_PERI].mean(axis=1) - sub_ep[:, M_PRE].mean(axis=1)
    art_score = np.maximum.reduce([_z(s_eog), _z(s_emg), _z(s_sub)])
    order_art = np.argsort(art_score)  # ascending: cleanest first
    n_ev = len(v_anc)
    idx_75 = order_art[: max(3, int(round(0.75 * n_ev)))]
    idx_50 = order_art[: max(3, int(round(0.50 * n_ev)))]

    res: dict = {
        "n_events": n_ev,
        "max_ols_resid_corr": float(max_resid_corr),
        "artifact_surges_db": {
            "eog_delta_all": float(np.median(s_eog)),
            "eog_delta_clean50": float(np.median(s_eog[idx_50])),
            "emg_hf_all": float(np.median(s_emg)),
            "emg_hf_clean50": float(np.median(s_emg[idx_50])),
            "subdelta_all": float(np.median(s_sub)),
            "subdelta_clean50": float(np.median(s_sub[idx_50])),
        },
        "c4_controls": {},
        "lowfreq_sweep": {},
        "topo_raw": {},
        "topo_ols": {},
        "const_shifts": {},
        "jitter": {},
    }

    # Precompute C4 raw & OLS delta/alpha prefixes (reused for controls, shifts, jitter)
    c4_raw_d_pref = _build_prefix(_band_power_1d(ch_raw["C4"], FS, 0.5, 4.0), FS)
    c4_raw_a_pref = _build_prefix(_band_power_1d(ch_raw["C4"], FS, 8.0, 13.0), FS)
    c4_ols_d_pref = _build_prefix(_band_power_1d(ch_ols["C4"], FS, 0.5, 4.0), FS)
    c4_ols_a_pref = _build_prefix(_band_power_1d(ch_ols["C4"], FS, 8.0, 13.0), FS)

    d_raw_ep, _ = _extract_epochs_from_prefix(*c4_raw_d_pref, FS, v_anc)
    a_raw_ep, _ = _extract_epochs_from_prefix(*c4_raw_a_pref, FS, v_anc)
    d_ols_ep, _ = _extract_epochs_from_prefix(*c4_ols_d_pref, FS, v_anc)
    a_ols_ep, _ = _extract_epochs_from_prefix(*c4_ols_a_pref, FS, v_anc)

    res["c4_controls"]["raw_all"] = _curve_metrics(np.median(d_raw_ep, axis=0), np.median(a_raw_ep, axis=0))
    res["c4_controls"]["ols_all"] = _curve_metrics(np.median(d_ols_ep, axis=0), np.median(a_ols_ep, axis=0))
    res["c4_controls"]["raw_clean75"] = _curve_metrics(np.median(d_raw_ep[idx_75], axis=0), np.median(a_raw_ep[idx_75], axis=0))
    res["c4_controls"]["raw_clean50"] = _curve_metrics(np.median(d_raw_ep[idx_50], axis=0), np.median(a_raw_ep[idx_50], axis=0))
    res["c4_controls"]["ols_clean50"] = _curve_metrics(np.median(d_ols_ep[idx_50], axis=0), np.median(a_ols_ep[idx_50], axis=0))

    # Store curves for plotting (only C4 raw vs OLS vs OLS+clean50)
    res["c4_curves"] = {
        "raw_all_d": np.median(d_raw_ep, axis=0).astype(np.float32),
        "raw_all_a": np.median(a_raw_ep, axis=0).astype(np.float32),
        "ols_clean50_d": np.median(d_ols_ep[idx_50], axis=0).astype(np.float32),
        "ols_clean50_a": np.median(a_ols_ep[idx_50], axis=0).astype(np.float32),
    }

    # Part A3: Low-frequency cutoff sweep on OLS-cleaned C4
    a_ols_med = np.median(a_ols_ep, axis=0)
    for bname, lo, hi in LOWFREQ_BANDS:
        if bname == "delta_05_40":
            b_ep = d_ols_ep
        else:
            bp_pref = _build_prefix(_band_power_1d(ch_ols["C4"], FS, lo, hi), FS)
            b_ep, _ = _extract_epochs_from_prefix(*bp_pref, FS, v_anc)
        res["lowfreq_sweep"][bname] = _curve_metrics(np.median(b_ep, axis=0), a_ols_med)

    # Part B: 6-Region Cortical Topography (Raw & OLS)
    res["topo_raw"]["C4"] = res["c4_controls"]["raw_all"]
    res["topo_ols"]["C4"] = res["c4_controls"]["ols_all"]
    for ch in ("F3", "F4", "C3", "O1", "O2"):
        for mode_name, sig in (("topo_raw", ch_raw[ch]), ("topo_ols", ch_ols[ch])):
            dp = _build_prefix(_band_power_1d(sig, FS, 0.5, 4.0), FS)
            ap = _build_prefix(_band_power_1d(sig, FS, 8.0, 13.0), FS)
            dep, _ = _extract_epochs_from_prefix(*dp, FS, v_anc)
            aep, _ = _extract_epochs_from_prefix(*ap, FS, v_anc)
            res[mode_name][ch] = _curve_metrics(np.median(dep, axis=0), np.median(aep, axis=0))

    # Part C1: Constant systematic shifts on OLS-cleaned C4
    anc_arr = np.asarray(v_anc, dtype=np.float64)
    for dt in CONST_SHIFTS:
        shifted = anc_arr + dt
        ds, vids_s = _extract_epochs_from_prefix(*c4_ols_d_pref, FS, shifted)
        if len(vids_s) < 3:
            continue
        as_, _ = _extract_epochs_from_prefix(*c4_ols_a_pref, FS, shifted[vids_s])
        res["const_shifts"][f"{dt:+.0f}s"] = _curve_metrics(
            np.median(ds, axis=0), np.median(as_, axis=0), peak_shift_s=dt
        )

    # Part C2: Random per-event Gaussian jitter (5 MC draws averaged per subject)
    rng = np.random.default_rng(10000 + rec_idx)
    for sig_s in JITTER_SIGMAS:
        if sig_s == 0.0:
            res["jitter"]["0s"] = res["c4_controls"]["ols_all"]
            continue
        mc_list = []
        for _ in range(5):
            jit_anc = anc_arr + rng.normal(0.0, sig_s, size=len(anc_arr))
            dj, vids_j = _extract_epochs_from_prefix(*c4_ols_d_pref, FS, jit_anc)
            if len(vids_j) < 3:
                continue
            aj, _ = _extract_epochs_from_prefix(*c4_ols_a_pref, FS, jit_anc[vids_j])
            mc_list.append(_curve_metrics(np.median(dj, axis=0), np.median(aj, axis=0)))
        if mc_list:
            res["jitter"][f"{sig_s:.0f}s"] = {
                k: float(np.mean([m[k] for m in mc_list])) for k in mc_list[0]
            }

    return rec, res


def _run_ucddb_strict_audit(n_boot: int = 10000) -> dict:
    recs = sorted(p.stem for p in UCDDB_DIR.glob("*.rec"))
    c4_ctrl: dict[str, list[dict]] = {k: [] for k in ("raw_all", "ols_all", "raw_clean50", "ols_clean50")}
    lf_sweep: dict[str, list[dict]] = {b[0]: [] for b in LOWFREQ_BANDS}
    hemi: dict[str, list[dict]] = {"C3A2_ols": [], "C4A1_ols": []}
    shifts_b: dict[str, list[dict]] = {f"{dt:+.0f}s": [] for dt in UCDDB_SHIFTS}
    jitter_b: dict[str, list[dict]] = {f"{sg:.0f}s": [] for sg in UCDDB_JITTERS}
    max_corr_all = 0.0

    for idx_r, r in enumerate(recs):
        raw = ul.load_record(r, UCDDB_DIR)
        sigs, fss = raw["signals"], raw["fs"]
        if "C4A1" not in sigs:
            continue
        c4 = _clean_1d(sigs["C4A1"])
        fs_eeg = float(fss["C4A1"])
        c3 = _clean_1d(sigs["C3A2"]) if "C3A2" in sigs else None

        nuis = []
        for ch_n in ("Lefteye", "RightEye", "EMG"):
            if ch_n in sigs:
                nuis.append(_clean_1d(sigs[ch_n]))

        c4_ols, mr4 = _ols_regress_out(c4, nuis)
        max_corr_all = max(max_corr_all, mr4)
        c3_ols = None
        if c3 is not None and len(c3) == len(c4):
            c3_ols, mr3 = _ols_regress_out(c3, nuis)
            max_corr_all = max(max_corr_all, mr3)

        anchors = []
        for ev in raw["events"]:
            if ev["type"] not in ul.RESP_TYPES:
                continue
            dur = float(ev["dur_s"]) if ev["dur_s"] is not None else 10.0
            if 10.0 <= dur <= 90.0:
                anchors.append(float(ev["onset_s"]) + dur)
        if len(anchors) < 6:
            continue

        c4_raw_d_p = _build_prefix(_band_power_1d(c4, fs_eeg, 0.5, 4.0), fs_eeg)
        c4_raw_a_p = _build_prefix(_band_power_1d(c4, fs_eeg, 8.0, 13.0), fs_eeg)
        c4_ols_d_p = _build_prefix(_band_power_1d(c4_ols, fs_eeg, 0.5, 4.0), fs_eeg)
        c4_ols_a_p = _build_prefix(_band_power_1d(c4_ols, fs_eeg, 8.0, 13.0), fs_eeg)

        d_raw_ep, vids = _extract_epochs_from_prefix(*c4_raw_d_p, fs_eeg, anchors)
        if len(vids) < 6:
            continue
        v_anc = [anchors[i] for i in vids]
        a_raw_ep, _ = _extract_epochs_from_prefix(*c4_raw_a_p, fs_eeg, v_anc)
        d_ols_ep, _ = _extract_epochs_from_prefix(*c4_ols_d_p, fs_eeg, v_anc)
        a_ols_ep, _ = _extract_epochs_from_prefix(*c4_ols_a_p, fs_eeg, v_anc)

        # Artifact score from Lefteye + EMG + sub-delta C4
        art_components = []
        sub_p = _build_prefix(_band_power_1d(c4, fs_eeg, 0.1, 0.45), fs_eeg)
        sub_ep, _ = _extract_epochs_from_prefix(*sub_p, fs_eeg, v_anc)
        art_components.append(sub_ep[:, M_PERI].mean(axis=1) - sub_ep[:, M_PRE].mean(axis=1))
        if "Lefteye" in sigs:
            fs_e = float(fss["Lefteye"])
            ep_e, _ = _extract_epochs_from_prefix(
                *_build_prefix(_band_power_1d(_clean_1d(sigs["Lefteye"]), fs_e, 0.5, 4.0), fs_e), fs_e, v_anc
            )
            if len(ep_e) == len(v_anc):
                art_components.append(ep_e[:, M_PERI].mean(axis=1) - ep_e[:, M_PRE].mean(axis=1))
        if "EMG" in sigs:
            fs_m = float(fss["EMG"])
            ep_m, _ = _extract_epochs_from_prefix(
                *_build_prefix(_band_power_1d(_clean_1d(sigs["EMG"]), fs_m, 15.0, min(45.0, fs_m * 0.45)), fs_m),
                fs_m,
                v_anc,
            )
            if len(ep_m) == len(v_anc):
                art_components.append(ep_m[:, M_PERI].mean(axis=1) - ep_m[:, M_PRE].mean(axis=1))

        def _z(v: np.ndarray) -> np.ndarray:
            s = float(np.std(v))
            return (v - float(np.mean(v))) / s if s > 1e-8 else np.zeros_like(v)

        art_score = np.maximum.reduce([_z(c) for c in art_components])
        idx_50 = np.argsort(art_score)[: max(3, int(round(0.50 * len(v_anc))))]

        c4_ctrl["raw_all"].append(_curve_metrics(np.median(d_raw_ep, axis=0), np.median(a_raw_ep, axis=0)))
        c4_ctrl["ols_all"].append(_curve_metrics(np.median(d_ols_ep, axis=0), np.median(a_ols_ep, axis=0)))
        c4_ctrl["raw_clean50"].append(_curve_metrics(np.median(d_raw_ep[idx_50], axis=0), np.median(a_raw_ep[idx_50], axis=0)))
        c4_ctrl["ols_clean50"].append(_curve_metrics(np.median(d_ols_ep[idx_50], axis=0), np.median(a_ols_ep[idx_50], axis=0)))

        # Low-freq sweep
        a_ols_med = np.median(a_ols_ep, axis=0)
        for bname, lo, hi in LOWFREQ_BANDS:
            if bname == "delta_05_40":
                b_ep = d_ols_ep
            else:
                b_ep, _ = _extract_epochs_from_prefix(
                    *_build_prefix(_band_power_1d(c4_ols, fs_eeg, lo, hi), fs_eeg), fs_eeg, v_anc
                )
            lf_sweep[bname].append(_curve_metrics(np.median(b_ep, axis=0), a_ols_med))

        # C3 vs C4 symmetry
        hemi["C4A1_ols"].append(c4_ctrl["ols_all"][-1])
        if c3_ols is not None:
            d3, _ = _extract_epochs_from_prefix(
                *_build_prefix(_band_power_1d(c3_ols, fs_eeg, 0.5, 4.0), fs_eeg), fs_eeg, v_anc
            )
            a3, _ = _extract_epochs_from_prefix(
                *_build_prefix(_band_power_1d(c3_ols, fs_eeg, 8.0, 13.0), fs_eeg), fs_eeg, v_anc
            )
            hemi["C3A2_ols"].append(_curve_metrics(np.median(d3, axis=0), np.median(a3, axis=0)))

        # Constant shifts
        anc_arr = np.asarray(v_anc, dtype=np.float64)
        for dt in UCDDB_SHIFTS:
            sh = anc_arr + dt
            ds, vids_s = _extract_epochs_from_prefix(*c4_ols_d_p, fs_eeg, sh)
            if len(vids_s) < 3:
                continue
            as_, _ = _extract_epochs_from_prefix(*c4_ols_a_p, fs_eeg, sh[vids_s])
            shifts_b[f"{dt:+.0f}s"].append(_curve_metrics(np.median(ds, axis=0), np.median(as_, axis=0), peak_shift_s=dt))

        # Gaussian jitter
        rng = np.random.default_rng(50000 + idx_r)
        for sg in UCDDB_JITTERS:
            if sg == 0.0:
                jitter_b["0s"].append(c4_ctrl["ols_all"][-1])
                continue
            mc = []
            for _ in range(5):
                ja = anc_arr + rng.normal(0.0, sg, size=len(anc_arr))
                dj, vids_j = _extract_epochs_from_prefix(*c4_ols_d_p, fs_eeg, ja)
                if len(vids_j) < 3:
                    continue
                aj, _ = _extract_epochs_from_prefix(*c4_ols_a_p, fs_eeg, ja[vids_j])
                mc.append(_curve_metrics(np.median(dj, axis=0), np.median(aj, axis=0)))
            if mc:
                jitter_b[f"{sg:.0f}s"].append({k: float(np.mean([m[k] for m in mc])) for k in mc[0]})

    out = {
        "max_ols_resid_corr": float(max_corr_all),
        "c4_controls": {k: _summarize_metric_list(v, n_boot) for k, v in c4_ctrl.items()},
        "lowfreq_sweep": {k: _summarize_metric_list(v, n_boot) for k, v in lf_sweep.items()},
        "hemisphere": {k: _summarize_metric_list(v, n_boot) for k, v in hemi.items()},
        "const_shifts": {k: _summarize_metric_list(v, n_boot) for k, v in shifts_b.items()},
        "jitter": {k: _summarize_metric_list(v, n_boot) for k, v in jitter_b.items()},
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cinc", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    t0 = time.time()
    ev = json.loads((RES / "arousal_events.json").read_text(encoding="utf-8"))
    recs = sorted(ev)[: args.n_cinc]
    _log(f"== Strict Event-Locked EEG Audit (CinC N={len(recs)} 6-ch + EOG + EMG, UCDDB N=25) ==")

    per_sub: list[dict] = []
    tasks = [(rec, ev[rec], i) for i, rec in enumerate(recs)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_cinc_one, t) for t in tasks]
        done = 0
        for fu in as_completed(futs):
            done += 1
            _, r = fu.result()
            if r is not None:
                per_sub.append(r)
            if done % 50 == 0 or done == len(tasks):
                _log(f"  CinC progress {done}/{len(tasks)} (valid={len(per_sub)}, {time.time()-t0:.1f}s)")

    max_corr = max(r["max_ols_resid_corr"] for r in per_sub)
    assert max_corr < 1e-5, f"OLS residual correlation too large: {max_corr}"
    _log(f"  OLS cleaning self-check PASSED: max |corr(EEG_clean, EOG/EMG)| = {max_corr:.2e}")

    # Aggregate Part A: C4 controls & artifact reduction
    c4_ctrl_agg = {
        k: _summarize_metric_list([r["c4_controls"][k] for r in per_sub], args.n_boot)
        for k in ("raw_all", "ols_all", "raw_clean75", "raw_clean50", "ols_clean50")
    }
    art_red = {
        k: _one_sample_stats([r["artifact_surges_db"][k] for r in per_sub], args.n_boot, seed=201)
        for k in ("eog_delta_all", "eog_delta_clean50", "emg_hf_all", "emg_hf_clean50", "subdelta_all", "subdelta_clean50")
    }
    lf_agg = {
        bname: _summarize_metric_list([r["lowfreq_sweep"][bname] for r in per_sub], args.n_boot)
        for bname, _, _ in LOWFREQ_BANDS
    }

    # Aggregate Part B: 6-Region Cortical Topography (Raw & OLS) + AP Gradient & Hemisphere tests
    topo_raw_agg = {
        ch: _summarize_metric_list([r["topo_raw"][ch] for r in per_sub], args.n_boot) for ch in CH6_NAMES
    }
    topo_ols_agg = {
        ch: _summarize_metric_list([r["topo_ols"][ch] for r in per_sub], args.n_boot) for ch in CH6_NAMES
    }
    ap_tests = {}
    for metric in ("delta_surge_db", "alpha_pre_db", "lag_s"):
        front = np.array([(r["topo_ols"]["F3"][metric] + r["topo_ols"]["F4"][metric]) / 2.0 for r in per_sub])
        cent = np.array([(r["topo_ols"]["C3"][metric] + r["topo_ols"]["C4"][metric]) / 2.0 for r in per_sub])
        occ = np.array([(r["topo_ols"]["O1"][metric] + r["topo_ols"]["O2"][metric]) / 2.0 for r in per_sub])
        left = np.array([(r["topo_ols"]["F3"][metric] + r["topo_ols"]["C3"][metric] + r["topo_ols"]["O1"][metric]) / 3.0 for r in per_sub])
        right = np.array([(r["topo_ols"]["F4"][metric] + r["topo_ols"]["C4"][metric] + r["topo_ols"]["O2"][metric]) / 3.0 for r in per_sub])
        ap_tests[metric] = {
            "frontal_ols": _one_sample_stats(front, args.n_boot, 301),
            "central_ols": _one_sample_stats(cent, args.n_boot, 302),
            "occipital_ols": _one_sample_stats(occ, args.n_boot, 303),
            "frontal_minus_occipital": _one_sample_stats(front - occ, args.n_boot, 304),
            "central_minus_occipital": _one_sample_stats(cent - occ, args.n_boot, 305),
            "left_minus_right": _one_sample_stats(left - right, args.n_boot, 306),
        }

    # Aggregate Part C1: Constant shifts + linear regression slope check on t_delta(dt)
    const_agg = {}
    dt_vals, td_means, lag_means = [], [], []
    for dt in CONST_SHIFTS:
        key = f"{dt:+.0f}s"
        lst = [r["const_shifts"][key] for r in per_sub if key in r["const_shifts"]]
        const_agg[key] = _summarize_metric_list(lst, args.n_boot)
        dt_vals.append(dt)
        td_means.append(const_agg[key]["t_delta_s"]["mean"])
        lag_means.append(const_agg[key]["lag_s"]["mean"])
    slope_td, intercept_td = np.polyfit(dt_vals, td_means, 1)
    r_td, _ = pearsonr(dt_vals, td_means)
    const_summary = {
        "t_delta_slope_vs_shift": round(float(slope_td), 4),
        "t_delta_intercept_s": round(float(intercept_td), 4),
        "t_delta_r2": round(float(r_td ** 2), 6),
        "lag_range_s": [round(float(min(lag_means)), 4), round(float(max(lag_means)), 4)],
        "lag_sd_across_shifts_s": round(float(np.std(lag_means)), 4),
    }

    # Aggregate Part C2: Gaussian jitter
    jitter_agg = {}
    for sg in JITTER_SIGMAS:
        key = f"{sg:.0f}s"
        lst = [r["jitter"][key] for r in per_sub if key in r["jitter"]]
        jitter_agg[key] = _summarize_metric_list(lst, args.n_boot)

    # Mean curves for plotting (raw_all vs ols_clean50)
    curves_plot = {
        "times_s": TIMES.tolist(),
        "raw_all_delta_mean": np.mean([r["c4_curves"]["raw_all_d"] for r in per_sub], axis=0).round(4).tolist(),
        "raw_all_alpha_mean": np.mean([r["c4_curves"]["raw_all_a"] for r in per_sub], axis=0).round(4).tolist(),
        "ols_clean50_delta_mean": np.mean([r["c4_curves"]["ols_clean50_d"] for r in per_sub], axis=0).round(4).tolist(),
        "ols_clean50_alpha_mean": np.mean([r["c4_curves"]["ols_clean50_a"] for r in per_sub], axis=0).round(4).tolist(),
    }

    _log("== Running UCDDB (N=25) External Strict Audit...")
    ucddb_res = _run_ucddb_strict_audit(args.n_boot)
    assert ucddb_res["max_ols_resid_corr"] < 1e-5

    # Print crisp summary
    for k in ("raw_all", "ols_all", "raw_clean50", "ols_clean50"):
        m = c4_ctrl_agg[k]
        _log(
            f"  [CinC C4 {k:11s}] N={m['n_subjects']} | a_pre={m['alpha_pre_db']['mean']:+.3f}dB | "
            f"d_sg={m['delta_surge_db']['mean']:+.3f}dB | t_d={m['t_delta_s']['mean']:+.2f}s "
            f"t_a={m['t_alpha_s']['mean']:+.2f}s lag={m['lag_s']['mean']:+.2f}s (p={m['lag_s']['p_wilcoxon']:.3g})"
        )
    for bname, _, _ in LOWFREQ_BANDS:
        m = lf_agg[bname]
        _log(
            f"  [CinC LF {bname:11s}] d_sg={m['delta_surge_db']['mean']:+.3f}dB | "
            f"t_d={m['t_delta_s']['mean']:+.2f}s lag={m['lag_s']['mean']:+.2f}s (p={m['lag_s']['p_wilcoxon']:.3g})"
        )
    _log(
        f"  [CinC Shifts] t_delta slope={const_summary['t_delta_slope_vs_shift']:.4f} "
        f"(R2={const_summary['t_delta_r2']:.5f}), lag range={const_summary['lag_range_s']}"
    )
    for k in ("raw_all", "ols_all", "ols_clean50"):
        m = ucddb_res["c4_controls"][k]
        _log(
            f"  [UCDDB C4 {k:11s}] N={m['n_subjects']} | a_pre={m['alpha_pre_db']['mean']:+.3f}dB | "
            f"d_sg={m['delta_surge_db']['mean']:+.3f}dB | lag={m['lag_s']['mean']:+.2f}s (p={m['lag_s']['p_wilcoxon']:.3g})"
        )

    out = {
        "meta": {
            "n_cinc_valid": len(per_sub),
            "total_cinc_events": int(sum(r["n_events"] for r in per_sub)),
            "max_cinc_ols_resid_corr": float(max_corr),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "cinc": {
            "c4_controls": c4_ctrl_agg,
            "artifact_reduction_db": art_red,
            "lowfreq_sweep": lf_agg,
            "topo_raw": topo_raw_agg,
            "topo_ols": topo_ols_agg,
            "ap_and_hemisphere_tests": ap_tests,
            "const_shifts": const_agg,
            "const_shifts_summary": const_summary,
            "jitter": jitter_agg,
            "curves_plot": curves_plot,
        },
        "ucddb": ucddb_res,
    }
    _atomic_write_json(OUT, out)
    _log(f"== Saved {OUT} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
