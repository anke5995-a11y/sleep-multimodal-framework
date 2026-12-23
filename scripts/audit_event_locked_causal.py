#!/usr/bin/env python3
"""Event-Locked Respiratory Termination Analysis and External Clinical Validation.

Performs continuous full-night event-locked spectral analysis with causal
filtering, cortical topography controls, and UCDDB external replication:
  1. Continuous full-night 1D filtering & Hilbert/envelope (eliminating 30-s epoch boundary artifacts);
  2. Exact 1.0-second sample-centered bins around anchor t = -60, -59, ..., 0, ..., +60 s
     (each bin k averages [anchor + k - 0.5, anchor + k + 0.5) s -> zero left-edge shift);
  3. Exact pre-event baseline [-180, -90] s relative to event offset anchor;
  4. Strict causal filter sensitivity check (sosfilt squared-power causal 1 s window vs zero-phase sosfiltfilt)
     to confirm delta onset/peak is not an artifact of backward filter ringing;
  5. Topography & artifact control on Challenge 2018 (F3 frontal vs C4 central vs O2 occipital delta,
     plus EOG delta and C4 sub-delta 0.1-0.45 Hz drift);
  6. External clinical replication on UCDDB (n=25, standard R&K/AASM respiratory scoring without arousal
     conditioning), reporting all_resp, subtypes, and arousal-stratified (alpha-surge > 1 dB vs <= 1 dB).

Output: results/event_locked_v2_rigor.json (atomic write).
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
from scipy.signal import butter, hilbert, sosfilt, sosfiltfilt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
import ucddb_loader as ul  # noqa: E402

H5_DIR = ROOT / "data" / "processed" / "tri_epoch" / "official"
MULTI_DIR = ROOT / "data" / "processed" / "multi_npy"
UCDDB_DIR = ROOT / "data" / "raw" / "ucddb"
RES = ROOT / "results"
OUT = RES / "event_locked_v2_rigor.json"

FS = 128.0
HALF_WIN_S = 60  # integer centers -60 .. +60 s -> 121 bins
TIMES = np.arange(-HALF_WIN_S, HALF_WIN_S + 1, dtype=np.float64)  # length 121
N_BINS = len(TIMES)
EVENT_TYPES = ("all_resp", "obstructive", "central", "hypopnea", "mixed")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clean_1d(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y


def _band_power_1d(x: np.ndarray, fs: float, lo: float, hi: float, causal: bool = False,
                   is_env: bool = False, order: int = 3) -> np.ndarray:
    """Continuous 1D bandpass -> instantaneous power (or amplitude envelope if is_env)."""
    sos = butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band", output="sos")
    if causal:
        y = sosfilt(sos, x)
        return np.abs(y) if is_env else (y * y)
    y = sosfiltfilt(sos, x)
    # Use analytic amplitude via Hilbert on continuous 1D signal (fast FFT via next-pow2 padded or direct)
    # Note: for exact comparability across long 1D nights (~3.5M samples), FFT Hilbert on 1D is O(N log N) ~0.15s
    if is_env:
        # Next fast length for scipy.fft to avoid prime-length slowdown
        from scipy.fft import next_fast_len
        n = len(y)
        nf = next_fast_len(n)
        env = np.abs(hilbert(y, N=nf)[:n])
        return env
    from scipy.fft import next_fast_len
    n = len(y)
    nf = next_fast_len(n)
    env = np.abs(hilbert(y, N=nf)[:n])
    return env * env


def _to_1hz_centered(sig_1d: np.ndarray, fs: float, anchors: list[float],
                     causal_window: bool = False) -> tuple[np.ndarray, list[int]]:
    """Extract exact sample-centered 1 s binned arrays around each anchor.

    For each anchor t0 (seconds):
      - baseline: [t0 - 180, t0 - 90) s
      - bin k (k in -60..+60):
          if not causal_window: [t0 + k - 0.5, t0 + k + 0.5) s  (exact center = k)
          if causal_window:     [t0 + k - 1.0, t0 + k) s        (purely causal trailing 1 s)
    Returns (array of shape (n_valid, 121) in dB, valid_indices).
    """
    n = len(sig_1d)
    # Prefix sum for O(1) exact arbitrary-interval mean!
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(sig_1d, out=cs[1:])

    # Also build 1-second downsampled signal for fast median baseline over 90 1-s bins
    fs_i = int(round(fs))
    n_sec = n // fs_i
    sec_1hz = (cs[fs_i : (n_sec + 1) * fs_i : fs_i] - cs[0 : n_sec * fs_i : fs_i]) / fs_i

    half = int(round(0.5 * fs))
    full = int(round(1.0 * fs))
    offsets = np.arange(-HALF_WIN_S, HALF_WIN_S + 1, dtype=np.int64) * fs_i

    out = []
    valid_ids = []
    for idx_a, t0 in enumerate(anchors):
        c0 = int(round(t0 * fs))
        b_start = int(round((t0 - 180.0)))
        b_end = int(round((t0 - 90.0)))
        if b_start < 0 or b_end > n_sec:
            continue
        if causal_window:
            s_lo = c0 + offsets - full
            s_hi = c0 + offsets
        else:
            s_lo = c0 + offsets - half
            s_hi = c0 + offsets + half
        if s_lo[0] < 0 or s_hi[-1] > n:
            continue
        seg = (cs[s_hi] - cs[s_lo]) / (s_hi - s_lo)
        ref = float(np.median(sec_1hz[b_start:b_end])) + 1e-12
        db = np.clip(10.0 * np.log10((seg + 1e-12) / ref), -12.0, 12.0)
        out.append(db)
        valid_ids.append(idx_a)

    if not out:
        return np.zeros((0, N_BINS), dtype=np.float32), []
    return np.asarray(out, dtype=np.float32), valid_ids


def _process_cinc_one(args: tuple[str, dict, bool]) -> tuple[str, dict | None]:
    rec, ev_rec, do_topo = args
    p = H5_DIR / f"{rec}.h5"
    if not p.exists():
        return rec, None
    try:
        with h5py.File(p, "r") as f:
            eeg = _clean_1d(f["eeg"][:])
            resp = _clean_1d(f["resp"][:])
    except Exception:
        return rec, None

    # Gather anchors by subtype
    anchors_by_type: dict[str, list[float]] = {k: [] for k in EVENT_TYPES}
    for k, v in ev_rec["events"].items():
        if not k.startswith("resp_"):
            continue
        sub = ("obstructive" if "obstructive" in k else
               "central" if "central" in k else
               "mixed" if "mixed" in k else "hypopnea")
        for a0, b0 in v:
            if 10.0 <= b0 - a0 <= 90.0:
                anchors_by_type[sub].append(float(b0))
                anchors_by_type["all_resp"].append(float(b0))

    if not anchors_by_type["all_resp"]:
        return rec, None

    # Continuous zero-phase 1D signals
    d_zp = _band_power_1d(eeg, FS, 0.5, 4.0, causal=False, is_env=False)
    a_zp = _band_power_1d(eeg, FS, 8.0, 13.0, causal=False, is_env=False)
    r_zp = _band_power_1d(resp, FS, 0.1, 0.4, causal=False, is_env=True)

    # Strict causal check on all_resp only (zero look-ahead)
    d_cau = _band_power_1d(eeg, FS, 0.5, 4.0, causal=True, is_env=False)
    a_cau = _band_power_1d(eeg, FS, 8.0, 13.0, causal=True, is_env=False)

    res: dict = {"zp": {}, "causal": None, "topo": None}
    for k in EVENT_TYPES:
        anc = anchors_by_type[k]
        if not anc:
            continue
        dd, vid = _to_1hz_centered(d_zp, FS, anc, causal_window=False)
        if len(vid) == 0:
            continue
        aa, _ = _to_1hz_centered(a_zp, FS, [anc[i] for i in vid], causal_window=False)
        rr, _ = _to_1hz_centered(r_zp, FS, [anc[i] for i in vid], causal_window=False)
        med = np.stack([np.median(dd, axis=0), np.median(aa, axis=0), np.median(rr, axis=0)], axis=0)
        res["zp"][k] = {"n_ev": int(len(vid)), "median": med.astype(np.float32)}

    # Causal all_resp
    anc_all = anchors_by_type["all_resp"]
    ddc, vidc = _to_1hz_centered(d_cau, FS, anc_all, causal_window=True)
    if len(vidc) >= 3:
        aac, _ = _to_1hz_centered(a_cau, FS, [anc_all[i] for i in vidc], causal_window=True)
        res["causal"] = {
            "n_ev": int(len(vidc)),
            "median": np.stack([np.median(ddc, axis=0), np.median(aac, axis=0)], axis=0).astype(np.float32),
        }

    # Topography + EOG + sub-delta control (F3=0, O2=4, EOG=5 in multi_npy; plus C4 sub-delta 0.1-0.45 Hz)
    mp = MULTI_DIR / f"{rec}.npy"
    if do_topo and mp.exists() and len(anc_all) >= 3:
        arr = np.load(mp, mmap_mode="r")  # (n_ep, 7, 3840)
        f3 = _clean_1d(arr[:, 0, :])
        o2 = _clean_1d(arr[:, 4, :])
        eog = _clean_1d(arr[:, 5, :])

        d_f3 = _band_power_1d(f3, FS, 0.5, 4.0, causal=False, is_env=False)
        d_o2 = _band_power_1d(o2, FS, 0.5, 4.0, causal=False, is_env=False)
        d_eog = _band_power_1d(eog, FS, 0.5, 4.0, causal=False, is_env=False)
        sub_c4 = _band_power_1d(eeg, FS, 0.1, 0.45, causal=False, is_env=False)

        c4_s, vidt = _to_1hz_centered(d_zp, FS, anc_all, causal_window=False)
        if len(vidt) >= 3:
            v_anc = [anc_all[i] for i in vidt]
            f3_s, _ = _to_1hz_centered(d_f3, FS, v_anc, causal_window=False)
            o2_s, _ = _to_1hz_centered(d_o2, FS, v_anc, causal_window=False)
            eog_s, _ = _to_1hz_centered(d_eog, FS, v_anc, causal_window=False)
            sub_s, _ = _to_1hz_centered(sub_c4, FS, v_anc, causal_window=False)
            # Store subject-median curves (5, 121): [F3_d, C4_d, O2_d, EOG_d, C4_subd]
            res["topo"] = {
                "n_ev": int(len(vidt)),
                "median": np.stack([
                    np.median(f3_s, axis=0),
                    np.median(c4_s, axis=0),
                    np.median(o2_s, axis=0),
                    np.median(eog_s, axis=0),
                    np.median(sub_s, axis=0),
                ], axis=0).astype(np.float32),
            }

    return rec, res


def _one_sample_stats(vals: np.ndarray, n_boot: int = 10000, seed: int = 1) -> dict:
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
        p_wilc = float(wilcoxon(v, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p_wilc = None
    return {
        "n_subjects": int(n),
        "mean": round(obs, 4),
        "sd": round(sd, 4),
        "cohen_d": round(obs / sd, 4) if sd > 1e-12 else None,
        "mean_ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
        "median": round(float(np.median(v)), 4),
        "p_wilcoxon": p_wilc,
    }


def _summarize_curves(subj_curves: list[np.ndarray], n_evs: list[int], n_boot: int = 10000) -> dict:
    S = np.stack(subj_curves, axis=0).astype(np.float64)  # (N, C, 121), C=3 or 2
    n_subj, n_ch, _ = S.shape
    rng = np.random.default_rng(1)
    idx = rng.integers(0, n_subj, size=(n_boot, n_subj))
    grand_mean = S.mean(axis=0)
    ci_lo = np.zeros_like(grand_mean)
    ci_hi = np.zeros_like(grand_mean)
    for c in range(n_ch):
        bm = S[:, c, :][idx].mean(axis=1)
        ci_lo[c] = np.percentile(bm, 2.5, axis=0)
        ci_hi[c] = np.percentile(bm, 97.5, axis=0)

    m_pre = (TIMES >= -20.0) & (TIMES <= -4.0)
    m_peri = (TIMES >= -2.0) & (TIMES <= 4.0)
    m_peak_ctx = (TIMES >= -12.0) & (TIMES <= 12.0)
    m_resp_nad = (TIMES >= -20.0) & (TIMES <= 2.0)
    m_resp_ovr = (TIMES >= 0.0) & (TIMES <= 20.0)

    t_ctx = TIMES[m_peak_ctx]
    t_nad = TIMES[m_resp_nad]
    t_ovr = TIMES[m_resp_ovr]

    alpha_during = S[:, 1, m_pre].mean(axis=1)
    delta_during = S[:, 0, m_pre].mean(axis=1)
    delta_surge = S[:, 0, m_peri].mean(axis=1) - S[:, 0, m_pre].mean(axis=1)
    alpha_surge = S[:, 1, m_peri].mean(axis=1) - S[:, 1, m_pre].mean(axis=1)

    t_peak_delta = t_ctx[np.argmax(S[:, 0, :][:, m_peak_ctx], axis=1)]
    t_peak_alpha = t_ctx[np.argmax(S[:, 1, :][:, m_peak_ctx], axis=1)]

    tests = {
        "alpha_during_apnea_db": _one_sample_stats(alpha_during, n_boot, 11),
        "delta_during_apnea_db": _one_sample_stats(delta_during, n_boot, 12),
        "delta_surge_peri_minus_pre_db": _one_sample_stats(delta_surge, n_boot, 14),
        "alpha_surge_peri_minus_pre_db": _one_sample_stats(alpha_surge, n_boot, 15),
        "t_peak_delta_s": _one_sample_stats(t_peak_delta, n_boot, 16),
        "t_peak_alpha_s": _one_sample_stats(t_peak_alpha, n_boot, 17),
        "diff_t_alpha_minus_t_delta_s": _one_sample_stats(t_peak_alpha - t_peak_delta, n_boot, 21),
    }

    gt = {
        "delta_peak_s": float(t_ctx[int(np.argmax(grand_mean[0, m_peak_ctx]))]),
        "delta_peak_db": round(float(np.max(grand_mean[0, m_peak_ctx])), 3),
        "alpha_peak_s": float(t_ctx[int(np.argmax(grand_mean[1, m_peak_ctx]))]),
        "alpha_peak_db": round(float(np.max(grand_mean[1, m_peak_ctx])), 3),
    }
    if n_ch >= 3:
        t_nadir_resp = t_nad[np.argmin(S[:, 2, :][:, m_resp_nad], axis=1)]
        t_over_resp = t_ovr[np.argmax(S[:, 2, :][:, m_resp_ovr], axis=1)]
        tests["t_nadir_resp_s"] = _one_sample_stats(t_nadir_resp, n_boot, 18)
        tests["t_overshoot_resp_s"] = _one_sample_stats(t_over_resp, n_boot, 19)
        gt["resp_nadir_s"] = float(t_nad[int(np.argmin(grand_mean[2, m_resp_nad]))])
        gt["resp_nadir_db"] = round(float(np.min(grand_mean[2, m_resp_nad])), 3)
        gt["resp_overshoot_s"] = float(t_ovr[int(np.argmax(grand_mean[2, m_resp_ovr]))])
        gt["resp_overshoot_db"] = round(float(np.max(grand_mean[2, m_resp_ovr])), 3)

    return {
        "n_subjects": int(n_subj),
        "total_events": int(sum(n_evs)),
        "events_per_subject_median": float(np.median(n_evs)),
        "grand_timing": gt,
        "grand_mean": np.round(grand_mean, 4).tolist(),
        "ci95_lo": np.round(ci_lo, 4).tolist(),
        "ci95_hi": np.round(ci_hi, 4).tolist(),
        "subject_tests": tests,
    }


def run_ucddb_replication(n_boot: int = 10000) -> dict:
    """External clinical event-locked replication on UCDDB (n=25, standard R&K/AASM)."""
    rec_ids = sorted(p.stem for p in UCDDB_DIR.glob("ucddb*.rec"))
    _log(f"== Starting UCDDB external event-locked replication: n_records={len(rec_ids)}")

    buckets_all: dict[str, list[tuple[np.ndarray, int]]] = {
        k: [] for k in ("all_resp", "obstructive", "central", "hypopnea", "arousal_pos", "arousal_neg")
    }
    eog_surges_subj: list[tuple[float, float]] = []  # (c4_delta_surge, eog_delta_surge)

    m_pre = (TIMES >= -20.0) & (TIMES <= -4.0)
    m_peri = (TIMES >= -2.0) & (TIMES <= 4.0)
    m_post_a = (TIMES >= 0.0) & (TIMES <= 8.0)

    for rec_id in rec_ids:
        raw = ul.load_record(rec_id, UCDDB_DIR)
        sigs, fss = raw["signals"], raw["fs"]
        eeg = _clean_1d(sigs["C4A1"])
        fs_eeg = float(fss["C4A1"])
        flow = _clean_1d(sigs["Flow"])
        fs_flow = float(fss["Flow"])
        eog = _clean_1d(sigs["Lefteye"]) if "Lefteye" in sigs else None
        fs_eog = float(fss.get("Lefteye", 64.0))

        d_zp = _band_power_1d(eeg, fs_eeg, 0.5, 4.0, causal=False, is_env=False)
        a_zp = _band_power_1d(eeg, fs_eeg, 8.0, 13.0, causal=False, is_env=False)
        r_zp = _band_power_1d(flow, fs_flow, 0.1, 0.4, causal=False, is_env=True)
        eog_d = _band_power_1d(eog, fs_eog, 0.5, 4.0, causal=False, is_env=False) if eog is not None else None

        anc_by: dict[str, list[float]] = {"all_resp": [], "obstructive": [], "central": [], "hypopnea": []}
        for ev in raw["events"]:
            et = ev["type"]
            if et not in ul.RESP_TYPES:
                continue
            dur = float(ev["dur_s"]) if ev["dur_s"] is not None else 10.0
            if not (10.0 <= dur <= 90.0):
                continue
            offset_s = float(ev["onset_s"]) + dur
            anc_by["all_resp"].append(offset_s)
            if et == "APNEA-O":
                anc_by["obstructive"].append(offset_s)
            elif et == "APNEA-C":
                anc_by["central"].append(offset_s)
            elif et.startswith("HYP-"):
                anc_by["hypopnea"].append(offset_s)

        for k in ("all_resp", "obstructive", "central", "hypopnea"):
            anc = anc_by[k]
            if len(anc) < 3:
                continue
            dd, vid = _to_1hz_centered(d_zp, fs_eeg, anc, causal_window=False)
            if len(vid) < 3:
                continue
            v_anc = [anc[i] for i in vid]
            aa, vid_a = _to_1hz_centered(a_zp, fs_eeg, v_anc, causal_window=False)
            rr, vid_r = _to_1hz_centered(r_zp, fs_flow, v_anc, causal_window=False)
            # Align common valid indices across fs_eeg and fs_flow
            common = sorted(set(vid_a) & set(vid_r))
            if len(common) < 3:
                continue
            map_a = {j: i for i, j in enumerate(vid_a)}
            map_r = {j: i for i, j in enumerate(vid_r)}
            dd_c = dd[common]
            aa_c = aa[[map_a[j] for j in common]]
            rr_c = rr[[map_r[j] for j in common]]
            med = np.stack([np.median(dd_c, axis=0), np.median(aa_c, axis=0), np.median(rr_c, axis=0)], axis=0)
            buckets_all[k].append((med.astype(np.float32), len(common)))

            if k == "all_resp":
                # Stratify events by presence of cortical alpha surge ([0,+8] - [-20,-4] > +1.0 dB)
                ev_a_surge = aa_c[:, m_post_a].mean(axis=1) - aa_c[:, m_pre].mean(axis=1)
                pos = ev_a_surge > 1.0
                neg = ~pos
                if pos.sum() >= 3:
                    mp = np.stack([np.median(dd_c[pos], axis=0), np.median(aa_c[pos], axis=0), np.median(rr_c[pos], axis=0)], axis=0)
                    buckets_all["arousal_pos"].append((mp.astype(np.float32), int(pos.sum())))
                if neg.sum() >= 3:
                    mn = np.stack([np.median(dd_c[neg], axis=0), np.median(aa_c[neg], axis=0), np.median(rr_c[neg], axis=0)], axis=0)
                    buckets_all["arousal_neg"].append((mn.astype(np.float32), int(neg.sum())))
                if eog_d is not None:
                    eo, vid_e = _to_1hz_centered(eog_d, fs_eog, [v_anc[j] for j in common], causal_window=False)
                    if len(vid_e) >= 3:
                        c4_sg = float(np.median(dd_c, axis=0)[m_peri].mean() - np.median(dd_c, axis=0)[m_pre].mean())
                        eo_sg = float(np.median(eo, axis=0)[m_peri].mean() - np.median(eo, axis=0)[m_pre].mean())
                        eog_surges_subj.append((c4_sg, eo_sg))

    out: dict = {"types_min3": {}}
    for k, lst in buckets_all.items():
        if len(lst) >= 5:
            curves, nevs = zip(*lst)
            s = _summarize_curves(list(curves), list(nevs), n_boot)
            out["types_min3"][k] = s
            st = s["subject_tests"]
            _log(
                f"  [UCDDB] {k:11s} N={s['n_subjects']:2d} ev={s['total_events']:4d} | "
                f"α_pre={st['alpha_during_apnea_db']['mean']:+.3f}dB (p={st['alpha_during_apnea_db']['p_wilcoxon']:.3g}) | "
                f"δ_sg={st['delta_surge_peri_minus_pre_db']['mean']:+.2f} α_sg={st['alpha_surge_peri_minus_pre_db']['mean']:+.2f} | "
                f"t_δ={st['t_peak_delta_s']['mean']:+.2f}s t_α={st['t_peak_alpha_s']['mean']:+.2f}s "
                f"lag={st['diff_t_alpha_minus_t_delta_s']['mean']:+.2f}s (p={st['diff_t_alpha_minus_t_delta_s']['p_wilcoxon']:.3g})"
            )
    if len(eog_surges_subj) >= 5:
        arr = np.asarray(eog_surges_subj)
        out["eog_control"] = {
            "c4_delta_surge_db": _one_sample_stats(arr[:, 0], n_boot, 31),
            "eog_delta_surge_db": _one_sample_stats(arr[:, 1], n_boot, 32),
            "c4_minus_eog_db": _one_sample_stats(arr[:, 0] - arr[:, 1], n_boot, 33),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-records", type=int, default=400)
    ap.add_argument("--n-topo", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    t0 = time.time()
    ev = json.loads((RES / "arousal_events.json").read_text(encoding="utf-8"))
    recs = sorted(ev)[: args.n_records]
    _log(f"== Event-locked spectral analysis (1s centered bins + continuous filtering + [-180,-90]s baseline + causal + topography + UCDDB) n={len(recs)}")

    per_zp: dict[str, list[tuple[np.ndarray, int]]] = {k: [] for k in EVENT_TYPES}
    causal_list: list[tuple[np.ndarray, int]] = []
    topo_list: list[tuple[np.ndarray, int]] = []

    tasks = [(rec, ev[rec], i < args.n_topo) for i, rec in enumerate(recs)]
    used = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_cinc_one, task) for task in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            _rec, res = fut.result()
            if res is None:
                continue
            used += 1
            for k, v in res["zp"].items():
                if v["n_ev"] >= 3:
                    per_zp[k].append((v["median"], v["n_ev"]))
            if res["causal"] is not None:
                causal_list.append((res["causal"]["median"], res["causal"]["n_ev"]))
            if res["topo"] is not None:
                topo_list.append((res["topo"]["median"], res["topo"]["n_ev"]))
            if i % 100 == 0 or i == len(recs):
                _log(f"   CinC progress {i}/{len(recs)} (used={used}, {time.time()-t0:.1f}s)")

    cinc_out: dict = {"zero_phase": {}, "causal_check": None, "topography_eog": None}
    for k in EVENT_TYPES:
        if len(per_zp[k]) >= 10:
            curves, nevs = zip(*per_zp[k])
            s = _summarize_curves(list(curves), list(nevs), args.n_boot)
            cinc_out["zero_phase"][k] = s
            st = s["subject_tests"]
            gt = s["grand_timing"]
            _log(
                f"  [CinC 1s-ZP] {k:11s} N={s['n_subjects']:3d} ev={s['total_events']:5d} | "
                f"grand δ={gt['delta_peak_s']:+.0f}s α={gt['alpha_peak_s']:+.0f}s nad={gt['resp_nadir_s']:+.0f}s ovr={gt['resp_overshoot_s']:+.0f}s | "
                f"α_pre={st['alpha_during_apnea_db']['mean']:+.3f} (p={st['alpha_during_apnea_db']['p_wilcoxon']:.2e}) | "
                f"t_δ={st['t_peak_delta_s']['mean']:+.2f}s t_α={st['t_peak_alpha_s']['mean']:+.2f}s "
                f"lag={st['diff_t_alpha_minus_t_delta_s']['mean']:+.2f}s (p={st['diff_t_alpha_minus_t_delta_s']['p_wilcoxon']:.2e})"
            )

    if len(causal_list) >= 10:
        curves, nevs = zip(*causal_list)
        sc = _summarize_curves(list(curves), list(nevs), args.n_boot)
        cinc_out["causal_check"] = sc
        st = sc["subject_tests"]
        _log(
            f"  [CinC CAUSAL] all_resp    N={sc['n_subjects']:3d} | "
            f"α_pre={st['alpha_during_apnea_db']['mean']:+.3f}dB | "
            f"t_δ={st['t_peak_delta_s']['mean']:+.2f}s [{st['t_peak_delta_s']['mean_ci95'][0]:+.2f},{st['t_peak_delta_s']['mean_ci95'][1]:+.2f}] | "
            f"t_α={st['t_peak_alpha_s']['mean']:+.2f}s | "
            f"lag={st['diff_t_alpha_minus_t_delta_s']['mean']:+.2f}s (p={st['diff_t_alpha_minus_t_delta_s']['p_wilcoxon']:.2e})"
        )

    if len(topo_list) >= 10:
        curves, nevs = zip(*topo_list)
        T = np.stack(curves, axis=0).astype(np.float64)  # (N, 5, 121): [F3, C4, O2, EOG, C4_sub]
        m_pre = (TIMES >= -20.0) & (TIMES <= -4.0)
        m_peri = (TIMES >= -2.0) & (TIMES <= 4.0)
        surges = T[:, :, m_peri].mean(axis=2) - T[:, :, m_pre].mean(axis=2)  # (N, 5)
        names = ["F3_delta", "C4_delta", "O2_delta", "EOG_delta", "C4_subdelta"]
        topo_res = {
            "n_subjects": int(T.shape[0]),
            "total_events": int(sum(nevs)),
            "surges_db": {names[j]: _one_sample_stats(surges[:, j], args.n_boot, 40 + j) for j in range(5)},
            "contrasts_db": {
                "F3_minus_O2": _one_sample_stats(surges[:, 0] - surges[:, 2], args.n_boot, 50),
                "C4_minus_O2": _one_sample_stats(surges[:, 1] - surges[:, 2], args.n_boot, 51),
                "F3_minus_EOG": _one_sample_stats(surges[:, 0] - surges[:, 3], args.n_boot, 52),
                "C4_minus_EOG": _one_sample_stats(surges[:, 1] - surges[:, 3], args.n_boot, 53),
                "C4_delta_minus_subdelta": _one_sample_stats(surges[:, 1] - surges[:, 4], args.n_boot, 54),
            },
        }
        cinc_out["topography_eog"] = topo_res
        _log(
            f"  [CinC TOPO] N={T.shape[0]} | surges(dB): "
            + " ".join(f"{nm}={topo_res['surges_db'][nm]['mean']:+.2f}" for nm in names)
        )
        for ck, cv in topo_res["contrasts_db"].items():
            _log(f"    contrast {ck:24s}: {cv['mean']:+.3f} dB (d={cv['cohen_d']}, p={cv['p_wilcoxon']:.2e})")

    ucddb_out = run_ucddb_replication(args.n_boot)

    out = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution_s": 1.0,
            "times_s": TIMES.tolist(),
            "bin_def": "exact sample-centered [t-0.5, t+0.5) s (causal: trailing [t-1.0, t) s)",
            "baseline_s": [-180.0, -90.0],
            "filtering": "continuous full-night 1D bandpass + Hilbert (plus strict causal sosfilt check)",
            "n_boot": args.n_boot,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "cinc": cinc_out,
        "ucddb": ucddb_out,
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Done -> {OUT} ({out['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
