#!/usr/bin/env python3
"""External validation on UCDDB (25 records with standard R&K/AASM respiratory event annotations).

Performs two-part external validation on the St. Vincent's / UCDDB clinical OSA cohort
(25 subjects, AHI_TST 2.2-94.8):

  Part A (Zero-shot cross-cohort transfer of 128 Hz sequence event detectors):
    Applies Challenge 2018 checkpoints (`results/event_e3/*/best.pt`) directly to UCDDB
    (record-wise z-score, 8 Hz respiratory channels upsampled to 128 Hz via resample_poly,
    zero fine-tuning, fixed validation thresholds) and evaluates:
    - Epoch-level respiratory event detection (APNEA-O/C/M + HYP-O/C/M, overlap >= 15 s
      primary, plus > 0 s sensitivity check);
    - Parameter-free bottom-up probability integration across onset windows (10/30/90 min / full,
      plus all_epochs and sleep_only) and 10-min stage-pure blocks (W / Light / N3 / REM)
      against clinical AHI_TST, AHI_TRT, and independent SpO2 desaturation burden.

  Part B (1 Hz sensor ladder and univariate DFA vs coupling attribution replication):
    Extracts matched 1 Hz features on all 25 UCDDB records and evaluates under leak-free
    repeated stratified 5-fold cross-validation (true 25-fold LOSO is in
    `audit_cross_dataset_loso.py`):
    - Sensor ladder across EEG_C4, ECG, CHEST, ABD, AIRFLOW, SaO2, and Full_PSG subsets;
    - Attribution comparing univariate (with/without DFA) vs real and shift-surrogate coupling;
    - Zero-fit single-feature Spearman correlations, scale-invariant zero-shot CinC->UCDDB
      transfer, and surrogate self-checks.

Output: results/osa_e4_ucddb.json (atomic write)
Usage:
    python scripts/eval_ucddb_zero_shot.py
    python scripts/eval_ucddb_zero_shot.py --smoke 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import scipy.signal as ss
import torch
from scipy.ndimage import median_filter
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "scripts"))

import ucddb_loader as ul  # noqa: E402
import eval_overnight_ahi_coupling as e2mod  # noqa: E402
from train_event_detector import (  # noqa: E402
    BLOCK_EP,
    BLOCK_MIN_KEPT,
    EPOCH_N,
    EventNet,
    PURITY_CUT,
    SLEEP_STAGES,
    _atomic_json,
    _safe_auprc,
    _safe_auroc,
    _safe_spearman,
)

UCDDB_DIR = ROOT / "data" / "raw" / "ucddb"
E3_DIR = ROOT / "results" / "event_e3"
E2_CACHE = ROOT / "results" / "_cache" / "e2_sensor_coupling_994.npz"
OUT_PATH = ROOT / "results" / "osa_e4_ucddb.json"

STAGE_MAP = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "U": -1}
WIN_NAMES = ("10min", "30min", "90min", "full")
WIN_MIN_MAP = {"10min": 10, "30min": 30, "90min": 90, "full": None}
ALPHAS_LOSO = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def zscore_clip(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m, s = float(np.nanmean(x)), float(np.nanstd(x))
    y = (x - m) / s if s > 0 else (x - m)
    return np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)


def resample_to_128(x: np.ndarray, fs_in: float) -> np.ndarray:
    fs_int = int(round(fs_in))
    if fs_int == 128:
        return np.asarray(x, dtype=np.float64)
    if fs_int == 8:
        return ss.resample_poly(np.asarray(x, dtype=np.float64), 16, 1)
    if fs_int == 64:
        return ss.resample_poly(np.asarray(x, dtype=np.float64), 2, 1)
    g = int(np.gcd(128, fs_int))
    return ss.resample_poly(np.asarray(x, dtype=np.float64), 128 // g, fs_int // g)


def build_ucddb_event_masks(events: list[dict], n_ep: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (mask_ge15s, mask_any_gt0, n_resp_events) for 30 s epochs."""
    y15 = np.zeros(n_ep, dtype=np.int8)
    y_any = np.zeros(n_ep, dtype=np.int8)
    n_ev = 0
    for ev in events:
        if ev["type"] not in ul.RESP_TYPES:
            continue
        t0 = float(ev["onset_s"])
        dur = float(ev["dur_s"]) if ev["dur_s"] is not None else 10.0
        t1 = t0 + max(dur, 1.0)
        if t0 >= n_ep * 30.0:
            continue
        n_ev += 1
        e0 = max(int(np.floor(t0 / 30.0)), 0)
        e1 = min(int(np.ceil(t1 / 30.0)), n_ep)
        for e in range(e0, e1):
            ov = min(t1, (e + 1) * 30.0) - max(t0, e * 30.0)
            if ov > 0.0:
                y_any[e] = 1
            if ov >= 15.0:
                y15[e] = 1
    return y15, y_any, n_ev


# ---------------------------------------------------------------- 1 Hz feature extraction (UCDDB sampling rates)
def _sec_rfft_bandpower_fs(x: np.ndarray, fs: float, bands: dict) -> dict:
    ns = int(round(fs))
    n_sec = x.shape[0] // ns
    if n_sec == 0:
        return {k: np.zeros(0) for k in bands}
    y = x[: n_sec * ns].astype(np.float64).reshape(n_sec, ns)
    w = np.hanning(ns)
    X = np.fft.rfft(y * w, axis=1)
    Pw = X.real ** 2 + X.imag ** 2
    f = np.fft.rfftfreq(ns, d=1.0 / fs)
    out = {}
    for name, (lo, hi) in bands.items():
        idx = np.flatnonzero((f >= lo) & (f <= hi))
        out[name] = np.log(Pw[:, idx].mean(axis=1) + 1e-12)
    return out


def _resp_env_fs(x: np.ndarray, fs: float) -> np.ndarray:
    """Respiration channel (8 Hz) -> 4th-order SOS 0.1-0.5 Hz -> |hilbert| -> 1 Hz mean envelope."""
    ns = int(round(fs))
    n_sec = x.shape[0] // ns
    if n_sec < 8:
        return np.full(n_sec, np.nan)
    y = np.asarray(x[: n_sec * ns], dtype=np.float64)
    if not np.isfinite(y).all():
        ok = np.isfinite(y)
        if ok.sum() < 16:
            return np.full(n_sec, np.nan)
        idx = np.arange(len(y))
        y = np.interp(idx, idx[ok], y[ok])
    sos = ss.butter(4, e2mod.RESP_BAND, btype="band", fs=fs, output="sos")
    yb = ss.sosfiltfilt(sos, y, padlen=min(len(y) - 1, int(fs * 20)))
    env = np.abs(ss.hilbert(yb))
    return env.reshape(n_sec, ns).mean(axis=1)


def _spo2_series_ucddb(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """UCDDB SpO2 (%, 8 Hz) -> 1 s median -> mask <50/>100.5 -> linear interp -> 120 s median baseline."""
    ns = int(round(fs))
    n_sec = x.shape[0] // ns
    if n_sec == 0:
        return np.zeros(0), np.zeros(0)
    s = np.median(np.asarray(x[: n_sec * ns], dtype=np.float64).reshape(n_sec, ns), axis=1)
    s = np.where((s < 50.0) | (s > 100.5), np.nan, s)
    ok = np.isfinite(s)
    if ok.sum() < 2:
        return np.full(n_sec, np.nan), np.full(n_sec, np.nan)
    idx = np.arange(n_sec)
    s = np.interp(idx, idx[ok], s[ok])
    base = median_filter(s, size=max(min(e2mod.SAO2_BASE_WIN, n_sec), 1), mode="nearest")
    return s, base


def load_all_ucddb(rec_ids: list[str]) -> list[dict]:
    """Load all UCDDB records once, preparing both 128 Hz epoch tensors and 1 Hz feature series."""
    dataset = []
    for rec_id in rec_ids:
        raw = ul.load_record(rec_id, UCDDB_DIR)
        sigs, fss = raw["signals"], raw["fs"]
        st_labels = raw["stage_labels"]
        st_codes = np.array([STAGE_MAP.get(str(s), -1) for s in st_labels], dtype=np.int8)

        # 128 Hz z-scored waveforms for zero-shot sequence event detector inference
        w128 = {
            "eeg": zscore_clip(resample_to_128(sigs["C4A1"], fss["C4A1"])),
            "ecg": zscore_clip(resample_to_128(sigs["ECG"], fss["ECG"])),
            "resp": zscore_clip(resample_to_128(sigs["Flow"], fss["Flow"])),
            "chest": zscore_clip(resample_to_128(sigs["ribcage"], fss["ribcage"])),
        }
        n_ep = min(len(st_codes), *(len(v) // EPOCH_N for v in w128.values()))
        st_codes = st_codes[:n_ep]
        valid_idx = np.flatnonzero(st_codes >= 0)
        ep_tensors = {
            m: torch.from_numpy(
                np.ascontiguousarray(v[: n_ep * EPOCH_N].reshape(n_ep, EPOCH_N)[valid_idx], dtype=np.float32)
            )
            for m, v in w128.items()
        }
        y15, y_any, n_ev = build_ucddb_event_masks(raw["events"], n_ep)
        st_valid = st_codes[valid_idx]
        tst_h = float(np.isin(st_codes, SLEEP_STAGES).sum()) * 30.0 / 3600.0
        trt_h = float(n_ep) * 30.0 / 3600.0
        ahi_tst = n_ev / max(tst_h, 1e-6)
        ahi_trt = n_ev / max(trt_h, 1e-6)

        sl = np.flatnonzero(np.isin(st_valid, SLEEP_STAGES))
        onset = int(valid_idx[sl[0]]) if len(sl) else -1

        # 1 Hz time series for feature-based AHI evaluation and SpO2 desaturation burden
        bp_c4 = _sec_rfft_bandpower_fs(sigs["C4A1"], fss["C4A1"],
                                       {"delta": e2mod.DELTA_BAND, "alpha": e2mod.ALPHA_BAND})
        qrs = _sec_rfft_bandpower_fs(sigs["ECG"], fss["ECG"], {"qrs": e2mod.QRS_BAND})["qrs"]
        L_q = len(qrs)
        k = min(e2mod.ECG_VAR_WIN, L_q)
        cs = np.concatenate(([0.0], np.cumsum(qrs, dtype=np.float64)))
        cs2 = np.concatenate(([0.0], np.cumsum(qrs * qrs, dtype=np.float64)))
        hi = np.arange(1, L_q + 1)
        lo = np.maximum(0, np.arange(L_q) - k + 1)
        nn = (hi - lo).astype(np.float64)
        qrs_var = np.sqrt(np.maximum((cs2[hi] - cs2[lo]) / nn - ((cs[hi] - cs[lo]) / nn) ** 2, 0.0))

        spo2_s, spo2_base = _spo2_series_ucddb(sigs["SpO2"], fss["SpO2"])
        series = {
            "C4_delta": bp_c4["delta"],
            "C4_alpha": bp_c4["alpha"],
            "ECG_qrs": qrs,
            "ECG_qrs_var": qrs_var,
            "CHEST_env": _resp_env_fs(sigs["ribcage"], fss["ribcage"]),
            "ABD_env": _resp_env_fs(sigs["abdo"], fss["abdo"]),
            "AIRFLOW_env": _resp_env_fs(sigs["Flow"], fss["Flow"]),
            "SaO2": spo2_s,
        }
        L_sec = min(len(v) for v in series.values())
        series = {kk: vv[:L_sec] for kk, vv in series.items()}
        spo2_base = spo2_base[:L_sec]
        desat_burden = float((spo2_s[:L_sec] < spo2_base - e2mod.SAO2_DIP_PCT).mean()) if L_sec else np.nan
        t90 = float((spo2_s[:L_sec] < 90.0).mean()) if L_sec else np.nan

        dataset.append({
            "rec": rec_id,
            "n_ep": int(n_ep),
            "raw_idx": valid_idx.astype(np.int64),
            "stage": st_valid,
            "onset": onset,
            "x": ep_tensors,
            "y15": y15[valid_idx],
            "y_any": y_any[valid_idx],
            "n_resp_events": int(n_ev),
            "tst_h": round(tst_h, 3),
            "trt_h": round(trt_h, 3),
            "ahi_tst": float(ahi_tst),
            "ahi_trt": float(ahi_trt),
            "desat_burden": float(desat_burden),
            "t90": float(t90),
            "series": series,
            "spo2_base": spo2_base,
            "L_sec": int(L_sec),
        })
    return dataset


# ---------------------------------------------------------------- Part A: zero-shot cross-cohort event detection
@torch.no_grad()
def eval_e3_arm_on_ucddb(ckpt_path: Path, dataset: list[dict], device: str) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    mods = list(a["modalities_list"])
    thr_cinc = float(ck.get("val_f1_thr", 0.5))
    chest_lp = float(a.get("chest_lowpass_hz", 0.0) or 0.0)
    sos_lp = (ss.butter(4, chest_lp, btype="low", fs=128.0, output="sos")
              if chest_lp > 0 else None)

    model = EventNet(mods, fuse_dim=int(a.get("fuse_dim", 128)),
                     seq_hidden=int(a.get("seq_hidden", 128)),
                     dropout=float(a.get("dropout", 0.1))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    probs_list = []
    for d in dataset:
        x = {}
        for m in mods:
            if m == "chest" and sos_lp is not None:
                # Match training preprocessing: continuous 4th-order zero-phase low-pass + record-wise z-score.
                flat = d["x"][m].numpy().reshape(-1).astype(np.float64)
                flt = ss.sosfiltfilt(sos_lp, flat)
                flt = zscore_clip(flt).reshape(d["x"][m].shape).astype(np.float32)
                x[m] = torch.from_numpy(flt).unsqueeze(0).to(device)
            else:
                x[m] = d["x"][m].unsqueeze(0).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x)
        probs_list.append(torch.sigmoid(logits[0].float()).cpu().numpy().astype(np.float32))

    # 1. Epoch-level detection (ge15s primary + any_gt0 sensitivity)
    p_all = np.concatenate(probs_list)
    y15_all = np.concatenate([d["y15"] for d in dataset])
    yany_all = np.concatenate([d["y_any"] for d in dataset])

    def _ep_stats(y_vec: np.ndarray) -> dict:
        pred_cinc = (p_all >= thr_cinc).astype(np.int8)
        tp = int(((pred_cinc == 1) & (y_vec == 1)).sum())
        fp = int(((pred_cinc == 1) & (y_vec == 0)).sum())
        fn = int(((pred_cinc == 0) & (y_vec == 1)).sum())
        tn = int(((pred_cinc == 0) & (y_vec == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        per_au = []
        for d, p in zip(dataset, probs_list):
            yv = d["y15"] if y_vec is y15_all else d["y_any"]
            au = _safe_auroc(yv, p)
            if au is not None:
                per_au.append(au)
        return {
            "n_epochs": int(len(y_vec)),
            "n_pos": int(y_vec.sum()),
            "pos_rate": round(float(y_vec.mean()), 4),
            "auroc": round(_safe_auroc(y_vec, p_all) or float("nan"), 4),
            "auprc": round(_safe_auprc(y_vec, p_all) or float("nan"), 4),
            "per_record_auroc_mean": round(float(np.mean(per_au)), 4) if per_au else None,
            "per_record_auroc_std": round(float(np.std(per_au)), 4) if per_au else None,
            "at_cinc_val_thr": {
                "thr": round(thr_cinc, 4),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "specificity": round(spec, 4),
            },
        }

    ahi_tst = np.array([d["ahi_tst"] for d in dataset], dtype=np.float64)
    ahi_trt = np.array([d["ahi_trt"] for d in dataset], dtype=np.float64)
    desat = np.array([d["desat_burden"] for d in dataset], dtype=np.float64)

    def _agg_eval(scores: np.ndarray) -> dict:
        r_tst, p_tst, n_ok = _safe_spearman(scores, ahi_tst)
        r_trt, p_trt, _ = _safe_spearman(scores, ahi_trt)
        r_des, p_des, _ = _safe_spearman(scores, desat)
        ok = np.isfinite(scores)
        return {
            "n": n_ok,
            "spearman_ahi_tst": round(r_tst, 4) if r_tst is not None else None,
            "p_ahi_tst": float(p_tst) if p_tst is not None else None,
            "spearman_ahi_trt": round(r_trt, 4) if r_trt is not None else None,
            "spearman_desat": round(r_des, 4) if r_des is not None else None,
            "auroc_tst_ge15": round(_safe_auroc((ahi_tst[ok] >= 15).astype(int), scores[ok]) or float("nan"), 4) if ok.sum() >= 5 else None,
            "auprc_tst_ge15": round(_safe_auprc((ahi_tst[ok] >= 15).astype(int), scores[ok]) or float("nan"), 4) if ok.sum() >= 5 else None,
            "auroc_tst_ge30": round(_safe_auroc((ahi_tst[ok] >= 30).astype(int), scores[ok]) or float("nan"), 4) if ok.sum() >= 5 else None,
        }

    # 2. Short-window aggregation (from_sleep_onset + full + sleep_only)
    short_win = {}
    for w_name, t_min in WIN_MIN_MAP.items():
        t_ep = None if t_min is None else int(t_min * 2)
        sc = np.full(len(dataset), np.nan, dtype=np.float64)
        for i, (d, p) in enumerate(zip(dataset, probs_list)):
            raw_idx, onset = d["raw_idx"], d["onset"]
            if onset < 0:
                continue
            m = (raw_idx >= onset) if t_ep is None else ((raw_idx >= onset) & (raw_idx < onset + t_ep))
            ok_cnt = (m.sum() > 0) if t_ep is None else (m.sum() >= max(5, t_ep // 4))
            if ok_cnt:
                sc[i] = float(np.mean(p[m], dtype=np.float64))
        short_win[w_name] = _agg_eval(sc)

    # Full-night all valid epochs and sleep-only epochs
    sc_all = np.array([float(np.mean(p, dtype=np.float64)) for p in probs_list])
    sc_sleep = np.array([
        float(np.mean(p[np.isin(d["stage"], SLEEP_STAGES)], dtype=np.float64))
        if np.isin(d["stage"], SLEEP_STAGES).any() else np.nan
        for d, p in zip(dataset, probs_list)
    ])
    short_win["all_epochs"] = _agg_eval(sc_all)
    short_win["sleep_only"] = _agg_eval(sc_sleep)

    # 3. 10-min stage-stratified pure blocks
    blocks = []
    for i, (d, p) in enumerate(zip(dataset, probs_list)):
        raw_idx, st = d["raw_idx"], d["stage"]
        if len(raw_idx) < BLOCK_MIN_KEPT:
            continue
        lo, hi = int(raw_idx[0]), int(raw_idx[-1])
        for start in range(lo, hi - BLOCK_EP + 2, BLOCK_EP):
            m = (raw_idx >= start) & (raw_idx < start + BLOCK_EP)
            if int(m.sum()) < BLOCK_MIN_KEPT:
                continue
            loc = np.flatnonzero(m)
            sh = np.bincount(st[loc], minlength=5) / len(loc)
            main = int(sh.argmax())
            lab = None
            if sh[main] >= PURITY_CUT:
                lab = {0: "W", 3: "N3", 4: "REM"}.get(main)
            if lab is None and (sh[1] + sh[2]) >= PURITY_CUT:
                lab = "Light"
            blocks.append({"subj": i, "label": lab, "score": float(np.mean(p[loc])),
                           "ev_rate": float(d["y15"][loc].mean())})

    stage_blocks = {}
    for lab_key in ("W", "Light", "N3", "REM"):
        sel = [b for b in blocks if b["label"] == lab_key]
        by_u: dict[int, list[float]] = {}
        for b in sel:
            by_u.setdefault(b["subj"], []).append(b["score"])
        sc = np.full(len(dataset), np.nan, dtype=np.float64)
        for u, vs in by_u.items():
            sc[u] = float(np.mean(vs))
        res = _agg_eval(sc)
        res["n_blocks"] = len(sel)
        res["true_event_rate"] = round(float(np.mean([b["ev_rate"] for b in sel])), 4) if sel else None
        stage_blocks[lab_key] = res

    return {
        "ckpt": str(ckpt_path),
        "modalities": mods,
        "epoch_ge15s": _ep_stats(y15_all),
        "epoch_any_gt0": _ep_stats(yany_all),
        "bottom_up_ahi": short_win,
        "stage_blocks_10min": stage_blocks,
    }


# ---------------------------------------------------------------- Part B: 1 Hz sensor ladder and coupling attribution
def _stratified_kfold_ridge(X: np.ndarray, y: np.ndarray, n_splits: int = 5,
                            n_repeats: int = 20, seed: int = 1) -> dict | None:
    """Repeated quantile-stratified 5-fold CV Ridge regression.

    Stratifies subjects into 5 AHI quantile bins so each fold has balanced training means
    (avoiding leave-one-out negative-correlation artifacts on weak signals). Performs
    in-fold standardization and SVD-GCV alpha selection, averaging metrics over n_repeats.
    """
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    idx = np.flatnonzero(ok)
    n = len(idx)
    if n < 15:
        return None
    Xf = X[idx].astype(np.float64)
    yf = y[idx].astype(np.float64)
    yy = np.log1p(yf)
    yb15 = (yf >= 15).astype(int)
    order = np.argsort(yf)
    rng = np.random.default_rng(seed)

    rhos, aus, aps, r2s = [], [], [], []
    alphas_all = []
    for _ in range(n_repeats):
        fold_id = np.empty(n, dtype=int)
        for s_start in range(0, n, n_splits):
            grp = order[s_start: s_start + n_splits]
            perm = rng.permutation(len(grp))
            for k_i, g_i in enumerate(grp[perm]):
                fold_id[g_i] = k_i
        preds = np.full(n, np.nan, dtype=np.float64)
        for f in range(n_splits):
            te = fold_id == f
            tr = ~te
            Xtr, ytr = Xf[tr], yy[tr]
            mu = Xtr.mean(0)
            sd = Xtr.std(0) + 1e-6
            A = (Xtr - mu) / sd
            yc = ytr - ytr.mean()
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            uty = U.T @ yc
            s2 = s ** 2
            best_a, best_mse = ALPHAS_LOSO[0], float("inf")
            for a in ALPHAS_LOSO:
                shrink = s2 / (s2 + a)
                yhat = U @ (shrink * uty)
                h = (U ** 2) @ shrink + 1.0 / len(ytr)
                err = (yc - yhat) / np.maximum(1.0 - h, 1e-6)
                mse = float(np.mean(err ** 2))
                if mse < best_mse:
                    best_mse, best_a = mse, a
            coef = Vt.T @ ((s / (s2 + best_a)) * uty)
            preds[te] = ((Xf[te] - mu) / sd) @ coef + ytr.mean()
            alphas_all.append(best_a)
        r_v, _, _ = _safe_spearman(preds, yf)
        au_v = _safe_auroc(yb15, preds)
        ap_v = _safe_auprc(yb15, preds)
        den = float(((yy - yy.mean()) ** 2).sum())
        r2_v = float(1.0 - ((preds - yy) ** 2).sum() / den) if den > 0 else np.nan
        if r_v is not None:
            rhos.append(r_v)
        if au_v is not None:
            aus.append(au_v)
        if ap_v is not None:
            aps.append(ap_v)
        if np.isfinite(r2_v):
            r2s.append(r2_v)

    return {
        "n": int(n),
        "n_feat": int(X.shape[1]),
        "r2_log_cv5": round(float(np.mean(r2s)), 4) if r2s else None,
        "spearman_ahi_tst": round(float(np.mean(rhos)), 4) if rhos else None,
        "spearman_sd": round(float(np.std(rhos, ddof=1)), 4) if len(rhos) > 1 else None,
        "auroc_tst_ge15": round(float(np.mean(aus)), 4) if aus else None,
        "auprc_tst_ge15": round(float(np.mean(aps)), 4) if aps else None,
        "median_alpha": float(np.median(alphas_all)) if alphas_all else None,
    }


def _scale_inv_uni_cols(ch_groups: tuple[str, ...], include_dfa: bool = True) -> list[int]:
    """Select scale-invariant univariate feature columns (excluding gain-dependent amplitude stats).

    Uses lf_power_ratio (index 5) [+ dfa_alpha (index 7)] for physiological channels and
    all 7 physical-% SaO2 features (or 6 without DFA).
    """
    cols = []
    phys_offset = {ch: i * len(e2mod.UNI_FEATS) for i, ch in enumerate(e2mod.UNI_PHYS)}
    sao2_offset = len(e2mod.UNI_PHYS) * len(e2mod.UNI_FEATS)
    for g in ch_groups:
        for ch in e2mod.CH_GROUP[g]:
            if ch == "SaO2":
                n_f = len(e2mod.SAO2_FEATS) if include_dfa else (len(e2mod.SAO2_FEATS) - 1)
                cols.extend(range(sao2_offset, sao2_offset + n_f))
            else:
                off = phys_offset[ch]
                cols.append(off + 5)  # lf_power_ratio
                if include_dfa:
                    cols.append(off + 7)  # dfa_alpha
    return cols


def _uni_cols(ch_groups: tuple[str, ...], include_dfa: bool = True) -> list[int]:
    """Construct univariate feature column indices matching eval_overnight_ahi_coupling.py."""
    cols = []
    # 7 physiological channels x 8 features (index 7 is dfa_alpha)
    phys_offset = {ch: i * len(e2mod.UNI_FEATS) for i, ch in enumerate(e2mod.UNI_PHYS)}
    sao2_offset = len(e2mod.UNI_PHYS) * len(e2mod.UNI_FEATS)
    for g in ch_groups:
        for ch in e2mod.CH_GROUP[g]:
            if ch == "SaO2":
                n_f = len(e2mod.SAO2_FEATS) if include_dfa else (len(e2mod.SAO2_FEATS) - 1)
                cols.extend(range(sao2_offset, sao2_offset + n_f))
            else:
                off = phys_offset[ch]
                n_f = len(e2mod.UNI_FEATS) if include_dfa else (len(e2mod.UNI_FEATS) - 1)
                cols.extend(range(off, off + n_f))
    return cols


def _coup_cols(ch_groups: tuple[str, ...]) -> list[int]:
    allowed = set()
    for g in ch_groups:
        for ch in e2mod.CH_GROUP[g]:
            if ch in e2mod.COUPLING_CH:
                allowed.add(ch)
    cols = []
    k = 0
    for i in range(len(e2mod.COUPLING_CH)):
        for j in range(i + 1, len(e2mod.COUPLING_CH)):
            if e2mod.COUPLING_CH[i] in allowed and e2mod.COUPLING_CH[j] in allowed:
                cols.extend(range(k * len(e2mod.COUPLING_FEATS), (k + 1) * len(e2mod.COUPLING_FEATS)))
            k += 1
    return cols


def eval_e2_on_ucddb(dataset: list[dict]) -> dict:
    """Replicate 1 Hz sensor ladder, univariate vs coupling attribution, and CinC->UCDDB transfer on UCDDB."""
    n = len(dataset)
    ahi_tst = np.array([d["ahi_tst"] for d in dataset], dtype=np.float64)

    # Extract features across 4 onset windows (matching eval_overnight_ahi_coupling.py)
    uni_w = {w: np.full((n, e2mod.N_UNI), np.nan) for w in WIN_NAMES}
    cr_w = {w: np.full((n, e2mod.N_COUP), np.nan) for w in WIN_NAMES}
    cs_w = {w: np.full((n, e2mod.N_COUP), np.nan) for w in WIN_NAMES}

    # Surrogate self-check: full-window real vs shift-surrogate r0 and marginal std invariance
    r0_real_vals, r0_surr_vals, std_diffs = [], [], []
    for i, d in enumerate(dataset):
        blocks = e2mod.window_blocks(d["series"], d["spo2_base"], d["onset"], d["L_sec"])
        for w in WIN_NAMES:
            uni_w[w][i] = blocks[w][0]
            cr_w[w][i] = blocks[w][1]
            cs_w[w][i] = blocks[w][2]
        # Full-window surrogate self-check
        r0_real_vals.append(np.nanmean(np.abs(cr_w["full"][i, 0::4])))
        r0_surr_vals.append(np.nanmean(np.abs(cs_w["full"][i, 0::4])))
        if d["onset"] >= 0:
            a = d["onset"] * 30
            for k_idx, ch_name in enumerate(e2mod.COUPLING_CH):
                seg = e2mod.slice_window(d["series"][ch_name], a, d["L_sec"], d["L_sec"] - a)
                if np.isfinite(seg).all() and len(seg) >= e2mod.MIN_SEC:
                    sh = e2mod.surrogate_shift(len(seg), k_idx)
                    std_diffs.append(abs(float(np.std(seg)) - float(np.std(np.roll(seg, sh)))))

    mean_r0_real = float(np.nanmean(r0_real_vals))
    mean_r0_surr = float(np.nanmean(r0_surr_vals))
    max_std_diff = float(np.max(std_diffs)) if std_diffs else float("nan")
    self_check = {
        "mean_abs_r0_real_full": round(mean_r0_real, 5),
        "mean_abs_r0_surr_full": round(mean_r0_surr, 5),
        "surr_over_real_ratio": round(mean_r0_surr / max(mean_r0_real, 1e-12), 4),
        "max_abs_delta_std_after_shift": max_std_diff,
        "passed": bool(mean_r0_real > mean_r0_surr and max_std_diff < 1e-5),
    }
    _log(f"   UCDDB surrogate self-check: real={mean_r0_real:.4f} vs surr={mean_r0_surr:.4f} "
         f"(ratio={self_check['surr_over_real_ratio']}), max_dstd={max_std_diff:.2e}, passed={self_check['passed']}")

    # 1. Sensor ladder (repeated stratified 5-fold CV; univariate with DFA + within-subset real coupling)
    sensor_ladder = {}
    for s_name in ("EEG_C4", "ECG", "EEG_C4+ECG", "CHEST", "CHEST+ABD", "CHEST+ECG",
                   "AIRFLOW", "SaO2", "ECG+SaO2", "CHEST+SaO2", "Full_PSG"):
        groups = e2mod.CHANNEL_SETS[s_name]
        u_cols = _uni_cols(groups, include_dfa=True)
        c_cols = _coup_cols(groups)
        sensor_ladder[s_name] = {}
        for w in WIN_NAMES:
            X = uni_w[w][:, u_cols] if not c_cols else np.hstack([uni_w[w][:, u_cols], cr_w[w][:, c_cols]])
            sensor_ladder[s_name][w] = _stratified_kfold_ridge(X, ahi_tst)

    # 2. Attribution analysis (3 sensor tiers x 6 feature configurations, repeated stratified 5-fold CV)
    attribution = {}
    for tier_name in e2mod.ATTR_ORDER:
        groups = e2mod.ATTR_SETS[tier_name]
        u_dfa = _uni_cols(groups, include_dfa=True)
        u_nodfa = _uni_cols(groups, include_dfa=False)
        c_cols = _coup_cols(groups)
        attribution[tier_name] = {}
        for w in WIN_NAMES:
            cfgs = {
                "univariate_no_dfa": uni_w[w][:, u_nodfa],
                "univariate_only": uni_w[w][:, u_dfa],
                "coupling_real_only": cr_w[w][:, c_cols],
                "coupling_surr_only": cs_w[w][:, c_cols],
                "univariate+coupling_real": np.hstack([uni_w[w][:, u_dfa], cr_w[w][:, c_cols]]),
                "univariate+coupling_surr": np.hstack([uni_w[w][:, u_dfa], cs_w[w][:, c_cols]]),
            }
            attribution[tier_name][w] = {k: _stratified_kfold_ridge(X, ahi_tst) for k, X in cfgs.items()}

    # 3. Zero-fit single-feature Spearman correlation (DFA alpha and SaO2 features vs AHI_TST)
    direct_dfa = {}
    for w in WIN_NAMES:
        direct_dfa[w] = {}
        for idx_ch, ch in enumerate(e2mod.UNI_PHYS):
            col_dfa = idx_ch * len(e2mod.UNI_FEATS) + (len(e2mod.UNI_FEATS) - 1)
            r, p, nn = _safe_spearman(uni_w[w][:, col_dfa], ahi_tst)
            direct_dfa[w][f"{ch}_dfa"] = {"rho": round(r, 4) if r is not None else None, "p": float(p) if p is not None else None, "n": nn}
        sao2_off = len(e2mod.UNI_PHYS) * len(e2mod.UNI_FEATS)
        for f_i, f_nm in enumerate(e2mod.SAO2_FEATS):
            r, p, nn = _safe_spearman(uni_w[w][:, sao2_off + f_i], ahi_tst)
            direct_dfa[w][f"SaO2_{f_nm}"] = {"rho": round(r, 4) if r is not None else None, "p": float(p) if p is not None else None, "n": nn}

    # 4. Zero-shot CinC 2018 -> UCDDB transfer using scale-invariant features (no target leakage)
    zero_shot_e2 = {}
    if E2_CACHE.exists():
        z = np.load(E2_CACHE, allow_pickle=False)
        sp = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
        ev_cinc = json.loads((ROOT / "results" / "arousal_events.json").read_text(encoding="utf-8"))
        cinc_recs = list(z["recs"])
        split_map = {r: k for k in ("train", "val", "test") for r in sp[k]}
        cinc_sp = np.array([split_map.get(r, "") for r in cinc_recs])
        cinc_ahi = np.array([
            sum(len(v) for kk, v in ev_cinc[r]["events"].items() if kk.startswith("resp_")) / (float(ev_cinc[r]["duration_s"]) / 3600.0)
            if (r in ev_cinc and float(ev_cinc[r]["duration_s"]) > 0) else np.nan
            for r in cinc_recs
        ], dtype=np.float64)

        def _fit_cinc_eval_ucddb(Xc: np.ndarray, Xu: np.ndarray) -> dict | None:
            ok = np.isfinite(cinc_ahi) & np.isfinite(Xc).all(1)
            tr_m = ok & (cinc_sp == "train")
            va_m = ok & (cinc_sp == "val")
            if tr_m.sum() < 20 or va_m.sum() < 8:
                return None
            mu, sd = Xc[tr_m].mean(0), Xc[tr_m].std(0) + 1e-6
            A_tr = (Xc[tr_m] - mu) / sd
            A_va = (Xc[va_m] - mu) / sd
            y_tr = np.log1p(cinc_ahi[tr_m])
            y_va = np.log1p(cinc_ahi[va_m])
            yc = y_tr - y_tr.mean()
            w_eig, V = np.linalg.eigh(A_tr.T @ A_tr)
            vty = V.T @ (A_tr.T @ yc)
            best_a, best_mse, best_coef = 100.0, float("inf"), None
            for a in e2mod.ALPHAS:
                coef = V @ (vty / (np.maximum(w_eig, 0.0) + a))
                mse = float(np.mean((A_va @ coef + y_tr.mean() - y_va) ** 2))
                if mse < best_mse:
                    best_mse, best_a, best_coef = mse, float(a), coef
            ok_u = np.isfinite(Xu).all(1)
            pred_u = np.full(n, np.nan)
            pred_u[ok_u] = ((Xu[ok_u] - mu) / sd) @ best_coef + y_tr.mean()
            r, p, nn = _safe_spearman(pred_u, ahi_tst)
            au15 = _safe_auroc((ahi_tst[ok_u] >= 15).astype(int), pred_u[ok_u]) if ok_u.sum() >= 5 else None
            ap15 = _safe_auprc((ahi_tst[ok_u] >= 15).astype(int), pred_u[ok_u]) if ok_u.sum() >= 5 else None
            return {
                "n": nn,
                "n_feat": int(Xc.shape[1]),
                "alpha_cinc_val": best_a,
                "spearman_ahi_tst": round(r, 4) if r is not None else None,
                "p_ahi_tst": float(p) if p is not None else None,
                "auroc_tst_ge15": round(au15, 4) if au15 is not None else None,
                "auprc_tst_ge15": round(ap15, 4) if ap15 is not None else None,
            }

        zs_specs = {}
        for tier_name in e2mod.ATTR_ORDER:
            groups = e2mod.ATTR_SETS[tier_name]
            u_inv_nodfa = _scale_inv_uni_cols(groups, include_dfa=False)
            u_inv_dfa = _scale_inv_uni_cols(groups, include_dfa=True)
            c_cols = _coup_cols(groups)
            zs_specs[tier_name] = (u_inv_nodfa, u_inv_dfa, c_cols)
        sao2_cols = _scale_inv_uni_cols(("SaO2",), include_dfa=True)

        zero_shot_e2["SaO2_7feat"] = {}
        for wi, w in enumerate(WIN_NAMES):
            zero_shot_e2["SaO2_7feat"][w] = _fit_cinc_eval_ucddb(
                z["uni"][:, wi, sao2_cols].astype(np.float64), uni_w[w][:, sao2_cols]
            )
        for tier_name, (u_nd, u_d, c_c) in zs_specs.items():
            zero_shot_e2[tier_name] = {}
            for wi, w in enumerate(WIN_NAMES):
                Uc, Crc, Csc = z["uni"][:, wi, :].astype(np.float64), z["cr"][:, wi, :].astype(np.float64), z["cs"][:, wi, :].astype(np.float64)
                Uu, Cru, Csu = uni_w[w], cr_w[w], cs_w[w]
                zero_shot_e2[tier_name][w] = {
                    "scale_inv_uni_no_dfa": _fit_cinc_eval_ucddb(Uc[:, u_nd], Uu[:, u_nd]),
                    "scale_inv_uni_with_dfa": _fit_cinc_eval_ucddb(Uc[:, u_d], Uu[:, u_d]),
                    "coupling_real_only": _fit_cinc_eval_ucddb(Crc[:, c_c], Cru[:, c_c]),
                    "coupling_surr_only": _fit_cinc_eval_ucddb(Csc[:, c_c], Csu[:, c_c]),
                    "scale_inv_uni+coupling_real": _fit_cinc_eval_ucddb(np.hstack([Uc[:, u_d], Crc[:, c_c]]), np.hstack([Uu[:, u_d], Cru[:, c_c]])),
                    "scale_inv_uni+coupling_surr": _fit_cinc_eval_ucddb(np.hstack([Uc[:, u_d], Csc[:, c_c]]), np.hstack([Uu[:, u_d], Csu[:, c_c]])),
                }

    return {
        "self_check": self_check,
        "sensor_ladder_cv5": sensor_ladder,
        "attribution_cv5": attribution,
        "direct_univariate_spearman": direct_dfa,
        "zero_shot_cinc_to_ucddb_scale_inv": zero_shot_e2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="Limit to first N records for smoke testing")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    t0 = time.time()
    rec_ids = sorted(p.stem for p in UCDDB_DIR.glob("*.rec"))
    if args.smoke > 0:
        rec_ids = rec_ids[: args.smoke]

    _log(f"== Starting UCDDB external validation: n={len(rec_ids)} records")
    dataset = load_all_ucddb(rec_ids)
    ahis = [d["ahi_tst"] for d in dataset]
    _log(f"   Loaded ({time.time()-t0:.1f}s): AHI_TST min={min(ahis):.1f} med={np.median(ahis):.1f} "
         f"max={max(ahis):.1f}, >=15: {sum(a >= 15 for a in ahis)}/{len(ahis)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    e3_results = {}
    ckpts = sorted(E3_DIR.glob("*/best.pt"))
    for ck in ckpts:
        arm = ck.parent.name
        if arm.startswith("smoke_"):
            continue
        _log(f"   [Part A] Zero-shot evaluation: {arm} -> UCDDB")
        res = eval_e3_arm_on_ucddb(ck, dataset, device)
        e3_results[arm] = res
        bu = res["bottom_up_ahi"]
        _log(f"      Epoch(>=15s) AUROC={res['epoch_ge15s']['auroc']} AUPRC={res['epoch_ge15s']['auprc']} | "
             f"Onset 10m rho={bu['10min']['spearman_ahi_tst']} AU15={bu['10min']['auroc_tst_ge15']} | "
             f"full rho={bu['full']['spearman_ahi_tst']} AU15={bu['full']['auroc_tst_ge15']} "
             f"desat={bu['full']['spearman_desat']}")

    _log("   [Part B] Replicating 1 Hz sensor ladder and coupling attribution (5-fold CV + univariate + zero-shot)")
    e2_results = eval_e2_on_ucddb(dataset)

    out = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": "UCDDB (St. Vincent's University Hospital / UCD)",
            "n_records": len(dataset),
            "records": [
                {
                    "rec": d["rec"], "n_ep": d["n_ep"], "n_resp_events": d["n_resp_events"],
                    "tst_h": d["tst_h"], "ahi_tst": round(d["ahi_tst"], 2),
                    "ahi_trt": round(d["ahi_trt"], 2), "desat_burden": round(d["desat_burden"], 4),
                }
                for d in dataset
            ],
            "seconds_total": round(time.time() - t0, 1),
        },
        "part_a_e3_zero_shot": e3_results,
        "part_b_e2_replication": e2_results,
    }
    out_p = Path(args.out)
    if args.smoke == 0:
        _atomic_json(out_p, out)
        _log(f"== Done, saved results to {out_p} ({out['meta']['seconds_total']:.1f}s)")
    else:
        _log(f"== Smoke run complete ({out['meta']['seconds_total']:.1f}s); full output file untouched")


if __name__ == "__main__":
    main()
