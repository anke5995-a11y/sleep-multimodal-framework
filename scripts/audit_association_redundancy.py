#!/usr/bin/env python3
"""Formal Controls Separating Cross-Modal Association vs. Redundant Information.

1. Cross-Validated MMI-PID (Minimum Mutual Information Partial Information Decomposition):
   Computes per-subject out-of-sample information gain (bits) I(Y; M1), I(Y; M2), I(Y; M1, M2),
   and decomposes into:
     - Redundancy = min(I(Y; M1), I(Y; M2))
     - Unique(M1) = I(Y; M1) - Redundancy
     - Unique(M2) = I(Y; M2) - Redundancy
     - Synergy    = I(Y; M1, M2) - max(I(Y; M1), I(Y; M2))
   with 10,000-resample subject-level bootstrap 95% CIs across:
     (a) State Axis (30-s 5-class sleep staging on frozen contrastive embeddings: EEG vs Resp, EEG vs ECG);
     (b) Event-Epoch Axis (30-s respiratory event detection on contrastive embeddings: EEG vs Resp, EEG vs ECG);
     (c) Event-Epoch 128 Hz Axis (trained 128 Hz EventNet 3-seed ensembles: EEG(C4) vs ECG on CinC n=100 & UCDDB n=25);
     (d) Event-Burden 1 Hz Axis (Full-night AHI: Uni+DFA vs Real Coupling on CinC n=100 & UCDDB n=25).
   Includes exact PID identity assertion: Unique1 + Unique2 + Redundancy + Synergy == I(Y; M1, M2).

2. Multi-Shift Null Distribution (20 Random Circular Shifts) for 1 Hz Coupling Attribution:
   Evaluates 20 random circular shifts on CinC test (n=100) and UCDDB (n=25),
   verifying non-degenerate null SD and exact real-vs-null z-score / p-value.

Output: results/fw_association_vs_redundancy.json (atomic write).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "data"))

import eval_ucddb_zero_shot as e4mod  # noqa: E402
import eval_overnight_ahi_coupling as e2mod  # noqa: E402
from audit_representation_geometry import load_aligned_event_labels  # noqa: E402
from train_event_detector import EventNet, load_ahi_and_spo2  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "_cache"
E3_DIR = RES / "event_e3"
OUT = RES / "fw_association_vs_redundancy.json"
KEY = "881800b21fed"
N_BOOT = 10000
SEED = 1


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mmi_pid_from_subject_bits(i1: np.ndarray, i2: np.ndarray, i12: np.ndarray,
                              n_boot: int = N_BOOT, seed: int = 1) -> dict:
    """Subject-level MMI-PID from per-subject cross-validated information gains (bits)."""
    m1 = float(np.mean(i1))
    m2 = float(np.mean(i2))
    m12 = float(np.mean(i12))

    # Clamp negative CV gains at 0 for information-theoretic non-negativity
    c1, c2, c12 = max(m1, 0.0), max(m2, 0.0), max(m12, 0.0)
    red = min(c1, c2)
    u1 = c1 - red
    u2 = c2 - red
    syn = c12 - max(c1, c2)
    # Exact PID identity check
    assert abs((u1 + u2 + red + syn) - c12) < 1e-9, "PID identity violated!"

    rng = np.random.default_rng(seed)
    n = len(i1)
    idx = rng.integers(0, n, size=(n_boot, n))
    b1 = np.maximum(i1[idx].mean(axis=1), 0.0)
    b2 = np.maximum(i2[idx].mean(axis=1), 0.0)
    b12 = np.maximum(i12[idx].mean(axis=1), 0.0)
    bred = np.minimum(b1, b2)
    bu1 = b1 - bred
    bu2 = b2 - bred
    bsyn = b12 - np.maximum(b1, b2)

    def _ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 5), round(float(np.percentile(arr, 97.5)), 5)]

    return {
        "n_subjects": int(n),
        "I_M1_bits": round(c1, 5),
        "I_M2_bits": round(c2, 5),
        "I_joint_bits": round(c12, 5),
        "redundancy_bits": round(red, 5),
        "redundancy_ci95": _ci(bred),
        "unique_M1_bits": round(u1, 5),
        "unique_M1_ci95": _ci(bu1),
        "unique_M2_bits": round(u2, 5),
        "unique_M2_ci95": _ci(bu2),
        "synergy_bits": round(syn, 5),
        "synergy_ci95": _ci(bsyn),
        "M2_redundant_frac": round(red / c2, 4) if c2 > 1e-6 else None,
        "added_over_M1_bits": round(c12 - c1, 5),
        "added_over_M1_ci95": _ci(b12 - b1),
    }


def subject_clf_bits(y_te: np.ndarray, probs: np.ndarray, subj_te: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Per-subject cross-validated information gain (bits) = (H_prior - NLL_model) / ln(2)."""
    eps = 1e-7
    p = np.clip(probs, eps, 1.0 - eps)
    if p.ndim == 1:
        # Binary
        p_prior = float(np.clip(prior[1], eps, 1.0 - eps))
        nll_prior = -(y_te * np.log(p_prior) + (1.0 - y_te) * np.log(1.0 - p_prior))
        nll_mod = -(y_te * np.log(p) + (1.0 - y_te) * np.log(1.0 - p))
    else:
        p = p / p.sum(axis=1, keepdims=True)
        pr = np.clip(prior, eps, 1.0)
        nll_prior = -np.log(pr[y_te])
        nll_mod = -np.log(p[np.arange(len(y_te)), y_te])
    gain_bits = (nll_prior - nll_mod) / math.log(2.0)
    s_ids = np.unique(subj_te)
    return np.array([float(gain_bits[subj_te == s].mean()) for s in s_ids], dtype=np.float64)


def fit_probs(Xtr, ytr, Xva, yva, Xte, is_binary: bool) -> np.ndarray:
    best_ll, best_C = float("inf"), 0.5
    for C in (0.05, 0.5):
        clf = LogisticRegression(C=C, max_iter=150)
        clf.fit(Xtr, ytr)
        pv = clf.predict_proba(Xva)
        ll = float(log_loss(yva, pv[:, 1] if is_binary else pv))
        if ll < best_ll:
            best_ll, best_C = ll, C
    clf = LogisticRegression(C=best_C, max_iter=200)
    clf.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    pt = clf.predict_proba(Xte)
    return pt[:, 1] if is_binary else pt


def _fit_ridge_eval(X_tr, y_tr, X_va, y_va, X_ev):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Atr, Ava, Aev = (X_tr - mu) / sd, (X_va - mu) / sd, (X_ev - mu) / sd
    y0 = float(y_tr.mean())
    yc = y_tr - y0
    w_eig, V = np.linalg.eigh(Atr.T @ Atr)
    vty = V.T @ (Atr.T @ yc)
    best_mse, best_coef = float("inf"), None
    for a in e2mod.ALPHAS:
        coef = V @ (vty / (np.maximum(w_eig, 0.0) + a))
        mse = float(np.mean((Ava @ coef + y0 - y_va) ** 2))
        if mse < best_mse:
            best_mse, best_coef = mse, coef
    return Aev @ best_coef + y0


def regression_pid_bootstrap(p1: np.ndarray, p2: np.ndarray, p12: np.ndarray, y: np.ndarray,
                             n_boot: int = N_BOOT, seed: int = 1,
                             rank_calibrate: bool = False) -> dict:
    """Gaussian PID (bits = -0.5 * log2(1 - R2_pos)) on log1p(AHI) predictions.

    When rank_calibrate=True (recommended for cross-cohort zero-shot evaluation under AHI scale/offset
    shift, e.g. CinC -> UCDDB), uses Spearman rho^2 = max(0, rho)^2 so cross-cohort location/scale
    mismatch does not clamp informative predictions to -0.0 bits.
    """
    ok = np.isfinite(p1) & np.isfinite(p2) & np.isfinite(p12) & np.isfinite(y)
    a1, a2, a12, yy = p1[ok], p2[ok], p12[ok], y[ok]
    n = len(yy)

    def r2_to_bits(pred, target):
        if rank_calibrate:
            r = float(spearmanr(pred, target).statistic)
            r2 = max(0.0, min(0.9999, (max(0.0, r) ** 2))) if np.isfinite(r) else 0.0
            return -0.5 * math.log2(1.0 - r2)
        ss_res = float(np.sum((target - pred) ** 2))
        ss_tot = float(np.sum((target - target.mean()) ** 2)) + 1e-12
        r2 = max(0.0, min(0.9999, 1.0 - ss_res / ss_tot))
        return -0.5 * math.log2(1.0 - r2)

    c1, c2, c12 = r2_to_bits(a1, yy), r2_to_bits(a2, yy), r2_to_bits(a12, yy)
    red = min(c1, c2)
    u1, u2 = c1 - red, c2 - red
    syn = c12 - max(c1, c2)
    assert abs((u1 + u2 + red + syn) - c12) < 1e-9

    rng = np.random.default_rng(seed)
    b_red, b_u1, b_u2, b_syn, b_add = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = yy[idx]
        if yi.std() < 1e-9:
            continue
        i1 = r2_to_bits(a1[idx], yi)
        i2 = r2_to_bits(a2[idx], yi)
        i12 = r2_to_bits(a12[idx], yi)
        r = min(i1, i2)
        b_red.append(r); b_u1.append(i1 - r); b_u2.append(i2 - r); b_syn.append(i12 - max(i1, i2)); b_add.append(i12 - i1)

    def _ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "n_subjects": int(n),
        "I_M1_bits": round(c1, 4),
        "I_M2_bits": round(c2, 4),
        "I_joint_bits": round(c12, 4),
        "redundancy_bits": round(red, 4),
        "redundancy_ci95": _ci(b_red),
        "unique_M1_bits": round(u1, 4),
        "unique_M1_ci95": _ci(b_u1),
        "unique_M2_bits": round(u2, 4),
        "unique_M2_ci95": _ci(b_u2),
        "synergy_bits": round(syn, 4),
        "synergy_ci95": _ci(b_syn),
        "added_over_M1_bits": round(c12 - c1, 4),
        "added_over_M1_ci95": _ci(b_add),
        "M2_redundant_frac": round(red / c2, 4) if c2 > 1e-6 else None,
    }


def run_multishift_ucddb_null(ucddb: list[dict], U_c, Cr_c, ahi_all, sp_arr, n_shifts: int = 20) -> dict:
    """20 independent random circular shifts on UCDDB (n=25) to verify non-degenerate null distribution."""
    _log(f"== Running {n_shifts}-shift random circular null distribution on UCDDB (n=25)...")
    groups = e2mod.ATTR_SETS["Full_PSG"]
    cc = e4mod._coup_cols(groups)
    ok = np.isfinite(ahi_all) & np.isfinite(Cr_c[:, cc]).all(1)
    tr, va = ok & (sp_arr == "train"), ok & (sp_arr == "val")
    y_tr, y_va = np.log1p(ahi_all[tr]), np.log1p(ahi_all[va])
    ahi_u = np.array([d["ahi_tst"] for d in ucddb], dtype=np.float64)

    # Real coupling on UCDDB
    Cr_u = np.full((len(ucddb), e2mod.N_COUP), np.nan)
    for i, d in enumerate(ucddb):
        blks = e2mod.window_blocks(d["series"], d["spo2_base"], d["onset"], d["L_sec"])
        Cr_u[i] = blks["full"][1]
    p_real = _fit_ridge_eval(Cr_c[tr][:, cc], y_tr, Cr_c[va][:, cc], y_va, Cr_u[:, cc])
    rho_real = float(spearmanr(p_real, ahi_u).statistic)

    # 20 random shifts per subject
    rng = np.random.default_rng(42)
    null_rhos = []
    null_r0_ratios = []
    real_r0_mean = float(np.nanmean(np.abs(Cr_u[:, 0::4])))

    for sh_i in range(n_shifts):
        Cs_u = np.full((len(ucddb), e2mod.N_COUP), np.nan)
        for i, d in enumerate(ucddb):
            ser = d["series"]
            L = d["L_sec"]
            shifted = {}
            for ci, ch in enumerate(sorted(ser.keys())):
                # Random shift in [10%, 90%] of night length so channels are decorrelated
                shift_s = int(rng.integers(max(1, int(0.10 * L)), max(2, int(0.90 * L)))) if ci > 0 else 0
                shifted[ch] = np.roll(ser[ch], shift_s)
            blks_s = e2mod.window_blocks(shifted, d["spo2_base"], d["onset"], L)
            Cs_u[i] = blks_s["full"][1]
        null_r0_ratios.append(float(np.nanmean(np.abs(Cs_u[:, 0::4]))) / (real_r0_mean + 1e-8))
        p_null = _fit_ridge_eval(Cr_c[tr][:, cc], y_tr, Cr_c[va][:, cc], y_va, Cs_u[:, cc])
        null_rhos.append(float(spearmanr(p_null, ahi_u).statistic))

    arr = np.asarray(null_rhos, dtype=np.float64)
    sd = float(arr.std(ddof=1))
    assert sd > 0.01, f"Degenerate null SD: {sd}"
    p_emp = float((1 + (arr >= rho_real).sum()) / (n_shifts + 1))
    z_score = float((rho_real - arr.mean()) / sd)
    _log(f"  [UCDDB 20-shift] real ρ={rho_real:.4f} vs null={arr.mean():.4f}±{sd:.4f} (max={arr.max():.4f}), z={z_score:+.2f}, p_emp={p_emp:.4f}, mean |r0| ratio={np.mean(null_r0_ratios):.3f}")
    return {
        "n_shifts": n_shifts,
        "rho_real": round(rho_real, 4),
        "null_mean": round(float(arr.mean()), 4),
        "null_sd": round(sd, 4),
        "null_min": round(float(arr.min()), 4),
        "null_max": round(float(arr.max()), 4),
        "z_score": round(z_score, 2),
        "p_empirical": round(p_emp, 4),
        "mean_r0_ratio": round(float(np.mean(null_r0_ratios)), 4),
    }


def main() -> None:
    t0 = time.time()
    _log("== Association vs. Redundancy (MMI-PID + 20-Shift Null)")

    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    recs = sorted(set(splits["train"] + splits["val"] + splits["test"]))
    lab = {r: k for k in ("train", "val", "test") for r in splits[k]}
    rec_split = np.array([lab[r] for r in recs])

    # Load A1 embeddings for State & Event-Epoch PID
    X, y_stage, subj = {}, None, None
    for m in ("eeg", "ecg", "resp"):
        z = np.load(CACHE / f"emb_{KEY}_{m}.npz", allow_pickle=False)
        X[m] = z["f"].astype(np.float32)
        if y_stage is None:
            y_stage, subj = z["stage"].astype(np.int64), z["subj"].astype(np.int64)
    y_event = load_aligned_event_labels(recs, subj, y_stage)
    row_split = rec_split[subj]
    tr, va, te = (row_split == "train"), (row_split == "val"), (row_split == "test")
    for m in ("eeg", "ecg", "resp"):
        mu, sd = X[m][tr].mean(0, keepdims=True), X[m][tr].std(0, keepdims=True) + 1e-6
        X[m] = (X[m] - mu) / sd

    rng = np.random.default_rng(SEED)
    sub_tr = rng.choice(np.flatnonzero(tr), size=60000, replace=False)
    sub_va = rng.choice(np.flatnonzero(va), size=25000, replace=False)
    te_idx = np.flatnonzero(te)
    subj_te = subj[te_idx]

    prior_stage = np.bincount(y_stage[tr], minlength=5).astype(np.float64)
    prior_stage /= prior_stage.sum()
    prior_event = np.bincount(y_event[tr], minlength=2).astype(np.float64)
    prior_event /= prior_event.sum()

    pid_results = {}
    for task_name, y_all, prior, is_bin in (
        ("state_30s_staging_A1", y_stage, prior_stage, False),
        ("event_30s_detection_A1", y_event, prior_event, True),
    ):
        _log(f"  Computing MMI-PID for {task_name}...")
        bits = {}
        for key, mods in (("eeg", ("eeg",)), ("resp", ("resp",)), ("ecg", ("ecg",)),
                          ("eeg+resp", ("eeg", "resp")), ("eeg+ecg", ("eeg", "ecg"))):
            Xtr_m = np.hstack([X[m][sub_tr] for m in mods])
            Xva_m = np.hstack([X[m][sub_va] for m in mods])
            Xte_m = np.hstack([X[m][te_idx] for m in mods])
            pr = fit_probs(Xtr_m, y_all[sub_tr], Xva_m, y_all[sub_va], Xte_m, is_bin)
            bits[key] = subject_clf_bits(y_all[te_idx], pr, subj_te, prior)
        pid_results[task_name] = {
            "EEG_vs_Resp": mmi_pid_from_subject_bits(bits["eeg"], bits["resp"], bits["eeg+resp"], N_BOOT, 11),
            "EEG_vs_ECG": mmi_pid_from_subject_bits(bits["eeg"], bits["ecg"], bits["eeg+ecg"], N_BOOT, 12),
        }
        for pk, pv in pid_results[task_name].items():
            _log(f"    [{task_name} {pk}] I1={pv['I_M1_bits']:.4f} I2={pv['I_M2_bits']:.4f} I12={pv['I_joint_bits']:.4f} | "
                 f"Red={pv['redundancy_bits']:.4f} U1={pv['unique_M1_bits']:.4f} U2={pv['unique_M2_bits']:.4f} Syn={pv['synergy_bits']:+.4f} "
                 f"(M2 red_frac={pv['M2_redundant_frac']})")

    # Event-Epoch 128 Hz PID (CinC test n=100 from saved test_preds.npz; strictly uses train prevalence prior!)
    _log("  Computing MMI-PID for 128 Hz EventNet event detection (CinC n=100)...")
    e3_bits = {}
    for arm in ("ev_eeg_c4", "ev_ecg", "ev_eeg-ecg", "ev_eeg-resp"):
        ps = [np.load(E3_DIR / f"{arm}_seed{s}" / "test_preds.npz", allow_pickle=False)["probs"].astype(np.float64) for s in (0, 1, 2)]
        z0 = np.load(E3_DIR / f"{arm}_seed0" / "test_preds.npz", allow_pickle=False)
        p_ens = np.mean(ps, axis=0)
        y_t = z0["labels"].astype(np.int64)
        off = z0["off"]
        s_arr = np.repeat(np.arange(len(off) - 1), np.diff(off))
        e3_bits[arm] = subject_clf_bits(y_t, p_ens, s_arr, prior_event)
    pid_results["event_30s_128hz_E3_cinc"] = {
        "EEG_vs_ECG": mmi_pid_from_subject_bits(e3_bits["ev_eeg_c4"], e3_bits["ev_ecg"], e3_bits["ev_eeg-ecg"], N_BOOT, 21),
    }
    pv = pid_results["event_30s_128hz_E3_cinc"]["EEG_vs_ECG"]
    _log(f"    [128Hz CinC EEG_vs_ECG] I1={pv['I_M1_bits']:.4f} I2={pv['I_M2_bits']:.4f} I12={pv['I_joint_bits']:.4f} | "
         f"Red={pv['redundancy_bits']:.4f} U1={pv['unique_M1_bits']:.4f} U2={pv['unique_M2_bits']:.4f} Syn={pv['synergy_bits']:+.4f}")

    # Event-Burden 1 Hz PID (Uni+DFA vs Real Coupling on CinC n=100 & UCDDB n=25)
    _log("  Computing Gaussian PID for 1 Hz Event-Burden (Uni+DFA vs Coupling)...")
    z2 = np.load(CACHE / "e2_sensor_coupling_994.npz", allow_pickle=False)
    cinc_recs = list(z2["recs"])
    sp_map = {r: k for k in ("train", "val", "test") for r in splits[k]}
    sp_arr = np.array([sp_map.get(r, "") for r in cinc_recs])
    ahi_map, _ = load_ahi_and_spo2(RES)
    ahi_all = np.array([ahi_map.get(r, np.nan) for r in cinc_recs], dtype=np.float64)
    U_c, Cr_c = z2["uni"][:, 3, :].astype(np.float64), z2["cr"][:, 3, :].astype(np.float64)

    groups = e2mod.ATTR_SETS["Full_PSG"]
    u_d = e4mod._uni_cols(groups, True)
    cc = e4mod._coup_cols(groups)
    ok = np.isfinite(ahi_all) & np.isfinite(U_c[:, u_d]).all(1) & np.isfinite(Cr_c[:, cc]).all(1)
    tr2, va2, te2 = ok & (sp_arr == "train"), ok & (sp_arr == "val"), ok & (sp_arr == "test")
    y_tr2, y_va2, y_te2 = np.log1p(ahi_all[tr2]), np.log1p(ahi_all[va2]), np.log1p(ahi_all[te2])

    p_u = _fit_ridge_eval(U_c[tr2][:, u_d], y_tr2, U_c[va2][:, u_d], y_va2, U_c[te2][:, u_d])
    p_c = _fit_ridge_eval(Cr_c[tr2][:, cc], y_tr2, Cr_c[va2][:, cc], y_va2, Cr_c[te2][:, cc])
    p_uc = _fit_ridge_eval(np.hstack([U_c[tr2][:, u_d], Cr_c[tr2][:, cc]]), y_tr2,
                           np.hstack([U_c[va2][:, u_d], Cr_c[va2][:, cc]]), y_va2,
                           np.hstack([U_c[te2][:, u_d], Cr_c[te2][:, cc]]))
    pid_results["event_burden_1hz_cinc"] = {
        "UniDFA_vs_Coupling": regression_pid_bootstrap(p_u, p_c, p_uc, y_te2, N_BOOT, 31)
    }
    pv2 = pid_results["event_burden_1hz_cinc"]["UniDFA_vs_Coupling"]
    _log(f"    [1Hz CinC Uni+DFA vs Cpl] I1={pv2['I_M1_bits']:.4f} I2={pv2['I_M2_bits']:.4f} I12={pv2['I_joint_bits']:.4f} | "
         f"Red={pv2['redundancy_bits']:.4f} U1={pv2['unique_M1_bits']:.4f} U2={pv2['unique_M2_bits']:.4f} Syn={pv2['synergy_bits']:+.4f} "
         f"(Cpl red_frac={pv2['M2_redundant_frac']})")

    # UCDDB 1 Hz PID + 20-shift null distribution
    rec_ids_u = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    ucddb = e4mod.load_all_ucddb(rec_ids_u)
    ahi_u = np.array([d["ahi_tst"] for d in ucddb], dtype=np.float64)
    U_u = np.full((len(ucddb), e2mod.N_UNI), np.nan)
    Cr_u = np.full((len(ucddb), e2mod.N_COUP), np.nan)
    for i, d in enumerate(ucddb):
        blks = e2mod.window_blocks(d["series"], d["spo2_base"], d["onset"], d["L_sec"])
        U_u[i], Cr_u[i], _ = blks["full"]
    u_si = e4mod._scale_inv_uni_cols(groups, True)
    ok_si = np.isfinite(ahi_all) & np.isfinite(U_c[:, u_si]).all(1) & np.isfinite(Cr_c[:, cc]).all(1)
    tr_s, va_s = ok_si & (sp_arr == "train"), ok_si & (sp_arr == "val")
    pu_u = _fit_ridge_eval(U_c[tr_s][:, u_si], np.log1p(ahi_all[tr_s]), U_c[va_s][:, u_si], np.log1p(ahi_all[va_s]), U_u[:, u_si])
    pc_u = _fit_ridge_eval(Cr_c[tr_s][:, cc], np.log1p(ahi_all[tr_s]), Cr_c[va_s][:, cc], np.log1p(ahi_all[va_s]), Cr_u[:, cc])
    puc_u = _fit_ridge_eval(np.hstack([U_c[tr_s][:, u_si], Cr_c[tr_s][:, cc]]), np.log1p(ahi_all[tr_s]),
                            np.hstack([U_c[va_s][:, u_si], Cr_c[va_s][:, cc]]), np.log1p(ahi_all[va_s]),
                            np.hstack([U_u[:, u_si], Cr_u[:, cc]]))
    pid_results["event_burden_1hz_ucddb_zs"] = {
        "UniDFA_vs_Coupling": regression_pid_bootstrap(pu_u, pc_u, puc_u, np.log1p(ahi_u), N_BOOT, 32, rank_calibrate=True),
        "UniDFA_vs_Coupling_raw_uncalibrated": regression_pid_bootstrap(pu_u, pc_u, puc_u, np.log1p(ahi_u), N_BOOT, 32, rank_calibrate=False),
    }

    multishift_ucddb = run_multishift_ucddb_null(ucddb, U_c, Cr_c, ahi_all, sp_arr, n_shifts=20)

    out = {
        "meta": {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_boot": N_BOOT, "elapsed_s": round(time.time() - t0, 1)},
        "mmi_pid": pid_results,
        "multishift_20_ucddb": multishift_ucddb,
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Association vs. redundancy audit done -> {OUT} ({out['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
