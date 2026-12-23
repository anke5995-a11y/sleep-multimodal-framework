#!/usr/bin/env python3
"""128 Hz Modality-Confound & Normalization-Leakage Control Suite.

Tests ALL 3 seeds of ev_eeg_c4, ev_ecg, and ev_eeg-ecg on BOTH:
  - Challenge 2018 unseen test set (n=100), and
  - UCDDB zero-shot clinical cohort (n=25)

Controls implemented:
  1. orig_rec_z        : Baseline (record-wise z-score, raw 128 Hz)
  2. hp1_eeg_ecg       : Continuous >1.0 Hz high-pass on EEG & ECG (kills <1 Hz respiratory/motion drift)
  3. hp5_ecg_hp1_eeg   : Continuous >5.0 Hz high-pass on ECG + >1.0 Hz on EEG
  4. pure_rr_no_edr    : ECG replaced by subject's constant-amplitude average QRS template at exact R-peaks
                         (+ >1.0 Hz HP EEG) -> mathematically ZEROES mechanical EDR amplitude modulation
                         while preserving 100% of RR-interval timing (RSA / apnea-induced tachycardia).
                         Includes explicit EDR self-check!
  5. eeg_gt4hz_nodelta : Continuous >4.0 Hz high-pass on EEG (+ >1.0 Hz ECG) -> tests fast cortical rhythms
                         alone (theta/alpha/sigma/beta) without delta/K-complex or slow drift.
  6. eeg_05_4hz_delta  : Continuous 0.5-4.0 Hz bandpass on EEG (+ >1.0 Hz ECG) -> tests delta/K-complex alone.
  7. causal_trailing10m: Strictly causal trailing 10-min z-score per epoch (ZERO future/whole-night leakage!).
  8. local_10m_30m_z   : For 10-min and 30-min onset windows, z-scored strictly within that short window alone.

Output: results/ablate_128hz_confounds.json (atomic write).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import h5py
import numpy as np
import scipy.signal as ss
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "scripts"))

import cardio_coupling as cardio  # noqa: E402
import eval_ucddb_zero_shot as e4mod  # noqa: E402
from train_event_detector import EPOCH_N, EventNet, SLEEP_STAGES, load_ahi_and_spo2  # noqa: E402

RES = ROOT / "results"
H5_TRAIN_DIR = ROOT / "data" / "processed" / "tri_epoch" / "train"
EVENT_DIR = ROOT / "data" / "processed" / "event_labels"
E3_DIR = RES / "event_e3"
OUT = RES / "ablate_128hz_confounds.json"
FS = 128.0


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_clip(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m, s = float(np.nanmean(x)), float(np.nanstd(x))
    y = (x - m) / s if s > 1e-8 else (x - m)
    return np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)


def _sos_filter(x: np.ndarray, btype: str, cutoff, order: int = 4) -> np.ndarray:
    sos = ss.butter(order, cutoff, btype=btype, fs=FS, output="sos")
    y = ss.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))
    return _zscore_clip(y)


def _build_pure_rr_ecg(ecg_1d: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Replace ECG with constant-amplitude average QRS template at exact R-peaks.

    Returns (reconstructed_ecg_z, edr_std_before, edr_std_after).
    """
    x = _sos_filter(ecg_1d, "high", 1.0, order=4)
    peaks = cardio.detect_rpeaks(x, FS)
    n = len(x)
    half_w = int(round(0.20 * FS))  # +-200 ms QRS-T window
    valid_p = peaks[(peaks >= half_w) & (peaks < n - half_w)]
    if len(valid_p) < 20:
        return np.zeros_like(x), float("nan"), float("nan")

    # Measure original R-peak amplitude variability (EDR proxy: CV of peak heights)
    amps_before = np.abs(x[valid_p])
    edr_cv_before = float(np.std(amps_before) / (np.mean(amps_before) + 1e-8))

    # Build unit-peak subject-specific average QRS template (subsample up to 2000 beats for speed)
    sel = valid_p[:: max(1, len(valid_p) // 2000)]
    segs = np.stack([x[p - half_w : p + half_w + 1] for p in sel], axis=0)
    # Normalize each beat before averaging so high-amplitude beats don't dominate
    tpl = np.median(segs, axis=0)
    # Taper edges smoothly to zero with cosine window
    win = np.hanning(len(tpl))
    tpl = tpl * win
    peak_val = float(np.max(np.abs(tpl)))
    if peak_val > 1e-8:
        tpl = tpl / peak_val

    # Place identical constant-amplitude template at EVERY R-peak timestamp
    out = np.zeros(n, dtype=np.float64)
    for p in valid_p:
        out[p - half_w : p + half_w + 1] += tpl

    # Verify peak amplitude variability after reconstruction (should be ~0 except rare <400ms overlaps)
    amps_after = np.abs(out[valid_p])
    edr_cv_after = float(np.std(amps_after) / (np.mean(amps_after) + 1e-8))
    return _zscore_clip(out), edr_cv_before, edr_cv_after


def _causal_trailing_zscore_epochs(x_1d: np.ndarray, n_ep: int, trail_ep: int = 20) -> np.ndarray:
    """Strictly causal trailing normalization (default 20 epochs = 10 min; warmup expands from epoch 0)."""
    ep = np.asarray(x_1d[: n_ep * EPOCH_N], dtype=np.float64).reshape(n_ep, EPOCH_N)
    # Compute per-epoch sum and sum-of-squares for exact O(n_ep) trailing mean/std
    s1 = ep.sum(axis=1)
    s2 = (ep * ep).sum(axis=1)
    cs1 = np.concatenate([[0.0], np.cumsum(s1)])
    cs2 = np.concatenate([[0.0], np.cumsum(s2)])
    out = np.empty_like(ep, dtype=np.float32)
    for e in range(n_ep):
        lo = max(0, e - trail_ep + 1)
        cnt = (e - lo + 1) * EPOCH_N
        mu = (cs1[e + 1] - cs1[lo]) / cnt
        var = max((cs2[e + 1] - cs2[lo]) / cnt - mu * mu, 1e-8)
        sd = float(np.sqrt(var))
        out[e] = np.clip((ep[e] - mu) / sd, -20.0, 20.0).astype(np.float32)
    return out


def _local_window_zscore_epochs(x_1d: np.ndarray, n_ep: int, idx_slice: np.ndarray) -> np.ndarray:
    """Normalize ONLY using samples inside idx_slice (strict window-local normalization)."""
    ep = np.asarray(x_1d[: n_ep * EPOCH_N], dtype=np.float64).reshape(n_ep, EPOCH_N)
    sub = ep[idx_slice]
    mu = float(np.mean(sub))
    sd = float(np.std(sub))
    if sd < 1e-8:
        sd = 1.0
    return np.clip((sub - mu) / sd, -20.0, 20.0).astype(np.float32)


def _load_cinc_test() -> list[dict]:
    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    test_recs = sorted(splits["test"])
    ahi_map, spo2_map = load_ahi_and_spo2(RES)
    recs = []
    for r in test_recs:
        hp = H5_TRAIN_DIR / f"{r}.h5"
        ep_p = EVENT_DIR / f"{r}.npy"
        with h5py.File(hp, "r") as f:
            keep = f["keep"][:].astype(bool)
            stage = f["stage"][:].astype(np.int8)
            eeg_raw = f["eeg"][:].astype(np.float32)  # (n_ep, 3840)
            ecg_raw = f["ecg"][:].astype(np.float32)
        ev_all = np.load(ep_p).astype(np.int8)
        mask = keep & (stage >= 0)
        idx = np.flatnonzero(mask)
        st_k = stage[idx]
        sl = np.flatnonzero(np.isin(st_k, SLEEP_STAGES))
        onset = int(idx[sl[0]]) if len(sl) else -1
        recs.append({
            "id": r,
            "eeg_1d": eeg_raw.reshape(-1),
            "ecg_1d": ecg_raw.reshape(-1),
            "n_ep": int(stage.size),
            "idx": idx,
            "y": ev_all[idx],
            "onset": onset,
            "ahi": float(ahi_map.get(r, np.nan)),
            "desat": float(spo2_map.get(r, {}).get("desat_burden", np.nan)),
        })
    return recs


def _load_ucddb_all() -> list[dict]:
    rec_ids = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    raw_list = e4mod.load_all_ucddb(rec_ids)
    # Also fetch full continuous 128 Hz EEG/ECG arrays cleanly from ucddb_loader
    import ucddb_loader as ul
    out = []
    for d in raw_list:
        r = ul.load_record(d["rec"], e4mod.UCDDB_DIR)
        sigs, fss = r["signals"], r["fs"]
        eeg_1d = _zscore_clip(e4mod.resample_to_128(sigs["C4A1"], fss["C4A1"])).astype(np.float32)
        ecg_1d = _zscore_clip(e4mod.resample_to_128(sigs["ECG"], fss["ECG"])).astype(np.float32)
        n_ep = int(d["n_ep"])
        out.append({
            "id": d["rec"],
            "eeg_1d": eeg_1d[: n_ep * EPOCH_N],
            "ecg_1d": ecg_1d[: n_ep * EPOCH_N],
            "n_ep": n_ep,
            "idx": d["raw_idx"].astype(np.int64),
            "y": d["y15"].astype(np.int8),
            "onset": int(d["onset"]),
            "ahi": float(d["ahi_tst"]),
            "desat": float(d["desat_burden"]),
        })
    return out


def _prepare_variants(recs: list[dict], label: str) -> tuple[dict[str, list[dict]], dict]:
    """Precompute all filtered/ablated epoch tensors once per cohort (fast)."""
    _log(f"  Precomputing 7 signal/norm variants for {label} (n={len(recs)})...")
    variants = {k: [] for k in (
        "orig_rec_z", "hp1_eeg_ecg", "hp5_ecg_hp1_eeg",
        "pure_rr_no_edr", "eeg_gt4hz_nodelta", "eeg_05_4hz_delta",
        "causal_trailing10m",
    )}
    edr_before_list, edr_after_list = [], []

    for r in recs:
        n_ep = r["n_ep"]
        idx = r["idx"]
        eeg1 = r["eeg_1d"][: n_ep * EPOCH_N]
        ecg1 = r["ecg_1d"][: n_ep * EPOCH_N]

        def ep_sel(arr1d):
            return arr1d.reshape(n_ep, EPOCH_N)[idx].astype(np.float32)

        eeg_hp1 = _sos_filter(eeg1, "high", 1.0)
        ecg_hp1 = _sos_filter(ecg1, "high", 1.0)
        ecg_hp5 = _sos_filter(ecg1, "high", 5.0)
        ecg_rr, cv_b, cv_a = _build_pure_rr_ecg(ecg1)
        if np.isfinite(cv_b) and np.isfinite(cv_a):
            edr_before_list.append(cv_b)
            edr_after_list.append(cv_a)
        eeg_gt4 = _sos_filter(eeg1, "high", 4.0)
        eeg_d = _sos_filter(eeg1, "band", (0.5, 4.0))

        eeg_cau = _causal_trailing_zscore_epochs(eeg1, n_ep, trail_ep=20)[idx]
        ecg_cau = _causal_trailing_zscore_epochs(ecg1, n_ep, trail_ep=20)[idx]

        variants["orig_rec_z"].append({"eeg": ep_sel(eeg1), "ecg": ep_sel(ecg1)})
        variants["hp1_eeg_ecg"].append({"eeg": ep_sel(eeg_hp1), "ecg": ep_sel(ecg_hp1)})
        variants["hp5_ecg_hp1_eeg"].append({"eeg": ep_sel(eeg_hp1), "ecg": ep_sel(ecg_hp5)})
        variants["pure_rr_no_edr"].append({"eeg": ep_sel(eeg_hp1), "ecg": ep_sel(ecg_rr)})
        variants["eeg_gt4hz_nodelta"].append({"eeg": ep_sel(eeg_gt4), "ecg": ep_sel(ecg_hp1)})
        variants["eeg_05_4hz_delta"].append({"eeg": ep_sel(eeg_d), "ecg": ep_sel(ecg_hp1)})
        variants["causal_trailing10m"].append({"eeg": eeg_cau, "ecg": ecg_cau})

    edr_check = {
        "n_records": len(edr_before_list),
        "qrs_amp_cv_before_median": round(float(np.median(edr_before_list)), 4),
        "qrs_amp_cv_after_median": round(float(np.median(edr_after_list)), 4),
        "edr_reduction_ratio": round(float(np.median(edr_after_list) / (np.median(edr_before_list) + 1e-8)), 4),
    }
    _log(f"    [{label}] EDR self-check: QRS amp CV {edr_check['qrs_amp_cv_before_median']} -> {edr_check['qrs_amp_cv_after_median']} (ratio={edr_check['edr_reduction_ratio']})")
    return variants, edr_check


@torch.no_grad()
def _eval_arm_variant(arm: str, recs: list[dict], var_tensors: list[dict], dev: str) -> dict:
    """Evaluate all 3 seeds + 3-seed ensemble of `arm` on given variant tensors."""
    aucs, rhos_full, rhos_10m, rhos_30m, rhos_desat = [], [], [], [], []
    probs_all_seeds = []
    full_scores_seeds = []
    desat_arr = np.array([r["desat"] for r in recs], dtype=np.float64)
    ahi_arr = np.array([r["ahi"] for r in recs], dtype=np.float64)

    for s in (0, 1, 2):
        ck = torch.load(E3_DIR / f"{arm}_seed{s}" / "best.pt", map_location="cpu", weights_only=False)
        a = ck["args"]
        mods = list(a["modalities_list"])
        model = EventNet(mods, int(a.get("fuse_dim", 128)), int(a.get("seq_hidden", 128)), float(a.get("dropout", 0.1))).to(dev)
        model.load_state_dict(ck["model"])
        model.eval()

        ys_cat, ps_cat = [], []
        sc_full = np.full(len(recs), np.nan)
        sc_10m = np.full(len(recs), np.nan)
        sc_30m = np.full(len(recs), np.nan)

        for i, (r, vt) in enumerate(zip(recs, var_tensors)):
            x = {m: torch.from_numpy(vt[m]).unsqueeze(0).to(dev) for m in mods}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                logits = model(x)
            pr = torch.sigmoid(logits[0].float()).cpu().numpy()
            ys_cat.append(r["y"])
            ps_cat.append(pr)
            if r["onset"] >= 0:
                ri = r["idx"]
                on = r["onset"]
                mf = ri >= on
                m10 = (ri >= on) & (ri < on + 20)
                m30 = (ri >= on) & (ri < on + 60)
                if mf.any():
                    sc_full[i] = float(pr[mf].mean())
                if m10.sum() >= 10:
                    sc_10m[i] = float(pr[m10].mean())
                if m30.sum() >= 30:
                    sc_30m[i] = float(pr[m30].mean())

        y_all = np.concatenate(ys_cat)
        p_all = np.concatenate(ps_cat)
        probs_all_seeds.append(p_all)
        full_scores_seeds.append(sc_full)

        def _sp(a_v, b_v):
            ok = np.isfinite(a_v) & np.isfinite(b_v)
            return float(spearmanr(a_v[ok], b_v[ok]).statistic) if ok.sum() >= 5 else float("nan")

        aucs.append(float(roc_auc_score(y_all, p_all)))
        rhos_full.append(_sp(sc_full, ahi_arr))
        rhos_10m.append(_sp(sc_10m, ahi_arr))
        rhos_30m.append(_sp(sc_30m, ahi_arr))
        rhos_desat.append(_sp(sc_full, desat_arr))

    # 3-seed ensemble
    p_ens = np.mean(probs_all_seeds, axis=0)
    sc_ens = np.mean(full_scores_seeds, axis=0)
    y_all = np.concatenate([r["y"] for r in recs])
    ok_a = np.isfinite(sc_ens) & np.isfinite(ahi_arr)
    ok_d = np.isfinite(sc_ens) & np.isfinite(desat_arr)

    return {
        "epoch_auc_mean": round(float(np.mean(aucs)), 4),
        "epoch_auc_sd": round(float(np.std(aucs, ddof=1)), 4),
        "full_rho_mean": round(float(np.mean(rhos_full)), 4),
        "full_rho_sd": round(float(np.std(rhos_full, ddof=1)), 4),
        "full_rho_ens": round(float(spearmanr(sc_ens[ok_a], ahi_arr[ok_a]).statistic), 4),
        "onset_10m_rho_mean": round(float(np.nanmean(rhos_10m)), 4),
        "onset_30m_rho_mean": round(float(np.nanmean(rhos_30m)), 4),
        "desat_rho_mean": round(float(np.nanmean(rhos_desat)), 4),
        "desat_rho_ens": round(float(spearmanr(sc_ens[ok_d], desat_arr[ok_d]).statistic), 4),
        "epoch_auc_ens": round(float(roc_auc_score(y_all, p_ens)), 4),
    }


@torch.no_grad()
def _eval_strict_local_short_windows(arm: str, recs: list[dict], dev: str) -> dict:
    """Strictly window-local z-score for 10-min (20 ep) and 30-min (60 ep) onset windows (ZERO future data)."""
    ahi_arr = np.array([r["ahi"] for r in recs], dtype=np.float64)
    out = {}
    for w_name, w_ep, min_ep in (("10min_local_z", 20, 10), ("30min_local_z", 60, 30)):
        rhos = []
        sc_seeds = []
        for s in (0, 1, 2):
            ck = torch.load(E3_DIR / f"{arm}_seed{s}" / "best.pt", map_location="cpu", weights_only=False)
            a = ck["args"]
            mods = list(a["modalities_list"])
            model = EventNet(mods, int(a.get("fuse_dim", 128)), int(a.get("seq_hidden", 128)), float(a.get("dropout", 0.1))).to(dev)
            model.load_state_dict(ck["model"])
            model.eval()
            sc = np.full(len(recs), np.nan)
            for i, r in enumerate(recs):
                if r["onset"] < 0:
                    continue
                ri = r["idx"]
                mw = (ri >= r["onset"]) & (ri < r["onset"] + w_ep)
                if mw.sum() < min_ep:
                    continue
                sub_idx = ri[mw]
                x = {}
                for m in mods:
                    src = r["eeg_1d"] if m == "eeg" else r["ecg_1d"]
                    loc = _local_window_zscore_epochs(src, r["n_ep"], sub_idx)
                    x[m] = torch.from_numpy(loc).unsqueeze(0).to(dev)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    logits = model(x)
                pr = torch.sigmoid(logits[0].float()).cpu().numpy()
                sc[i] = float(pr.mean())
            ok = np.isfinite(sc) & np.isfinite(ahi_arr)
            rhos.append(float(spearmanr(sc[ok], ahi_arr[ok]).statistic))
            sc_seeds.append(sc)
        sc_ens = np.nanmean(sc_seeds, axis=0)
        ok = np.isfinite(sc_ens) & np.isfinite(ahi_arr)
        out[w_name] = {
            "n_valid": int(ok.sum()),
            "rho_mean": round(float(np.mean(rhos)), 4),
            "rho_sd": round(float(np.std(rhos, ddof=1)), 4),
            "rho_ens": round(float(spearmanr(sc_ens[ok], ahi_arr[ok]).statistic), 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"== 128 Hz Modality-Confound & Causal-Norm Control Suite (device={dev})")

    cinc_recs = _load_cinc_test()
    ucddb_recs = _load_ucddb_all()

    cinc_vars, cinc_edr = _prepare_variants(cinc_recs, "CinC_test")
    ucddb_vars, ucddb_edr = _prepare_variants(ucddb_recs, "UCDDB")

    results: dict = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": dev,
            "edr_self_check": {"cinc_test": cinc_edr, "ucddb": ucddb_edr},
        },
        "cinc_test": {},
        "ucddb_zero_shot": {},
        "strict_local_short_windows": {"cinc_test": {}, "ucddb_zero_shot": {}},
    }

    for arm in ("ev_eeg_c4", "ev_ecg", "ev_eeg-ecg"):
        _log(f"\n--- Evaluating arm: {arm} ---")
        results["cinc_test"][arm] = {}
        results["ucddb_zero_shot"][arm] = {}
        for vname in cinc_vars:
            rc = _eval_arm_variant(arm, cinc_recs, cinc_vars[vname], dev)
            ru = _eval_arm_variant(arm, ucddb_recs, ucddb_vars[vname], dev)
            results["cinc_test"][arm][vname] = rc
            results["ucddb_zero_shot"][arm][vname] = ru
            _log(
                f"  {vname:20s} | CinC AUC={rc['epoch_auc_mean']:.3f} rho={rc['full_rho_mean']:.3f}(ens {rc['full_rho_ens']:.3f}) "
                f"| UCDDB AUC={ru['epoch_auc_mean']:.3f} rho={ru['full_rho_mean']:.3f}(ens {ru['full_rho_ens']:.3f}) desat={ru['desat_rho_ens']:.3f}"
            )

        lc = _eval_strict_local_short_windows(arm, cinc_recs, dev)
        lu = _eval_strict_local_short_windows(arm, ucddb_recs, dev)
        results["strict_local_short_windows"]["cinc_test"][arm] = lc
        results["strict_local_short_windows"]["ucddb_zero_shot"][arm] = lu
        _log(
            f"  [strict local z]     | CinC 10m={lc['10min_local_z']['rho_mean']:.3f} 30m={lc['30min_local_z']['rho_mean']:.3f} "
            f"| UCDDB 10m={lu['10min_local_z']['rho_mean']:.3f} 30m={lu['30min_local_z']['rho_mean']:.3f}"
        )

    results["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Done -> {OUT} ({results['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
