#!/usr/bin/env python3
"""Single-Event Trial-by-Trial Ordering & Objective Airflow-Recovery Re-Anchoring.

Distinguishes aggregate/marginal temporal ordering from true within-event trial-locked ordering:
  1. Single-event (trial-by-trial) delta -> alpha ordering (no cross-event curve averaging):
     - All valid events, Dual-Responder events (BOTH delta surge > 1 dB AND alpha surge > 1 dB in the
       SAME event, directly refuting two-population mixture artifacts), and Clean-50% Dual-Responders;
     - Tested on BOTH 0.5-4.0 Hz and 1.0-4.0 Hz (strictly above respiration & slow drift) OLS-cleaned C4.
  2. Within-event trial-locking (paired vs trial-shuffled null within each night):
     - Within-subject Spearman correlation r(t_delta_i, t_alpha_i) across events (and partial r controlling
       event duration);
     - Paired lag dispersion (IQR / SD) vs trial-shuffled lag dispersion (tests Cov(t_delta, t_alpha) > 0).
  3. Objective Airflow-Recovery Inflection Re-Anchoring (scorer-annotation-free):
     - Defines t_flow_i = steepest rising slope of continuous 0.1-0.4 Hz airflow envelope in [-6, +8] s;
     - Measures t_delta - t_flow and t_alpha - t_flow directly relative to objective breath resumption,
       plus trial-by-trial correlations r(t_delta_i, t_flow_i) and r(t_alpha_i, t_flow_i).

Runs on Challenge 2018 (N=200 OLS-cleaned C4) and UCDDB (N=25 OLS-cleaned C4A1).
Output: results/fw_event_trial_ordering.json (atomic write).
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
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "src" / "data"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ucddb_loader as ul  # noqa: E402
from utils.stats import partial_spearman as _partial_spearman  # noqa: E402
from audit_event_locked_controls import (  # noqa: E402
    FS,
    H5_DIR,
    MULTI_DIR,
    RES,
    TIMES,
    UCDDB_DIR,
    _atomic_write_json,
    _band_power_1d,
    _build_prefix,
    _clean_1d,
    _extract_epochs_from_prefix,
    _ols_regress_out,
    _one_sample_stats,
)

OUT = RES / "fw_event_trial_ordering.json"

M_PRE = (TIMES >= -20) & (TIMES <= -4)
M_D_SURGE = (TIMES >= -6) & (TIMES <= 6)
M_A_SURGE = (TIMES >= 0) & (TIMES <= 10)
M_PEAK = (TIMES >= -10) & (TIMES <= 15)
PEAK_T = TIMES[M_PEAK]
M_FLOW_WIN = (TIMES >= -6) & (TIMES <= 8)
FLOW_T = TIMES[M_FLOW_WIN]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _resp_env_1d(x: np.ndarray, fs: float) -> np.ndarray:
    nyq = fs / 2.0
    sos = butter(3, [0.1 / nyq, min(0.4, nyq * 0.9) / nyq], btype="band", output="sos")
    y = sosfiltfilt(sos, x)
    n = len(y)
    nf = next_fast_len(n)
    return np.abs(hilbert(y, N=nf)[:n])


def _analyze_subject_trials(
    d_ep: np.ndarray,
    a_ep: np.ndarray,
    flow_ep: np.ndarray,
    durs: np.ndarray,
    clean50_mask: np.ndarray,
    rng: np.random.Generator,
) -> dict | None:
    n_ev = len(d_ep)
    if n_ev < 6:
        return None

    # Per-event peak times in [-10, +15] s
    t_d = PEAK_T[np.argmax(d_ep[:, M_PEAK], axis=1)]
    t_a = PEAK_T[np.argmax(a_ep[:, M_PEAK], axis=1)]
    lag = t_a - t_d

    # Per-event surge amplitudes
    d_sg = d_ep[:, M_D_SURGE].mean(axis=1) - d_ep[:, M_PRE].mean(axis=1)
    a_sg = a_ep[:, M_A_SURGE].mean(axis=1) - a_ep[:, M_PRE].mean(axis=1)
    dual_mask = (d_sg > 1.0) & (a_sg > 1.0)
    dual_clean_mask = dual_mask & clean50_mask

    # Objective airflow-recovery inflection time: steepest rising slope in [-6, +8] s
    # Smooth 3-s moving diff (flow[t+1] - flow[t-1]) / 2
    dflow = np.gradient(flow_ep, axis=1)
    t_flow = FLOW_T[np.argmax(dflow[:, M_FLOW_WIN], axis=1)]

    def _subset_metrics(mask: np.ndarray, min_k: int = 5) -> dict | None:
        if int(mask.sum()) < min_k:
            return None
        td_s = t_d[mask]
        ta_s = t_a[mask]
        lg_s = lag[mask]
        tf_s = t_flow[mask]
        du_s = durs[mask]
        not_tie = lg_s != 0
        frac_lt_all = float((lg_s > 0).mean())
        frac_lt_notie = float((lg_s[not_tie] > 0).mean()) if not_tie.any() else float("nan")

        # Trial-by-trial correlation r(t_d, t_a) & partial r controlling duration
        r_da = float(spearmanr(td_s, ta_s).statistic) if (np.std(td_s) > 0 and np.std(ta_s) > 0) else float("nan")
        pr_da = _partial_spearman(td_s, ta_s, du_s)
        r_df = float(spearmanr(td_s, tf_s).statistic) if (np.std(td_s) > 0 and np.std(tf_s) > 0) else float("nan")
        r_af = float(spearmanr(ta_s, tf_s).statistic) if (np.std(ta_s) > 0 and np.std(tf_s) > 0) else float("nan")

        # Paired vs Trial-Shuffled lag SD (50 shuffles)
        sd_paired = float(np.std(lg_s, ddof=1))
        shuf_sds = []
        shuf_fracs = []
        for _ in range(50):
            perm = rng.permutation(len(ta_s))
            lg_sh = ta_s[perm] - td_s
            shuf_sds.append(float(np.std(lg_sh, ddof=1)))
            nt = lg_sh != 0
            if nt.any():
                shuf_fracs.append(float((lg_sh[nt] > 0).mean()))
        sd_shuf = float(np.mean(shuf_sds))
        frac_shuf = float(np.mean(shuf_fracs)) if shuf_fracs else float("nan")

        return {
            "n_ev": int(mask.sum()),
            "frac_delta_lt_alpha_all": frac_lt_all,
            "frac_delta_lt_alpha_notie": frac_lt_notie,
            "frac_notie_minus_shuffled": frac_lt_notie - frac_shuf if np.isfinite(frac_lt_notie) and np.isfinite(frac_shuf) else float("nan"),
            "median_lag_s": float(np.median(lg_s)),
            "mean_lag_s": float(np.mean(lg_s)),
            "r_td_ta": r_da,
            "partial_r_td_ta_given_dur": pr_da,
            "sd_lag_paired_s": sd_paired,
            "sd_lag_shuffled_s": sd_shuf,
            "sd_reduction_shuf_minus_paired_s": sd_shuf - sd_paired,
            "median_td_minus_tflow_s": float(np.median(td_s - tf_s)),
            "median_ta_minus_tflow_s": float(np.median(ta_s - tf_s)),
            "median_tflow_s": float(np.median(tf_s)),
            "r_td_tflow": r_df,
            "r_ta_tflow": r_af,
        }

    return {
        "n_total": n_ev,
        "dual_frac": float(dual_mask.mean()),
        "all_events": _subset_metrics(np.ones(n_ev, dtype=bool), min_k=6),
        "dual_responders": _subset_metrics(dual_mask, min_k=5),
        "dual_responders_clean50": _subset_metrics(dual_clean_mask, min_k=5),
    }


def _process_cinc_one(args: tuple[str, dict, int]) -> tuple[str, dict | None]:
    rec, ev_rec, idx_r = args
    p_h5 = H5_DIR / f"{rec}.h5"
    p_mp = MULTI_DIR / f"{rec}.npy"
    if not p_h5.exists() or not p_mp.exists():
        return rec, None

    anchors, durs = [], []
    for k, v in ev_rec["events"].items():
        if not k.startswith("resp_"):
            continue
        for a0, b0 in v:
            dur = float(b0 - a0)
            if 10.0 <= dur <= 90.0:
                anchors.append(float(b0))
                durs.append(dur)
    if len(anchors) < 6:
        return rec, None

    try:
        with h5py.File(p_h5, "r") as f:
            c4 = _clean_1d(f["eeg"][:])
            resp = _clean_1d(f["resp"][:])
        arr = np.load(p_mp, mmap_mode="r")
        eog = _clean_1d(arr[:, 5, :])
        emg = _clean_1d(arr[:, 6, :])
    except Exception:
        return rec, None

    min_len = min(len(c4), len(resp), len(eog), len(emg))
    c4, resp, eog, emg = c4[:min_len], resp[:min_len], eog[:min_len], emg[:min_len]
    c4_ols, _ = _ols_regress_out(c4, [eog, emg])

    # Artifact score for clean50
    eog_ep, vids = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(eog, FS, 0.5, 4.0), FS), FS, anchors)
    if len(vids) < 6:
        return rec, None
    v_anc = [anchors[i] for i in vids]
    v_dur = np.asarray([durs[i] for i in vids], dtype=np.float64)
    emg_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(emg, FS, 15.0, 45.0), FS), FS, v_anc)
    sub_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4, FS, 0.1, 0.45), FS), FS, v_anc)

    def _z(v: np.ndarray) -> np.ndarray:
        s = float(np.std(v))
        return (v - float(np.mean(v))) / s if s > 1e-8 else np.zeros_like(v)

    m_peri = (TIMES >= -4) & (TIMES <= 6)
    art = np.maximum.reduce([
        _z(eog_ep[:, m_peri].mean(1) - eog_ep[:, M_PRE].mean(1)),
        _z(emg_ep[:, m_peri].mean(1) - emg_ep[:, M_PRE].mean(1)),
        _z(sub_ep[:, m_peri].mean(1) - sub_ep[:, M_PRE].mean(1)),
    ])
    clean50_mask = np.zeros(len(v_anc), dtype=bool)
    clean50_mask[np.argsort(art)[: max(3, int(round(0.50 * len(v_anc))))]] = True

    d05_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4_ols, FS, 0.5, 4.0), FS), FS, v_anc)
    d10_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4_ols, FS, 1.0, 4.0), FS), FS, v_anc)
    a_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4_ols, FS, 8.0, 13.0), FS), FS, v_anc)
    fl_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_resp_env_1d(resp, FS), FS), FS, v_anc)

    rng = np.random.default_rng(7000 + idx_r)
    return rec, {
        "delta_05_40": _analyze_subject_trials(d05_ep, a_ep, fl_ep, v_dur, clean50_mask, rng),
        "delta_10_40": _analyze_subject_trials(d10_ep, a_ep, fl_ep, v_dur, clean50_mask, rng),
    }


def _agg_trial_results(per_sub: list[dict], n_boot: int = 10000) -> dict:
    out = {}
    for band in ("delta_05_40", "delta_10_40"):
        out[band] = {"dual_frac_across_subjects": _one_sample_stats([r[band]["dual_frac"] for r in per_sub if r[band]], n_boot, 11)}
        for sub_k in ("all_events", "dual_responders", "dual_responders_clean50"):
            rows = [r[band][sub_k] for r in per_sub if r[band] and r[band][sub_k] is not None]
            if len(rows) < 5:
                out[band][sub_k] = {"n_subjects": len(rows)}
                continue
            d_agg = {
                "n_subjects": len(rows),
                "total_events": int(sum(x["n_ev"] for x in rows)),
            }
            for i, mk in enumerate([
                "frac_delta_lt_alpha_all",
                "frac_delta_lt_alpha_notie",
                "frac_notie_minus_shuffled",
                "median_lag_s",
                "mean_lag_s",
                "r_td_ta",
                "partial_r_td_ta_given_dur",
                "sd_lag_paired_s",
                "sd_lag_shuffled_s",
                "sd_reduction_shuf_minus_paired_s",
                "median_td_minus_tflow_s",
                "median_ta_minus_tflow_s",
                "median_tflow_s",
                "r_td_tflow",
                "r_ta_tflow",
            ]):
                vals = np.array([x[mk] for x in rows], dtype=np.float64)
                st = _one_sample_stats(vals, n_boot, 50 + i)
                # For frac_delta_lt_alpha_notie, also test against 0.50 chance!
                if mk == "frac_delta_lt_alpha_notie":
                    v = vals[np.isfinite(vals)] - 0.5
                    try:
                        st["p_vs_50pct"] = float(wilcoxon(v, zero_method="wilcox", alternative="two-sided").pvalue)
                    except Exception:
                        st["p_vs_50pct"] = 1.0
                d_agg[mk] = st
            out[band][sub_k] = d_agg
    return out


def _run_ucddb(n_boot: int = 10000) -> dict:
    recs = sorted(p.stem for p in UCDDB_DIR.glob("*.rec"))
    per_sub = []
    for idx_r, r in enumerate(recs):
        raw = ul.load_record(r, UCDDB_DIR)
        sigs, fss = raw["signals"], raw["fs"]
        if "C4A1" not in sigs or "Flow" not in sigs:
            continue
        c4 = _clean_1d(sigs["C4A1"])
        fs_e = float(fss["C4A1"])
        flow = _clean_1d(sigs["Flow"])
        fs_f = float(fss["Flow"])
        nuis = [_clean_1d(sigs[ch]) for ch in ("Lefteye", "RightEye", "EMG") if ch in sigs]
        c4_ols, _ = _ols_regress_out(c4, nuis)

        anchors, durs = [], []
        for ev in raw["events"]:
            if ev["type"] not in ul.RESP_TYPES:
                continue
            dur = float(ev["dur_s"]) if ev["dur_s"] is not None else 10.0
            if 10.0 <= dur <= 90.0:
                anchors.append(float(ev["onset_s"]) + dur)
                durs.append(dur)
        if len(anchors) < 6:
            continue

        d05_ep, vids = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4_ols, fs_e, 0.5, 4.0), fs_e), fs_e, anchors)
        if len(vids) < 6:
            continue
        v_anc = [anchors[i] for i in vids]
        fl_ep, vids_f = _extract_epochs_from_prefix(*_build_prefix(_resp_env_1d(flow, fs_f), fs_f), fs_f, v_anc)
        if len(vids_f) < 6:
            continue
        # Align to common valid events
        v_anc = [v_anc[i] for i in vids_f]
        v_dur = np.asarray([durs[vids[i]] for i in vids_f], dtype=np.float64)
        d05_ep = d05_ep[vids_f]
        d10_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4_ols, fs_e, 1.0, 4.0), fs_e), fs_e, v_anc)
        a_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4_ols, fs_e, 8.0, 13.0), fs_e), fs_e, v_anc)

        # Clean50 artifact mask
        m_peri = (TIMES >= -4) & (TIMES <= 6)
        sub_ep, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(c4, fs_e, 0.1, 0.45), fs_e), fs_e, v_anc)
        art_c = [sub_ep[:, m_peri].mean(1) - sub_ep[:, M_PRE].mean(1)]
        if "Lefteye" in sigs:
            fe = float(fss["Lefteye"])
            ee, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(_clean_1d(sigs["Lefteye"]), fe, 0.5, 4.0), fe), fe, v_anc)
            if len(ee) == len(v_anc):
                art_c.append(ee[:, m_peri].mean(1) - ee[:, M_PRE].mean(1))
        if "EMG" in sigs:
            fm = float(fss["EMG"])
            em, _ = _extract_epochs_from_prefix(*_build_prefix(_band_power_1d(_clean_1d(sigs["EMG"]), fm, 15.0, min(45.0, fm * 0.45)), fm), fm, v_anc)
            if len(em) == len(v_anc):
                art_c.append(em[:, m_peri].mean(1) - em[:, M_PRE].mean(1))

        def _z(v: np.ndarray) -> np.ndarray:
            s = float(np.std(v))
            return (v - float(np.mean(v))) / s if s > 1e-8 else np.zeros_like(v)

        art = np.maximum.reduce([_z(c) for c in art_c])
        clean50_mask = np.zeros(len(v_anc), dtype=bool)
        clean50_mask[np.argsort(art)[: max(3, int(round(0.50 * len(v_anc))))]] = True

        rng = np.random.default_rng(9000 + idx_r)
        per_sub.append({
            "delta_05_40": _analyze_subject_trials(d05_ep, a_ep, fl_ep, v_dur, clean50_mask, rng),
            "delta_10_40": _analyze_subject_trials(d10_ep, a_ep, fl_ep, v_dur, clean50_mask, rng),
        })
    return _agg_trial_results(per_sub, n_boot)


def _print_summary(tag: str, agg: dict) -> None:
    for band in ("delta_05_40", "delta_10_40"):
        df = agg[band]["dual_frac_across_subjects"]
        _log(f"  [{tag} {band}] dual-responder frac={df['mean']*100:.1f}%")
        for sub_k in ("all_events", "dual_responders", "dual_responders_clean50"):
            s = agg[band][sub_k]
            if s.get("n_subjects", 0) < 5:
                continue
            _log(
                f"    {sub_k:23s} N={s['n_subjects']:3d} ev={s['total_events']:5d} | "
                f"P(d<a|!=)={s['frac_delta_lt_alpha_notie']['mean']*100:5.1f}% (p50={s['frac_delta_lt_alpha_notie']['p_vs_50pct']:.2e}) | "
                f"med_lag={s['median_lag_s']['mean']:+.2f}s (p={s['median_lag_s']['p_wilcoxon']:.2e}) | "
                f"r(td,ta)={s['r_td_ta']['mean']:+.3f} (p={s['r_td_ta']['p_wilcoxon']:.2e}) | "
                f"pr|dur={s['partial_r_td_ta_given_dur']['mean']:+.3f} | "
                f"SD_red={s['sd_reduction_shuf_minus_paired_s']['mean']:+.3f}s (p={s['sd_reduction_shuf_minus_paired_s']['p_wilcoxon']:.2e}) | "
                f"td-tflow={s['median_td_minus_tflow_s']['mean']:+.2f}s ta-tflow={s['median_ta_minus_tflow_s']['mean']:+.2f}s "
                f"r(td,tf)={s['r_td_tflow']['mean']:+.3f} r(ta,tf)={s['r_ta_tflow']['mean']:+.3f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cinc", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    t0 = time.time()
    ev = json.loads((RES / "arousal_events.json").read_text(encoding="utf-8"))
    recs = sorted(ev)[: args.n_cinc]
    _log(f"== Single-Event Trial-by-Trial Ordering & Airflow-Recovery Re-Anchoring (CinC N={len(recs)}, UCDDB N=25) ==")

    per_cinc = []
    tasks = [(r, ev[r], i) for i, r in enumerate(recs)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_cinc_one, t) for t in tasks]
        done = 0
        for fu in as_completed(futs):
            done += 1
            _, r = fu.result()
            if r is not None:
                per_cinc.append(r)
            if done % 50 == 0 or done == len(tasks):
                _log(f"  CinC {done}/{len(tasks)} (valid={len(per_cinc)}, {time.time()-t0:.1f}s)")

    cinc_agg = _agg_trial_results(per_cinc, args.n_boot)
    _print_summary("CinC", cinc_agg)
    _log("== Running UCDDB (N=25)...")
    ucddb_agg = _run_ucddb(args.n_boot)
    _print_summary("UCDDB", ucddb_agg)

    out = {
        "meta": {"n_cinc_valid": len(per_cinc), "elapsed_s": round(time.time() - t0, 1)},
        "cinc": cinc_agg,
        "ucddb": ucddb_agg,
    }
    _atomic_write_json(OUT, out)
    _log(f"== Saved {OUT} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
