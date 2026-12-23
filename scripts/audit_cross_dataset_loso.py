#!/usr/bin/env python3
"""Cross-Dataset Performance Stability, Leave-One-Subject-Out (LOSO) External Stability,
and Multi-Parameter Sensitivity Analysis across Three Human Sleep Cohorts:
  - PhysioNet Challenge 2018 (n=994, test n=100)
  - ISRUC-Sleep Cohort I (n=100, State-Axis external validation)
  - UCDDB (n=25, Event-Axis & Micro-Event external clinical validation)

Part A — State-Axis Cross-Dataset Stability (CinC -> ISRUC n=100 zero-shot + 100-fold LOSO):
  Evaluates all 3 seeds of e1_eeg, e1_eeg-resp, e1_eeg-ecg, e1_eeg-ecg-resp, e1_CAF, e1_E3SHUF
  zero-shot on all 100 ISRUC subjects, computing per-subject accuracy, IQR, p10 worst-decile,
  paired TOST (+-0.5 / +-1.0 pts), JZS BF01, and 100-fold LOSO jackknife stability.

Part B — Event & Micro-Event 25-Fold LOSO External Stability (UCDDB n=25):
  Exact 25-fold drop-1-subject jackknife across:
    1. Event-locked cascade (alpha_pre suppression & anchor-free t_alpha - t_delta lag, All AASM & Arousal+)
    2. 1 Hz surrogate attribution & coupling redundancy (Uni+DFA vs Uni+DFA+Real)
    3. 128 Hz EventNet zero-shot ensembles (EEG(C4), EEG+ECG, Chest, EEG+Airflow; AHI rho, AUROC15, SpO2 rho)
  Reports full estimate, LOSO [min, median, max], Jackknife SE, max single-subject influence, and % folds p<0.05.

Part C — Sensitivity Sweeps:
  TOST SESOI bounds (+-0.3, +-0.5, +-1.0 pts), UCDDB AHI cutoffs (5, 15, 30), overlap (>0s vs >=15s),
  and event-locked min_events (>=1, >=3, >=5, >=10) & duration bounds ([10,60], [10,90], [15,90] s).

Output: results/fw_cross_dataset_loso.json (atomic write).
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
from scipy.stats import spearmanr, t as tdist, wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "data"))

import eval_ucddb_zero_shot as e4mod  # noqa: E402
import eval_overnight_ahi_coupling as e2mod  # noqa: E402
import train_sleep_staging as ts  # noqa: E402
import ucddb_loader as ul  # noqa: E402
from audit_event_locked_causal import TIMES, _band_power_1d, _clean_1d, _to_1hz_centered  # noqa: E402
from audit_statistical_equivalence import jzs_bf01, paired_tost_bf  # noqa: E402
from train_event_detector import EPOCH_N, EventNet, load_ahi_and_spo2  # noqa: E402

RES = ROOT / "results"
ISRUC_DIR = ROOT / "data" / "processed" / "isruc_epoch" / "train"
STAGE_DIR = RES / "stage_e1"
E3_DIR = RES / "event_e3"
CACHE = RES / "_cache"
OUT = RES / "fw_cross_dataset_loso.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def loso_summary(full_val: float, fold_vals: np.ndarray, p_vals: np.ndarray | None = None) -> dict:
    fv = np.asarray(fold_vals, dtype=np.float64)
    n = len(fv)
    mu_j = float(fv.mean())
    jk_se = float(math.sqrt((n - 1.0) / n * np.sum((fv - mu_j) ** 2)))
    max_inf = float(np.max(np.abs(fv - full_val)))
    d = {
        "n_folds": int(n),
        "full_est": round(float(full_val), 4),
        "loso_min": round(float(fv.min()), 4),
        "loso_median": round(float(np.median(fv)), 4),
        "loso_max": round(float(fv.max()), 4),
        "jackknife_se": round(jk_se, 4),
        "max_single_subject_influence": round(max_inf, 4),
    }
    if p_vals is not None:
        pv = np.asarray(p_vals, dtype=np.float64)
        d["folds_p_lt_005"] = f"{int((pv < 0.05).sum())}/{n}"
        d["pct_folds_p_lt_005"] = round(100.0 * float((pv < 0.05).mean()), 1)
    return d


@torch.no_grad()
def eval_isruc_zero_shot_and_loso(dev: str) -> dict:
    """Evaluate 6 StageNet arms (x3 seeds) zero-shot on all 100 ISRUC subjects + 100-fold LOSO."""
    files = sorted(ISRUC_DIR.glob("*.h5"))
    _log(f"== Part A: ISRUC-Sleep Cohort I Zero-Shot Staging & 100-Fold LOSO (n={len(files)})...")
    recs = []
    for p in files:
        with h5py.File(p, "r") as f:
            keep = f["keep"][:].astype(bool)
            stage = f["stage"][:].astype(np.int8)
            idx = np.flatnonzero(keep & (stage >= 0))
            if len(idx) < 10:
                continue
            recs.append({
                "id": p.stem,
                "x": {m: torch.from_numpy(np.ascontiguousarray(f[m][:][idx], dtype=np.float32)) for m in ("eeg", "ecg", "resp")},
                "y": stage[idx].astype(np.int64),
            })
    _log(f"   Loaded {len(recs)} valid ISRUC subjects.")

    arm_prefixes = {
        "EEG (C4)": "e1_eeg_a1init",
        "EEG + Resp": "e1_eeg-resp_a1init",
        "EEG + ECG": "e1_eeg-ecg_a1init",
        "EEG + ECG + Resp": "e1_eeg-ecg-resp_a1init",
        "CAF (Gate)": "e1_CAF_a1init",
        "Phase-Shuf.": "e1_E3SHUF_a1init",
    }

    per_arm = {}
    subj_accs = {}

    for name, pref in arm_prefixes.items():
        seed_accs, seed_mf1s, seed_kappas = [], [], []
        seed_subj_mat = []
        for s in (0, 1, 2):
            ck = torch.load(STAGE_DIR / f"{pref}_seed{s}" / "best.pt", map_location="cpu", weights_only=False)
            a = ck["args"]
            mods = list(a["modalities"]) if isinstance(a["modalities"], (list, tuple)) else a["modalities"].split(",")
            model = ts.StageNet(
                mods=mods,
                fuse_dim=int(a.get("fuse_dim", 128)),
                seq_hidden=int(a.get("seq_hidden", 128)),
                dropout=float(a.get("dropout", 0.1)),
                fusion=str(a.get("fusion", "concat")),
                fusion_residual=bool(a.get("fusion_residual", False)),
                crf=bool(a.get("crf", False)),
                eeg_multiscale=bool(a.get("eeg_multiscale", False)),
                caf=bool(a.get("caf", False)),
                caf_aux=bool(a.get("caf_aux", False)),
                eeg_ch=int(a.get("eeg_ch", 1)),
                event_aux=bool(a.get("event_aux", False)),
            ).to(dev)
            model.load_state_dict(ck["model"])
            model.eval()

            ys_all, ps_all, s_acc = [], [], []
            for r in recs:
                xb = {m: r["x"][m].unsqueeze(0).to(dev) for m in mods}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    logits = model(xb)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                pred = logits[0].argmax(dim=-1).cpu().numpy()
                ys_all.append(r["y"]); ps_all.append(pred)
                s_acc.append(float((pred == r["y"]).mean()) * 100.0)
            y_cat, p_cat = np.concatenate(ys_all), np.concatenate(ps_all)
            seed_accs.append(float((p_cat == y_cat).mean()) * 100.0)
            seed_mf1s.append(float(f1_score(y_cat, p_cat, average="macro")))
            seed_kappas.append(float(cohen_kappa_score(y_cat, p_cat)))
            seed_subj_mat.append(s_acc)

        mean_subj = np.mean(seed_subj_mat, axis=0)  # (n_subj,)
        subj_accs[name] = mean_subj
        per_arm[name] = {
            "n_subjects": int(len(recs)),
            "acc_mean": round(float(np.mean(seed_accs)), 3),
            "acc_sd": round(float(np.std(seed_accs, ddof=1)), 3),
            "mf1_mean": round(float(np.mean(seed_mf1s)), 4),
            "kappa_mean": round(float(np.mean(seed_kappas)), 4),
            "subj_mean_acc": round(float(mean_subj.mean()), 3),
            "subj_iqr": [round(float(np.percentile(mean_subj, 25)), 2), round(float(np.percentile(mean_subj, 75)), 2)],
            "subj_p10_floor": round(float(np.percentile(mean_subj, 10)), 2),
        }
        _log(f"  [ISRUC 0-shot] {name:18s}: acc={per_arm[name]['acc_mean']:.2f}±{per_arm[name]['acc_sd']:.2f}% mF1={per_arm[name]['mf1_mean']:.4f} IQR={per_arm[name]['subj_iqr']} p10={per_arm[name]['subj_p10_floor']:.1f}%")

    # Paired comparisons + TOST + BF01 + 100-fold LOSO on ISRUC
    paired = {}
    for cname, a_nm, b_nm in (
        ("Resp_vs_EEG", "EEG + Resp", "EEG (C4)"),
        ("ECG_vs_EEG", "EEG + ECG", "EEG (C4)"),
        ("Tri_vs_EEG", "EEG + ECG + Resp", "EEG (C4)"),
        ("CAF_vs_Baseline", "CAF (Gate)", "EEG + Resp"),
        ("Shuf_vs_Baseline", "Phase-Shuf.", "EEG + Resp"),
    ):
        diff = subj_accs[a_nm] - subj_accs[b_nm]
        eq = paired_tost_bf(diff, bounds=(0.3, 0.5, 1.0))
        # 100-fold LOSO on mean diff and TOST(+-1.0)
        n = len(diff)
        f_means = np.array([float(np.delete(diff, i).mean()) for i in range(n)])
        f_tost10 = []
        for i in range(n):
            d_i = np.delete(diff, i)
            se_i = d_i.std(ddof=1) / math.sqrt(n - 1)
            mu_i = d_i.mean()
            p_lo = float(1.0 - tdist.cdf((mu_i + 1.0) / se_i, n - 2))
            p_hi = float(tdist.cdf((mu_i - 1.0) / se_i, n - 2))
            f_tost10.append(max(p_lo, p_hi))
        eq["loso_delta"] = loso_summary(float(diff.mean()), f_means, np.asarray(f_tost10))
        paired[cname] = eq
        _log(f"    [ISRUC pair] {cname:18s}: Δ={eq['mean']:+.3f} 90%CI={eq['ci90']} p_wilc={eq['p_wilcoxon']:.4f} "
             f"TOST(±1.0)={eq['tost']['pm_1.0']['p_tost']:.4f} BF01={eq['bf01']:.2f} | LOSO=[{eq['loso_delta']['loso_min']:+.3f}, {eq['loso_delta']['loso_max']:+.3f}]")

    # Fine-tuned ISRUC reference
    ft_accs = []
    for s in (0, 1, 2):
        p_ft = STAGE_DIR / f"isruc_FT_seed{s}" / "eval_test.json"
        if p_ft.exists():
            d = json.loads(p_ft.read_text(encoding="utf-8"))
            ft_accs.append(d["test_metrics"]["accuracy"] * 100.0)

    return {
        "zero_shot_arms": per_arm,
        "paired_and_loso": paired,
        "finetuned_ref_acc_mean": round(float(np.mean(ft_accs)), 3) if ft_accs else None,
        "finetuned_ref_acc_sd": round(float(np.std(ft_accs, ddof=1)), 3) if len(ft_accs) > 1 else None,
    }


def eval_ucddb_loso_and_sensitivity(dev: str) -> dict:
    """25-fold LOSO external stability on UCDDB across event-locked, 1 Hz coupling, and 128 Hz EventNet + sensitivity sweeps."""
    _log("== Part B: UCDDB (n=25) 25-Fold LOSO External Stability & Sensitivity Sweeps...")
    rec_ids = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    ucddb = e4mod.load_all_ucddb(rec_ids)
    ahi_u = np.array([d["ahi_tst"] for d in ucddb], dtype=np.float64)
    desat_u = np.array([d["desat_burden"] for d in ucddb], dtype=np.float64)
    n = len(ucddb)

    # 1. Event-locked per-subject vectors on UCDDB (All AASM & Arousal+, plus sensitivity sweeps)
    m_pre = (TIMES >= -20.0) & (TIMES <= -4.0)
    m_post_a = (TIMES >= 0.0) & (TIMES <= 8.0)
    m_peak = (TIMES >= -12.0) & (TIMES <= 12.0)
    t_ctx = TIMES[m_peak]

    ev_sens = {}
    ucd_raw_cache = []
    for rec_id in rec_ids:
        raw = ul.load_record(rec_id, e4mod.UCDDB_DIR)
        sigs, fss = raw["signals"], raw["fs"]
        eeg = _clean_1d(sigs["C4A1"])
        fs_e = float(fss["C4A1"])
        d_zp = _band_power_1d(eeg, fs_e, 0.5, 4.0, causal=False, is_env=False)
        a_zp = _band_power_1d(eeg, fs_e, 8.0, 13.0, causal=False, is_env=False)
        ucd_raw_cache.append((rec_id, raw["events"], d_zp, a_zp, fs_e))

    def compute_ucd_ev_vectors(dur_lo: float, dur_hi: float, min_ev: int):
        a_pre_all, lag_all, a_pre_pos, lag_pos = [], [], [], []
        for _rid, evs, d_zp, a_zp, fs_e in ucd_raw_cache:
            anc = [float(e["onset_s"]) + float(e["dur_s"]) for e in evs
                   if e["type"] in ul.RESP_TYPES and e["dur_s"] is not None and dur_lo <= float(e["dur_s"]) <= dur_hi]
            if len(anc) < min_ev:
                continue
            dd, vid = _to_1hz_centered(d_zp, fs_e, anc, causal_window=False)
            if len(vid) < min_ev:
                continue
            aa, _ = _to_1hz_centered(a_zp, fs_e, [anc[i] for i in vid], causal_window=False)
            md, ma = np.median(dd, axis=0), np.median(aa, axis=0)
            a_pre_all.append(float(ma[m_pre].mean()))
            lag_all.append(float(t_ctx[int(np.argmax(ma[m_peak]))] - t_ctx[int(np.argmax(md[m_peak]))]))
            pos = (aa[:, m_post_a].mean(axis=1) - aa[:, m_pre].mean(axis=1)) > 1.0
            if pos.sum() >= min_ev:
                mdp, map_ = np.median(dd[pos], axis=0), np.median(aa[pos], axis=0)
                a_pre_pos.append(float(map_[m_pre].mean()))
                lag_pos.append(float(t_ctx[int(np.argmax(map_[m_peak]))] - t_ctx[int(np.argmax(mdp[m_peak]))]))
        return np.asarray(a_pre_all), np.asarray(lag_all), np.asarray(a_pre_pos), np.asarray(lag_pos)

    a_all, l_all, a_pos, l_pos = compute_ucd_ev_vectors(10.0, 90.0, 3)

    def _vec_loso(v: np.ndarray) -> dict:
        nv = len(v)
        f_m = np.array([float(np.delete(v, i).mean()) for i in range(nv)])
        f_p = np.array([float(wilcoxon(np.delete(v, i), zero_method="wilcox", alternative="two-sided").pvalue) for i in range(nv)])
        return loso_summary(float(v.mean()), f_m, f_p)

    ev_loso = {
        "all_aasm_alpha_pre_db": _vec_loso(a_all),
        "all_aasm_lag_s": _vec_loso(l_all),
        "arousal_pos_alpha_pre_db": _vec_loso(a_pos),
        "arousal_pos_lag_s": _vec_loso(l_pos),
    }
    for k, v in ev_loso.items():
        _log(f"  [UCDDB LOSO Ev] {k:26s}: full={v['full_est']:+.3f} LOSO=[{v['loso_min']:+.3f}, {v['loso_max']:+.3f}] p<0.05={v['folds_p_lt_005']}")

    # Event-locked sensitivity sweep (duration & min_events)
    for label, dlo, dhi, mev in (
        ("dur_10_60_min3", 10.0, 60.0, 3),
        ("dur_10_90_min1", 10.0, 90.0, 1),
        ("dur_10_90_min5", 10.0, 90.0, 5),
        ("dur_10_90_min10", 10.0, 90.0, 10),
        ("dur_15_90_min3", 15.0, 90.0, 3),
    ):
        aa, la, ap, lp = compute_ucd_ev_vectors(dlo, dhi, mev)
        ev_sens[label] = {
            "n_subj": int(len(aa)),
            "alpha_pre_mean": round(float(aa.mean()), 4),
            "alpha_pre_p": round(float(wilcoxon(aa).pvalue), 5),
            "lag_all_mean": round(float(la.mean()), 4),
            "lag_all_p": round(float(wilcoxon(la).pvalue), 5),
            "lag_pos_mean": round(float(lp.mean()), 4) if len(lp) >= 5 else None,
        }

    # 2. 1 Hz Coupling Zero-Shot LOSO on UCDDB
    z2 = np.load(CACHE / "e2_sensor_coupling_994.npz", allow_pickle=False)
    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    sp_map = {r: k for k in ("train", "val", "test") for r in splits[k]}
    sp_arr = np.array([sp_map.get(r, "") for r in list(z2["recs"])])
    ahi_map, _ = load_ahi_and_spo2(RES)
    ahi_c = np.array([ahi_map.get(r, np.nan) for r in list(z2["recs"])], dtype=np.float64)
    U_c, Cr_c = z2["uni"][:, 3, :].astype(np.float64), z2["cr"][:, 3, :].astype(np.float64)

    U_u = np.full((n, e2mod.N_UNI), np.nan)
    Cr_u = np.full((n, e2mod.N_COUP), np.nan)
    for i, d in enumerate(ucddb):
        blks = e2mod.window_blocks(d["series"], d["spo2_base"], d["onset"], d["L_sec"])
        U_u[i], Cr_u[i], _ = blks["full"]

    groups = e2mod.ATTR_SETS["Full_PSG"]
    u_si = e4mod._scale_inv_uni_cols(groups, True)
    cc = e4mod._coup_cols(groups)
    ok_s = np.isfinite(ahi_c) & np.isfinite(U_c[:, u_si]).all(1) & np.isfinite(Cr_c[:, cc]).all(1)
    tr_s, va_s = ok_s & (sp_arr == "train"), ok_s & (sp_arr == "val")

    from audit_association_redundancy import _fit_ridge_eval
    pu = _fit_ridge_eval(U_c[tr_s][:, u_si], np.log1p(ahi_c[tr_s]), U_c[va_s][:, u_si], np.log1p(ahi_c[va_s]), U_u[:, u_si])
    pc = _fit_ridge_eval(Cr_c[tr_s][:, cc], np.log1p(ahi_c[tr_s]), Cr_c[va_s][:, cc], np.log1p(ahi_c[va_s]), Cr_u[:, cc])
    puc = _fit_ridge_eval(np.hstack([U_c[tr_s][:, u_si], Cr_c[tr_s][:, cc]]), np.log1p(ahi_c[tr_s]),
                          np.hstack([U_c[va_s][:, u_si], Cr_c[va_s][:, cc]]), np.log1p(ahi_c[va_s]),
                          np.hstack([U_u[:, u_si], Cr_u[:, cc]]))

    def _rho_loso(pred, target):
        full_r = float(spearmanr(pred, target).statistic)
        f_r = np.array([float(spearmanr(np.delete(pred, i), np.delete(target, i)).statistic) for i in range(n)])
        f_p = np.array([float(spearmanr(np.delete(pred, i), np.delete(target, i)).pvalue) for i in range(n)])
        return loso_summary(full_r, f_r, f_p)

    e2_loso = {
        "uni_dfa_rho": _rho_loso(pu, ahi_u),
        "coupling_real_only_rho": _rho_loso(pc, ahi_u),
        "uni_plus_real_rho": _rho_loso(puc, ahi_u),
        "delta_cpl_over_uni": loso_summary(
            float(spearmanr(puc, ahi_u).statistic - spearmanr(pu, ahi_u).statistic),
            np.array([float(spearmanr(np.delete(puc, i), np.delete(ahi_u, i)).statistic - spearmanr(np.delete(pu, i), np.delete(ahi_u, i)).statistic) for i in range(n)]),
        ),
    }
    _log(f"  [UCDDB LOSO 1Hz] Uni+DFA ρ={e2_loso['uni_dfa_rho']['full_est']:.3f} [{e2_loso['uni_dfa_rho']['loso_min']:.3f}, {e2_loso['uni_dfa_rho']['loso_max']:.3f}] | "
         f"Δcpl={e2_loso['delta_cpl_over_uni']['full_est']:+.3f} [{e2_loso['delta_cpl_over_uni']['loso_min']:+.3f}, {e2_loso['delta_cpl_over_uni']['loso_max']:+.3f}]")

    # 3. 128 Hz EventNet Zero-Shot 3-Seed Ensemble LOSO + AHI cutoff sensitivity (5/15/30)
    e3_loso = {}
    e3_cutoffs = {}
    for arm in ("ev_eeg_c4", "ev_eeg-ecg", "ev_chest", "ev_eeg-resp"):
        sc_seeds = []
        for s in (0, 1, 2):
            ck = torch.load(E3_DIR / f"{arm}_seed{s}" / "best.pt", map_location="cpu", weights_only=False)
            a = ck["args"]
            mods = list(a["modalities_list"])
            model = EventNet(mods, int(a.get("fuse_dim", 128)), int(a.get("seq_hidden", 128)), float(a.get("dropout", 0.1))).to(dev)
            model.load_state_dict(ck["model"])
            model.eval()
            sc = np.full(n, np.nan)
            with torch.no_grad():
                for i, d in enumerate(ucddb):
                    x = {m: d["x"][m].unsqueeze(0).to(dev) for m in mods}
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                        logits = model(x)
                    pr = torch.sigmoid(logits[0].float()).cpu().numpy()
                    sc[i] = float(pr[d["raw_idx"] >= d["onset"]].mean())
            sc_seeds.append(sc)
        sc_ens = np.mean(sc_seeds, axis=0)
        e3_loso[arm] = {
            "ahi_rho": _rho_loso(sc_ens, ahi_u),
            "desat_rho": _rho_loso(sc_ens, desat_u),
            "au15": loso_summary(
                float(roc_auc_score((ahi_u >= 15.0).astype(int), sc_ens)),
                np.array([float(roc_auc_score((np.delete(ahi_u, i) >= 15.0).astype(int), np.delete(sc_ens, i))) for i in range(n)]),
            ),
        }
        e3_cutoffs[arm] = {
            f"auroc_ge{c}": round(float(roc_auc_score((ahi_u >= c).astype(int), sc_ens)), 4)
            for c in (5, 15, 30)
        }
        _log(f"  [UCDDB LOSO 128Hz] {arm:12s}: AHI ρ={e3_loso[arm]['ahi_rho']['full_est']:.3f} [{e3_loso[arm]['ahi_rho']['loso_min']:.3f}, {e3_loso[arm]['ahi_rho']['loso_max']:.3f}] "
             f"p<0.05={e3_loso[arm]['ahi_rho']['folds_p_lt_005']} | AU(5/15/30)={e3_cutoffs[arm]}")

    return {
        "event_locked_loso": ev_loso,
        "event_locked_sensitivity": ev_sens,
        "e2_1hz_loso": e2_loso,
        "e3_128hz_loso": e3_loso,
        "e3_ahi_cutoff_sensitivity": e3_cutoffs,
    }


def main() -> None:
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    isruc_res = eval_isruc_zero_shot_and_loso(dev)
    ucddb_res = eval_ucddb_loso_and_sensitivity(dev)

    out = {
        "meta": {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev, "elapsed_s": round(time.time() - t0, 1)},
        "isruc_state_axis_stability": isruc_res,
        "ucddb_event_axis_stability": ucddb_res,
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Cross-dataset LOSO audit done -> {OUT} ({out['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
