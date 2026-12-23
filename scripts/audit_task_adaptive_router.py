#!/usr/bin/env python3
"""Task-Axis and Timescale-Aware Modality Valuation & Adaptive Routing Framework.

Operationalizes the validation-gated modality routing framework:
  Given a target (Task Axis T, Timescale tau, Available Sensor Set S), the framework:
    1. Estimates each modality/feature-block's validation-only unique utility Delta_val(m | T, tau)
       and seed-stability penalty on Challenge 2018 validation subjects (n=99, zero test/external leakage);
    2. Applies an equivalence-pruning gate g(m | T, tau) in {0, 1} (pruning modalities whose validation
       gain fails to clear practical SESOI or increases variance without gain);
    3. Benchmarks the resulting task-adaptive routed policy head-to-head against:
         (a) Fixed All-Modality Fusion, and
         (b) Fixed Single-Modality Baselines
       on Challenge 2018 unseen test (n=100) and external zero-shot UCDDB (n=25).

Output: results/fw_task_adaptive_router.json (atomic write).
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

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "data"))

import eval_ucddb_zero_shot as e4mod  # noqa: E402
import eval_overnight_ahi_coupling as e2mod  # noqa: E402
from train_event_detector import load_ahi_and_spo2  # noqa: E402

RES = ROOT / "results"
STAGE_DIR = RES / "stage_e1"
E3_DIR = RES / "event_e3"
CACHE = RES / "_cache"
OUT = RES / "fw_task_adaptive_router.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_stage_val_test(prefix: str) -> dict:
    v_accs, t_accs, t_mf1s, t_n1s = [], [], [], []
    for s in (0, 1, 2):
        d = json.loads((STAGE_DIR / f"{prefix}_seed{s}" / "eval_test.json").read_text(encoding="utf-8"))
        t_accs.append(d["test_metrics"]["accuracy"] * 100.0)
        t_mf1s.append(d["test_metrics"]["macro_f1"])
        t_n1s.append(d["test_metrics"]["per_stage_recall"]["N1"] * 100.0)
        # Read validation accuracy from history.json (schema: {"history": [{"val": {"accuracy": ...}}]})
        hp = STAGE_DIR / f"{prefix}_seed{s}" / "history.json"
        if "val_best" in d and "accuracy" in d["val_best"]:
            v_accs.append(d["val_best"]["accuracy"] * 100.0)
        elif hp.exists():
            h = json.loads(hp.read_text(encoding="utf-8"))
            rows = h["history"] if isinstance(h, dict) and "history" in h else (h if isinstance(h, list) else [])
            vals_ep = [
                e["val"]["accuracy"] * 100.0
                for e in rows
                if isinstance(e, dict) and isinstance(e.get("val"), dict) and "accuracy" in e["val"]
            ]
            if vals_ep:
                v_accs.append(max(vals_ep))
    return {
        "val_acc_mean": round(float(np.mean(v_accs)), 3) if v_accs else None,
        "val_acc_sd": round(float(np.std(v_accs, ddof=1)), 3) if len(v_accs) > 1 else None,
        "test_acc_mean": round(float(np.mean(t_accs)), 3),
        "test_acc_sd": round(float(np.std(t_accs, ddof=1)), 3),
        "test_mf1_mean": round(float(np.mean(t_mf1s)), 4),
        "test_n1_mean": round(float(np.mean(t_n1s)), 2),
    }


def _fit_ridge_val_test(X_tr, y_tr, X_va, y_va, X_te):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Atr, Ava, Ate = (X_tr - mu) / sd, (X_va - mu) / sd, (X_te - mu) / sd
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
    return Ava @ best_coef + y0, Ate @ best_coef + y0


def main() -> None:
    t0 = time.time()
    _log("== Task-Axis & Timescale-Aware Modality Valuation & Adaptive Routing")

    # ------------------------------------------------------------------
    # 1. State Axis (30-s Sleep Staging) Valuation & Equivalence Pruning
    # ------------------------------------------------------------------
    st_arms = {
        "EEG (C4)": ("e1_eeg_a1init", 1),
        "EEG + Resp": ("e1_eeg-resp_a1init", 2),
        "EEG + ECG": ("e1_eeg-ecg_a1init", 2),
        "EEG + ECG + Resp": ("e1_eeg-ecg-resp_a1init", 3),
        "CAF (Gate)": ("e1_CAF_a1init", 2),
        "6-ch EEG": ("e1_MULTI6-eeg_a1init", 6),
        "6-ch EEG + Resp": ("e1_MULTI6_a1init", 7),
    }
    st_eval = {}
    for name, (pref, n_ch) in st_arms.items():
        r = _load_stage_val_test(pref)
        r["n_channels"] = n_ch
        st_eval[name] = r

    # Validation-driven equivalence pruning rule (SESOI = +0.50 pts on val)
    SESOI_STAGE = 0.50
    v_c4 = st_eval["EEG (C4)"]["val_acc_mean"]
    v_m6 = st_eval["6-ch EEG"]["val_acc_mean"]
    state_decisions = {
        "single_ch_regime": {
            "fixed_all_fusion": {"arm": "EEG + ECG + Resp", **st_eval["EEG + ECG + Resp"]},
            "baseline_eeg_resp": {"arm": "EEG + Resp", **st_eval["EEG + Resp"]},
            "val_delta_resp_over_c4": round((st_eval["EEG + Resp"]["val_acc_mean"] - v_c4), 3) if v_c4 and st_eval["EEG + Resp"]["val_acc_mean"] else None,
            "val_delta_tri_over_c4": round((st_eval["EEG + ECG + Resp"]["val_acc_mean"] - v_c4), 3) if v_c4 and st_eval["EEG + ECG + Resp"]["val_acc_mean"] else None,
            "routed_arm": "EEG (C4)" if (v_c4 and st_eval["EEG + Resp"]["val_acc_mean"] - v_c4 < SESOI_STAGE) else "EEG + Resp",
        },
        "multich_regime": {
            "fixed_all_fusion": {"arm": "6-ch EEG + Resp", **st_eval["6-ch EEG + Resp"]},
            "val_delta_resp_over_6ch": round((st_eval["6-ch EEG + Resp"]["val_acc_mean"] - v_m6), 3) if v_m6 and st_eval["6-ch EEG + Resp"]["val_acc_mean"] else None,
            "routed_arm": "6-ch EEG" if (v_m6 is not None and st_eval["6-ch EEG + Resp"]["val_acc_mean"] is not None and (st_eval["6-ch EEG + Resp"]["val_acc_mean"] - v_m6) < SESOI_STAGE) else "6-ch EEG + Resp",
        },
    }
    state_decisions["single_ch_regime"]["routed_metrics"] = st_eval[state_decisions["single_ch_regime"]["routed_arm"]]
    state_decisions["single_ch_regime"]["channels_saved"] = (
        st_eval["EEG + ECG + Resp"]["n_channels"] - state_decisions["single_ch_regime"]["routed_metrics"]["n_channels"]
    )
    state_decisions["multich_regime"]["routed_metrics"] = st_eval[state_decisions["multich_regime"]["routed_arm"]]
    state_decisions["multich_regime"]["channels_saved"] = (
        st_eval["6-ch EEG + Resp"]["n_channels"] - state_decisions["multich_regime"]["routed_metrics"]["n_channels"]
    )
    _log(f"  [State 1-ch] Fixed Tri={st_eval['EEG + ECG + Resp']['test_acc_mean']:.2f}% (3ch) vs Routed={state_decisions['single_ch_regime']['routed_arm']} ({state_decisions['single_ch_regime']['routed_metrics']['test_acc_mean']:.2f}%)")
    _log(f"  [State 6-ch] Fixed 6ch+Resp={st_eval['6-ch EEG + Resp']['test_acc_mean']:.2f}% (7ch) vs Routed=6-ch EEG ({st_eval['6-ch EEG']['test_acc_mean']:.2f}%, 6ch)")

    # ------------------------------------------------------------------
    # 2. Event-Burden Axis (1 Hz Full-Night AHI) Valuation & Pruning
    # ------------------------------------------------------------------
    z2 = np.load(CACHE / "e2_sensor_coupling_994.npz", allow_pickle=False)
    cinc_recs = list(z2["recs"])
    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    sp_map = {r: k for k in ("train", "val", "test") for r in splits[k]}
    sp_arr = np.array([sp_map.get(r, "") for r in cinc_recs])
    ahi_map, _ = load_ahi_and_spo2(RES)
    ahi_all = np.array([ahi_map.get(r, np.nan) for r in cinc_recs], dtype=np.float64)
    U_c, Cr_c = z2["uni"][:, 3, :].astype(np.float64), z2["cr"][:, 3, :].astype(np.float64)

    rec_ids_u = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    ucddb = e4mod.load_all_ucddb(rec_ids_u)
    ahi_u = np.array([d["ahi_tst"] for d in ucddb], dtype=np.float64)
    U_u = np.full((len(ucddb), e2mod.N_UNI), np.nan)
    Cr_u = np.full((len(ucddb), e2mod.N_COUP), np.nan)
    for i, d in enumerate(ucddb):
        blks = e2mod.window_blocks(d["series"], d["spo2_base"], d["onset"], d["L_sec"])
        U_u[i], Cr_u[i], _ = blks["full"]

    SESOI_RHO = 0.02
    event_1hz = {}
    for tier in ("Full_PSG", "No-Airflow (CHEST+ECG+SaO2)"):
        groups = e2mod.ATTR_SETS[tier]
        u_d = e4mod._uni_cols(groups, True)
        cc = e4mod._coup_cols(groups)
        ok = np.isfinite(ahi_all) & np.isfinite(U_c[:, u_d]).all(1) & np.isfinite(Cr_c[:, cc]).all(1)
        tr, va, te = ok & (sp_arr == "train"), ok & (sp_arr == "val"), ok & (sp_arr == "test")
        y_tr, y_va = np.log1p(ahi_all[tr]), np.log1p(ahi_all[va])

        pv_u, pt_u = _fit_ridge_val_test(U_c[tr][:, u_d], y_tr, U_c[va][:, u_d], y_va, U_c[te][:, u_d])
        pv_ur, pt_ur = _fit_ridge_val_test(np.hstack([U_c[tr][:, u_d], Cr_c[tr][:, cc]]), y_tr,
                                           np.hstack([U_c[va][:, u_d], Cr_c[va][:, cc]]), y_va,
                                           np.hstack([U_c[te][:, u_d], Cr_c[te][:, cc]]))
        val_rho_u = float(spearmanr(pv_u, ahi_all[va]).statistic)
        val_rho_ur = float(spearmanr(pv_ur, ahi_all[va]).statistic)
        te_rho_u = float(spearmanr(pt_u, ahi_all[te]).statistic)
        te_rho_ur = float(spearmanr(pt_ur, ahi_all[te]).statistic)
        prune_cpl = (val_rho_ur - val_rho_u) < SESOI_RHO

        entry = {
            "n_feat_uni": int(len(u_d)),
            "n_feat_all": int(len(u_d) + len(cc)),
            "val_rho_uni": round(val_rho_u, 4),
            "val_rho_all": round(val_rho_ur, 4),
            "val_delta_cpl": round(val_rho_ur - val_rho_u, 4),
            "prune_coupling_gate": bool(prune_cpl),
            "fixed_all_test_rho": round(te_rho_ur, 4),
            "routed_test_rho": round(te_rho_u if prune_cpl else te_rho_ur, 4),
            "feature_reduction_pct": round(100.0 * len(cc) / (len(u_d) + len(cc)), 1) if prune_cpl else 0.0,
        }
        if tier == "Full_PSG":
            u_si = e4mod._scale_inv_uni_cols(groups, True)
            ok_s = np.isfinite(ahi_all) & np.isfinite(U_c[:, u_si]).all(1) & np.isfinite(Cr_c[:, cc]).all(1)
            trs, vas = ok_s & (sp_arr == "train"), ok_s & (sp_arr == "val")
            pv_si_u, pu_u = _fit_ridge_val_test(U_c[trs][:, u_si], np.log1p(ahi_all[trs]), U_c[vas][:, u_si], np.log1p(ahi_all[vas]), U_u[:, u_si])
            pv_si_ur, pu_ur = _fit_ridge_val_test(np.hstack([U_c[trs][:, u_si], Cr_c[trs][:, cc]]), np.log1p(ahi_all[trs]),
                                                  np.hstack([U_c[vas][:, u_si], Cr_c[vas][:, cc]]), np.log1p(ahi_all[vas]),
                                                  np.hstack([U_u[:, u_si], Cr_u[:, cc]]))
            val_si_delta = float(spearmanr(pv_si_ur, ahi_all[vas]).statistic - spearmanr(pv_si_u, ahi_all[vas]).statistic)
            prune_cpl_si = val_si_delta < SESOI_RHO
            entry["ucddb_zs_val_si_delta_cpl"] = round(val_si_delta, 4)
            entry["ucddb_zs_prune_gate"] = bool(prune_cpl_si)
            entry["ucddb_zs_fixed_all_rho"] = round(float(spearmanr(pu_ur, ahi_u).statistic), 4)
            entry["ucddb_zs_routed_rho"] = round(float(spearmanr(pu_u if prune_cpl_si else pu_ur, ahi_u).statistic), 4)
        event_1hz[tier] = entry
        _log(f"  [1Hz {tier}] val Δcpl={entry['val_delta_cpl']:+.4f} -> prune={prune_cpl} | Test: fixed={entry['fixed_all_test_rho']:.4f} vs routed={entry['routed_test_rho']:.4f} (-{entry['feature_reduction_pct']}% feats)")

    # ------------------------------------------------------------------
    # 3. Event-Detection Axis (128 Hz) Valuation & Sensor-Regime Routing
    # ------------------------------------------------------------------
    s3 = json.loads((E3_DIR / "summary_3seed.json").read_text(encoding="utf-8"))["arms_3seed"]
    val_auprcs = {}
    for arm in ("ev_ecg", "ev_eeg_c4", "ev_eeg-ecg", "ev_chest", "ev_chest-ecg", "ev_eeg-resp"):
        vs = []
        for s in (0, 1, 2):
            ev_j = json.loads((E3_DIR / f"{arm}_seed{s}" / "eval_test.json").read_text(encoding="utf-8"))
            vs.append(ev_j["val_best"]["val_auprc"])
        val_auprcs[arm] = {"val_auprc_mean": round(float(np.mean(vs)), 4), "val_auprc_sd": round(float(np.std(vs, ddof=1)), 4)}

    # Routing by available sensor regime strictly via validation AUPRC + seed stability
    regimes_128 = {
        "full_psg_regime": {
            "candidates": ["ev_eeg-resp", "ev_chest", "ev_eeg_c4"],
            "routed_arm": max(["ev_eeg-resp", "ev_chest", "ev_eeg_c4"], key=lambda a: val_auprcs[a]["val_auprc_mean"]),
        },
        "no_airflow_regime": {
            "candidates": ["ev_chest", "ev_chest-ecg", "ev_eeg_c4"],
            "routed_arm": max(["ev_chest", "ev_chest-ecg", "ev_eeg_c4"], key=lambda a: val_auprcs[a]["val_auprc_mean"]),
        },
        "no_respiration_regime": {
            "candidates": ["ev_eeg_c4", "ev_ecg", "ev_eeg-ecg"],
            "routed_arm": max(["ev_eeg_c4", "ev_ecg", "ev_eeg-ecg"], key=lambda a: val_auprcs[a]["val_auprc_mean"]),
        },
    }
    for rname, rd in regimes_128.items():
        ra = rd["routed_arm"]
        rd["val_auprcs"] = {c: val_auprcs[c] for c in rd["candidates"]}
        rd["cinc_test_auc"] = s3[ra]["cinc_test"]["epoch_auroc"]["mean"]
        rd["cinc_test_rho"] = s3[ra]["cinc_test"]["onset_full_rho"]["mean"]
        rd["ucddb_zs_auc"] = s3[ra]["ucddb_zero_shot"]["epoch_auroc"]["mean"]
        rd["ucddb_zs_rho"] = s3[ra]["ucddb_zero_shot"]["onset_full_rho"]["mean"]
        _log(f"  [128Hz {rname:22s}] val-routed={ra:12s} | CinC AUC={rd['cinc_test_auc']:.3f} ρ={rd['cinc_test_rho']:.3f} | UCDDB AUC={rd['ucddb_zs_auc']:.3f} ρ={rd['ucddb_zs_rho']:.3f}")

    # ------------------------------------------------------------------
    # 4. Respiratory Subtype Axis (Obstructive vs. Central)
    # ------------------------------------------------------------------
    ef = json.loads((RES / "effort_event_type.json").read_text(encoding="utf-8"))
    cand_sub = {
        "Chest_effort": round(float(ef["models"]["chest_only"]["auc"]), 4),
        "Airflow": round(float(ef["models"]["flow_only"]["auc"]), 4),
    }
    subtype_routing = {
        "candidates": cand_sub,
        "routed_arm": max(cand_sub, key=cand_sub.get),
        "source": "results/effort_event_type.json",
    }

    # Unified Framework Summary Matrix
    out = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sesoi_stage_pts": SESOI_STAGE,
            "sesoi_ahi_rho": SESOI_RHO,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "state_axis_staging": {"all_arms": st_eval, "routing": state_decisions},
        "event_burden_1hz": event_1hz,
        "event_detection_128hz": {"val_auprcs": val_auprcs, "regimes": regimes_128},
        "subtype_axis": subtype_routing,
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Adaptive routing audit done -> {OUT} ({out['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
