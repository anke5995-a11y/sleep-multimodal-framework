#!/usr/bin/env python3
"""Statistical Equivalence Testing (TOST + 90% CI + JZS BF01) and Two-Stage
Residual / Nonlinear Coupling Attribution Controls.

Part A (Equivalence Statistics, no retraining):
  1. 30-s staging (n=100 subjects, 3-seed subject means):
     exact paired 90%/95% CIs, TOST at SESOI = +-0.5 and +-1.0 pts, and JZS BF01 (Rouder et al., 2009)
     comparing 1-ch C4 (+0.52 pts) vs 6-ch EEG (-0.09 pts, TOST p=0.035).
  2. 5-min within-subject coupling collapse (n=977 subjects):
     TOST against SESOI = +-0.15 and +-0.20.
  3. Overnight 1 Hz coupling incremental gain (CinC n=100 & UCDDB zero-shot n=25):
     10,000-resample paired bootstrap 90%/95% CIs and non-inferiority upper-bound tests (Delta_rho < +0.05 / +0.10).

Part B (Eliminating single-alpha Ridge high-dimensional dilution confound):
  1. Two-stage orthogonalized residual stacking: fit Stage-1 Uni+DFA Ridge, then predict residuals
     with separate val-tuned Stage-2 Ridge on real vs surrogate coupling.
  2. Direct nonlinear tree ensembles (RandomForest & HistGradientBoosting):
     compare Uni+DFA only vs Uni+DFA+Real vs Uni+DFA+Surr on CinC (n=100) and UCDDB zero-shot (n=25).

Output: results/stats_equivalence_residual.json (atomic write).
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

import numpy as np
from scipy.integrate import quad
from scipy.stats import spearmanr, t as tdist, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "data"))

import eval_ucddb_zero_shot as e4mod  # noqa: E402
import eval_overnight_ahi_coupling as e2mod  # noqa: E402
from train_event_detector import load_ahi_and_spo2  # noqa: E402

RES = ROOT / "results"
STAGE_DIR = RES / "stage_e1"
E2_CACHE = RES / "_cache" / "e2_sensor_coupling_994.npz"
OUT = RES / "stats_equivalence_residual.json"
N_BOOT = 10000
ALPHAS_RES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 1e5, 1e7)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jzs_bf01(t_val: float, n: int, r: float = math.sqrt(2.0) / 2.0) -> float:
    """Exact one-sample / paired JZS Bayes Factor BF01 (Rouder et al., 2009, Eq. 1)."""
    nu = n - 1
    num = (1.0 + (t_val ** 2) / nu) ** (-(nu + 1.0) / 2.0)

    def integrand(g: float) -> float:
        if g <= 0:
            return 0.0
        term1 = (1.0 + n * g) ** (-0.5)
        term2 = (1.0 + (t_val ** 2) / ((1.0 + n * g) * nu)) ** (-(nu + 1.0) / 2.0)
        # Inverse-gamma(1/2, r^2/2) prior on g
        prior = (r / math.sqrt(2.0 * math.pi)) * (g ** (-1.5)) * math.exp(-(r ** 2) / (2.0 * g))
        return term1 * term2 * prior

    denom, _ = quad(integrand, 0.0, np.inf, limit=200)
    return float(num / denom) if denom > 0 else float("nan")


def paired_tost_bf(diff: np.ndarray, bounds: tuple[float, ...] = (0.5, 1.0)) -> dict:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    mu = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t_val = mu / se if se > 0 else 0.0
    p_two = float(2.0 * (1.0 - tdist.cdf(abs(t_val), n - 1)))
    try:
        p_wilc = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        p_wilc = None
    t90 = float(tdist.ppf(0.95, n - 1))
    t95 = float(tdist.ppf(0.975, n - 1))
    tost = {}
    for b in bounds:
        p_lo = float(1.0 - tdist.cdf((mu - (-b)) / se, n - 1))  # H1: mu > -b
        p_hi = float(tdist.cdf((mu - b) / se, n - 1))           # H1: mu < +b
        tost[f"pm_{b}"] = {"p_tost": round(max(p_lo, p_hi), 5), "p_upper": round(p_hi, 5), "p_lower": round(p_lo, 5)}
    bf01 = jzs_bf01(t_val, n)
    return {
        "n_subjects": int(n),
        "mean": round(mu, 4),
        "sd": round(sd, 4),
        "se": round(se, 4),
        "cohen_dz": round(mu / sd, 4) if sd > 0 else None,
        "ci90": [round(mu - t90 * se, 4), round(mu + t90 * se, 4)],
        "ci95": [round(mu - t95 * se, 4), round(mu + t95 * se, 4)],
        "p_ttest": round(p_two, 6),
        "p_wilcoxon": round(p_wilc, 6) if p_wilc is not None else None,
        "bf01": round(bf01, 3),
        "tost": tost,
    }


def boot_paired_equiv(s_a: np.ndarray, s_b: np.ndarray, y: np.ndarray,
                      n_boot: int = N_BOOT, seed: int = 1) -> dict:
    ok = np.isfinite(s_a) & np.isfinite(s_b) & np.isfinite(y)
    a, b, yy = s_a[ok].astype(np.float64), s_b[ok].astype(np.float64), y[ok].astype(np.float64)
    n = len(yy)
    yb = (yy >= 15.0).astype(int)
    rho_a = float(spearmanr(a, yy).statistic)
    rho_b = float(spearmanr(b, yy).statistic)
    au_a = float(roc_auc_score(yb, a)) if len(np.unique(yb)) == 2 else float("nan")
    au_b = float(roc_auc_score(yb, b)) if len(np.unique(yb)) == 2 else float("nan")

    rng = np.random.default_rng(seed)
    drhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi, ai, bi = yy[idx], a[idx], b[idx]
        if len(np.unique(yi)) > 1 and len(np.unique(ai)) > 1 and len(np.unique(bi)) > 1:
            drhos.append(float(spearmanr(ai, yi).statistic) - float(spearmanr(bi, yi).statistic))
    dr = np.asarray(drhos, dtype=np.float64)
    p_two = float(min(1.0, 2.0 * min((dr >= 0).mean(), (dr <= 0).mean())))
    return {
        "n_subjects": int(n),
        "rho_A": round(rho_a, 4),
        "rho_B": round(rho_b, 4),
        "delta_rho": round(rho_a - rho_b, 4),
        "ci90": [round(float(np.percentile(dr, 5.0)), 4), round(float(np.percentile(dr, 95.0)), 4)],
        "ci95": [round(float(np.percentile(dr, 2.5)), 4), round(float(np.percentile(dr, 97.5)), 4)],
        "p_two_sided": round(p_two, 5),
        # Non-inferiority / upper-bound p-value: P(delta_rho >= +bound) under bootstrap
        "p_upper_lt_005": round(float((dr >= 0.05).mean()), 5),
        "p_upper_lt_010": round(float((dr >= 0.10).mean()), 5),
        "au15_A": round(au_a, 4) if np.isfinite(au_a) else None,
        "au15_B": round(au_b, 4) if np.isfinite(au_b) else None,
    }


def _fit_ridge(X_tr, y_tr, X_va, y_va, X_ev, alphas=ALPHAS_RES):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Atr = (X_tr - mu) / sd
    Ava = (X_va - mu) / sd
    Aev = (X_ev - mu) / sd
    y0 = float(y_tr.mean())
    yc = y_tr - y0
    w_eig, V = np.linalg.eigh(Atr.T @ Atr)
    vty = V.T @ (Atr.T @ yc)
    best_mse, best_coef, best_a = float("inf"), None, alphas[0]
    for a in alphas:
        coef = V @ (vty / (np.maximum(w_eig, 0.0) + a))
        mse = float(np.mean((Ava @ coef + y0 - y_va) ** 2))
        if mse < best_mse:
            best_mse, best_coef, best_a = mse, coef, a
    return (Atr @ best_coef + y0), (Ava @ best_coef + y0), (Aev @ best_coef + y0), float(best_a)


def _fit_rf(X_tr, y_tr, X_va, y_va, X_ev):
    best_mse, best_m = float("inf"), None
    for depth in (4, 8, None):
        for msl in (5, 15):
            m = RandomForestRegressor(n_estimators=200, max_depth=depth, min_samples_leaf=msl,
                                      random_state=42, n_jobs=-1)
            m.fit(X_tr, y_tr)
            mse = float(np.mean((m.predict(X_va) - y_va) ** 2))
            if mse < best_mse:
                best_mse, best_m = mse, m
    return best_m.predict(X_tr), best_m.predict(X_va), best_m.predict(X_ev)


def _fit_hgb(X_tr, y_tr, X_va, y_va, X_ev):
    best_mse, best_m = float("inf"), None
    for lr in (0.03, 0.08):
        for mleaf in (10, 25):
            for l2 in (1.0, 10.0):
                m = HistGradientBoostingRegressor(max_iter=150, learning_rate=lr, max_depth=4,
                                                  min_samples_leaf=mleaf, l2_regularization=l2,
                                                  random_state=42)
                m.fit(X_tr, y_tr)
                mse = float(np.mean((m.predict(X_va) - y_va) ** 2))
                if mse < best_mse:
                    best_mse, best_m = mse, m
    return best_m.predict(X_tr), best_m.predict(X_va), best_m.predict(X_ev)


def main() -> None:
    t0 = time.time()
    _log("== Part A: Equivalence Testing (TOST + 90% CI + JZS BF01)")

    # 1. Staging equivalence (n=100 unseen test subjects, 3-seed per-subject averages)
    def load_subj(prefix: str) -> np.ndarray:
        ds = [json.loads((STAGE_DIR / f"{prefix}_seed{s}" / "eval_test.json").read_text(encoding="utf-8"))["test_metrics"]["per_record_accuracy"]
              for s in (0, 1, 2)]
        recs = sorted(ds[0].keys())
        return np.array([np.mean([d[r] for d in ds]) * 100.0 for r in recs], dtype=np.float64)

    arms = {k: load_subj(k) for k in (
        "e1_eeg_a1init", "e1_eeg-resp_a1init", "e1_eeg-ecg_a1init",
        "e1_eeg-ecg-resp_a1init", "e1_CAF_a1init", "e1_CAFAUX_a1init",
        "e1_E3SHUF_a1init", "e1_MULTI6-eeg_a1init", "e1_MULTI6_a1init",
    )}

    staging_eq = {
        "1ch_resp_vs_c4": paired_tost_bf(arms["e1_eeg-resp_a1init"] - arms["e1_eeg_a1init"]),
        "6ch_resp_vs_6ch": paired_tost_bf(arms["e1_MULTI6_a1init"] - arms["e1_MULTI6-eeg_a1init"]),
        "1ch_ecg_vs_c4": paired_tost_bf(arms["e1_eeg-ecg_a1init"] - arms["e1_eeg_a1init"]),
        "1ch_tri_vs_c4": paired_tost_bf(arms["e1_eeg-ecg-resp_a1init"] - arms["e1_eeg_a1init"]),
        "caf_vs_baseline": paired_tost_bf(arms["e1_CAF_a1init"] - arms["e1_eeg-resp_a1init"]),
        "cafaux_vs_baseline": paired_tost_bf(arms["e1_CAFAUX_a1init"] - arms["e1_eeg-resp_a1init"]),
        "shuf_vs_baseline": paired_tost_bf(arms["e1_E3SHUF_a1init"] - arms["e1_eeg-resp_a1init"]),
        "spatial_6ch_vs_1ch": paired_tost_bf(arms["e1_MULTI6-eeg_a1init"] - arms["e1_eeg_a1init"]),
    }
    for k, v in staging_eq.items():
        _log(f"  [Stage] {k:20s}: Δ={v['mean']:+.3f} 90%CI={v['ci90']} p_wilc={v['p_wilcoxon']:.4f} "
             f"TOST(±0.5)={v['tost']['pm_0.5']['p_tost']:.4f} TOST(±1.0)={v['tost']['pm_1.0']['p_tost']:.4f} BF01={v['bf01']:.2f}")

    # 2. 5-min within-subject coupling collapse (n=977)
    sm = json.loads((RES / "_report_scalemismatch.json").read_text(encoding="utf-8"))
    ws = sm["within_subject"]
    block5m_eq = {}
    for feat in ("pac_alpha", "pac_delta", "corr_beta"):
        w = ws[feat]["rho_time_controlled"]
        n_s = int(ws[feat]["n_subjects"])
        mu = float(w["mean"])
        # Derive SE from 95% CI width
        se = (float(w["ci_hi"]) - float(w["ci_lo"])) / (2.0 * 1.96)
        t90 = float(tdist.ppf(0.95, n_s - 1))
        tost = {}
        for b in (0.15, 0.20):
            p_lo = float(1.0 - tdist.cdf((mu - (-b)) / se, n_s - 1))
            p_hi = float(tdist.cdf((mu - b) / se, n_s - 1))
            tost[f"pm_{b}"] = round(max(p_lo, p_hi), 8)
        block5m_eq[feat] = {
            "n_subjects": n_s,
            "mean_rho": round(mu, 4),
            "se": round(se, 5),
            "ci90": [round(mu - t90 * se, 4), round(mu + t90 * se, 4)],
            "tost": tost,
        }
        _log(f"  [5-min] {feat:12s}: mean={mu:+.4f} 90%CI={block5m_eq[feat]['ci90']} TOST(±0.15)={tost['pm_0.15']:.2e}")

    # 3. Part B: Two-Stage Residual Stacking + Nonlinear Attribution Controls
    _log("== Part B: Overnight Coupling Residual Stacking & Nonlinear Attribution (CinC n=100 & UCDDB n=25)")
    z = np.load(E2_CACHE, allow_pickle=False)
    cinc_recs = list(z["recs"])
    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    sp_map = {r: k for k in ("train", "val", "test") for r in splits[k]}
    sp_arr = np.array([sp_map.get(r, "") for r in cinc_recs])
    ahi_map, _ = load_ahi_and_spo2(RES)
    ahi_all = np.array([ahi_map.get(r, np.nan) for r in cinc_recs], dtype=np.float64)

    wi = 3  # full night
    U_c, Cr_c, Cs_c = z["uni"][:, wi, :].astype(np.float64), z["cr"][:, wi, :].astype(np.float64), z["cs"][:, wi, :].astype(np.float64)

    # Load UCDDB 1 Hz features
    rec_ids_u = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    ucddb = e4mod.load_all_ucddb(rec_ids_u)
    ahi_u = np.array([d["ahi_tst"] for d in ucddb], dtype=np.float64)
    U_u = np.full((len(ucddb), e2mod.N_UNI), np.nan)
    Cr_u = np.full((len(ucddb), e2mod.N_COUP), np.nan)
    Cs_u = np.full((len(ucddb), e2mod.N_COUP), np.nan)
    for i, d in enumerate(ucddb):
        blks = e2mod.window_blocks(d["series"], d["spo2_base"], d["onset"], d["L_sec"])
        U_u[i], Cr_u[i], Cs_u[i] = blks["full"]

    def run_tier_controls(name: str, U_tr_all, Cr_tr_all, Cs_tr_all, u_cols, c_cols,
                          U_ev, Cr_ev, Cs_ev, y_ev, seed_base: int) -> dict:
        ok = np.isfinite(ahi_all) & np.isfinite(U_tr_all[:, u_cols]).all(1) & np.isfinite(Cr_tr_all[:, c_cols]).all(1)
        tr = ok & (sp_arr == "train")
        va = ok & (sp_arr == "val")
        y_tr = np.log1p(ahi_all[tr])
        y_va = np.log1p(ahi_all[va])
        y_ev_log = np.log1p(y_ev)

        Xu_tr, Xu_va, Xu_ev = U_tr_all[tr][:, u_cols], U_tr_all[va][:, u_cols], U_ev[:, u_cols]
        Xr_tr, Xr_va, Xr_ev = Cr_tr_all[tr][:, c_cols], Cr_tr_all[va][:, c_cols], Cr_ev[:, c_cols]
        Xs_tr, Xs_va, Xs_ev = Cs_tr_all[tr][:, c_cols], Cs_tr_all[va][:, c_cols], Cs_ev[:, c_cols]

        # 1) Standard Ridge (for non-inferiority / equivalence stats)
        p1_tr, p1_va, p1_ev, a1 = _fit_ridge(Xu_tr, y_tr, Xu_va, y_va, Xu_ev, alphas=e2mod.ALPHAS)
        _, _, p_cat_r, _ = _fit_ridge(np.hstack([Xu_tr, Xr_tr]), y_tr, np.hstack([Xu_va, Xr_va]), y_va, np.hstack([Xu_ev, Xr_ev]), alphas=e2mod.ALPHAS)
        _, _, p_cat_s, _ = _fit_ridge(np.hstack([Xu_tr, Xs_tr]), y_tr, np.hstack([Xu_va, Xs_va]), y_va, np.hstack([Xu_ev, Xs_ev]), alphas=e2mod.ALPHAS)

        # 2) Two-stage orthogonalized residual Ridge (no shared-alpha dilution!)
        res_tr = y_tr - p1_tr
        res_va = y_va - p1_va
        res_ev = y_ev_log - p1_ev
        _, _, rhat_r, a2_r = _fit_ridge(Xr_tr, res_tr, Xr_va, res_va, Xr_ev, alphas=ALPHAS_RES)
        _, _, rhat_s, a2_s = _fit_ridge(Xs_tr, res_tr, Xs_va, res_va, Xs_ev, alphas=ALPHAS_RES)
        p2_r = p1_ev + rhat_r
        p2_s = p1_ev + rhat_s

        # 3) Direct Nonlinear: Random Forest & HistGradientBoosting
        _, _, rf_u = _fit_rf(Xu_tr, y_tr, Xu_va, y_va, Xu_ev)
        _, _, rf_ur = _fit_rf(np.hstack([Xu_tr, Xr_tr]), y_tr, np.hstack([Xu_va, Xr_va]), y_va, np.hstack([Xu_ev, Xr_ev]))
        _, _, rf_us = _fit_rf(np.hstack([Xu_tr, Xs_tr]), y_tr, np.hstack([Xu_va, Xs_va]), y_va, np.hstack([Xu_ev, Xs_ev]))

        _, _, gb_u = _fit_hgb(Xu_tr, y_tr, Xu_va, y_va, Xu_ev)
        _, _, gb_ur = _fit_hgb(np.hstack([Xu_tr, Xr_tr]), y_tr, np.hstack([Xu_va, Xr_va]), y_va, np.hstack([Xu_ev, Xr_ev]))
        _, _, gb_us = _fit_hgb(np.hstack([Xu_tr, Xs_tr]), y_tr, np.hstack([Xu_va, Xs_va]), y_va, np.hstack([Xu_ev, Xs_ev]))

        res_dict = {
            "ridge_concat_real_vs_uni": boot_paired_equiv(p_cat_r, p1_ev, y_ev, N_BOOT, seed_base + 1),
            "ridge_concat_real_vs_surr": boot_paired_equiv(p_cat_r, p_cat_s, y_ev, N_BOOT, seed_base + 2),
            "twostage_res_ridge_real_vs_uni": boot_paired_equiv(p2_r, p1_ev, y_ev, N_BOOT, seed_base + 3),
            "twostage_res_ridge_real_vs_surr": boot_paired_equiv(p2_r, p2_s, y_ev, N_BOOT, seed_base + 4),
            "twostage_res_corr_real": round(float(spearmanr(rhat_r, res_ev).statistic), 4),
            "twostage_res_corr_surr": round(float(spearmanr(rhat_s, res_ev).statistic), 4),
            "twostage_alphas": {"stage1": a1, "stage2_real": a2_r, "stage2_surr": a2_s},
            "rf_real_vs_uni": boot_paired_equiv(rf_ur, rf_u, y_ev, N_BOOT, seed_base + 5),
            "rf_real_vs_surr": boot_paired_equiv(rf_ur, rf_us, y_ev, N_BOOT, seed_base + 6),
            "hgb_real_vs_uni": boot_paired_equiv(gb_ur, gb_u, y_ev, N_BOOT, seed_base + 7),
            "hgb_real_vs_surr": boot_paired_equiv(gb_ur, gb_us, y_ev, N_BOOT, seed_base + 8),
        }
        _log(f"  [{name}]")
        for mkey in ("ridge_concat_real_vs_uni", "twostage_res_ridge_real_vs_uni", "rf_real_vs_uni", "hgb_real_vs_uni"):
            v = res_dict[mkey]
            _log(f"    {mkey:32s}: A={v['rho_A']:.4f} B={v['rho_B']:.4f} Δ={v['delta_rho']:+.4f} "
                 f"90%CI={v['ci90']} p={v['p_two_sided']:.4f} p(<+0.05)={v['p_upper_lt_005']:.4f}")
        return res_dict

    te_mask = sp_arr == "test"
    y_cinc_te = ahi_all[te_mask]

    e2_controls = {}
    for tier, sbase in (("Full_PSG", 100), ("No-Airflow (CHEST+ECG+SaO2)", 200)):
        groups = e2mod.ATTR_SETS[tier]
        u_d = e4mod._uni_cols(groups, True)
        cc = e4mod._coup_cols(groups)
        e2_controls[f"cinc_{tier}"] = run_tier_controls(
            f"CinC {tier}", U_c, Cr_c, Cs_c, u_d, cc,
            U_c[te_mask], Cr_c[te_mask], Cs_c[te_mask], y_cinc_te, sbase
        )

    # UCDDB Zero-Shot Full_PSG (scale-invariant uni + all 60 coupling)
    groups_u = e2mod.ATTR_SETS["Full_PSG"]
    u_si = e4mod._scale_inv_uni_cols(groups_u, True)
    cc_u = e4mod._coup_cols(groups_u)
    e2_controls["ucddb_zs_Full_PSG"] = run_tier_controls(
        "UCDDB Zero-Shot Full_PSG", U_c, Cr_c, Cs_c, u_si, cc_u,
        U_u, Cr_u, Cs_u, ahi_u, 300
    )

    out = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_boot": N_BOOT,
            "jzs_prior_r": round(math.sqrt(2.0) / 2.0, 4),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "staging_equivalence": staging_eq,
        "coupling_5min_equivalence": block5m_eq,
        "e2_residual_and_nonlinear": e2_controls,
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Done -> {OUT} ({out['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
