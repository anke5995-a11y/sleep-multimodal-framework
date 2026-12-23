"""Subject-level statistical inference utilities (tie-safe ranks, bootstrap, LOSO)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata, wilcoxon


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Tie-safe rank-based partial correlation corr(x, y | z) using average tie ranks."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if int(ok.sum()) < 5:
        return float("nan")
    rx = rankdata(x[ok], method="average")
    ry = rankdata(y[ok], method="average")
    rz = rankdata(z[ok], method="average")
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    if float(np.std(rx_c)) < 1e-12 or float(np.std(ry_c)) < 1e-12:
        return float("nan")
    rz_c = rz - rz.mean()
    zz = float(np.dot(rz_c, rz_c))
    if zz < 1e-12:
        denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
        return float(np.dot(rx_c, ry_c) / denom) if denom > 1e-12 else float("nan")
    ex = rx_c - (float(np.dot(rx_c, rz_c)) / zz) * rz_c
    ey = ry_c - (float(np.dot(ry_c, rz_c)) / zz) * rz_c
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    return float(np.dot(ex, ey) / denom) if denom > 1e-12 else float("nan")


def bootstrap_mean_ci(
    vals: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 1
) -> tuple[float, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo = float(np.percentile(bm, 100.0 * alpha / 2.0))
    hi = float(np.percentile(bm, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def one_sample_stats(vals: list[float] | np.ndarray, n_boot: int = 10000, seed: int = 1) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 5:
        return {"n_subjects": int(n)}
    lo, hi = bootstrap_mean_ci(v, n_boot=n_boot, alpha=0.05, seed=seed)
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
        "ci95": [round(lo, 4), round(hi, 4)],
        "cohen_d": round(obs / sd, 4) if sd > 1e-12 else 0.0,
        "p_wilcoxon": p_w,
        "frac_positive": round(float((v > 0).mean()), 4),
    }


def loso_jackknife(full_val: float, fold_vals: np.ndarray, p_vals: np.ndarray | None = None) -> dict:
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
