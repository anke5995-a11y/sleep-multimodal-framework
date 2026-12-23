"""Rigorous surrogate significance audit for N2 respiration-EEG coupling.

Performs five statistical audits on `results/formal_challenge2018.json`
(QC-passing records with phase_occupancy >= 0.8 and amplitude kurtosis <= 25):
1. Joint multiple-testing control: BH-FDR across all 2 channels x 2 metrics x
   5 frequency bands = 20 tests (plus per-channel/metric stratified FDR).
2. Effect-size CIs: 10,000-resample subject bootstrap 95% CIs for Cohen's d.
3. Cross-channel concordance: subject-level correlation between airflow and
   effort centered coupling with permutation p-values.
4. Confound adjustment: linear covariate adjustment (breath rate, amplitude,
   arousal-free fraction, RSA, age, sex, respiratory event rate, N2 run length)
   preserving the population mean prior to sign-flip testing.
5. Sensitivity analyses: median surrogate centering, excluding high respiratory
   event burden subjects, and requiring N2 run length >= 20 epochs.

Usage: python scripts/audit_coupling_surrogates.py
Output: results/coupling_significance_v2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "analysis"))

from resp_eeg_coupling import fdr_bh  # noqa: E402

FORMAL = ROOT / "results" / "formal_challenge2018.json"
OUT = ROOT / "results" / "coupling_significance_v2.json"
DEMO = ROOT / "data" / "raw" / "challenge2018" / "age-sex.csv"

BANDS = ("delta", "theta", "alpha", "sigma", "beta")
CHANNELS = ("airflow", "effort")
METRICS = ("env_corr", "pac")
N_PERM = 10_000
KURT_MAX = 25.0
SEED = 1


def is_usable(entry: dict) -> bool:
    if entry["qc"]["phase_occupancy"] < 0.8:
        return False
    return all(k <= KURT_MAX for k in entry["amp_kurtosis"].values())


def centered(obs: float, null: dict | None, how: str = "mean") -> float:
    """Return obs minus surrogate null location (mean primary, median for sensitivity)."""
    if not null or not np.isfinite(obs):
        return np.nan
    loc = null.get("shift_mean" if how == "mean" else "shift_median")
    return float(obs - loc) if loc is not None and np.isfinite(loc) else np.nan


def sign_flip_p(v: np.ndarray, rng: np.random.Generator, n_perm: int = N_PERM) -> float:
    """Vectorized two-sided sign-flip permutation test."""
    v = np.asarray(v, float)
    obs = abs(v.mean())
    S = rng.choice((-1.0, 1.0), size=(n_perm, v.size))
    perm = np.abs(S @ v / v.size)
    return float((1 + np.sum(perm >= obs)) / (1 + n_perm))


def boot_ci(v: np.ndarray, rng: np.random.Generator, n_boot: int = N_PERM):
    """Subject-level bootstrap 95% CI for Cohen's d = mean / sd."""
    v = np.asarray(v, float)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    samp = v[idx]
    mu = samp.mean(1)
    sd = samp.std(1, ddof=1)
    d = mu / np.maximum(sd, 1e-9)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cohen_d(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    return float(v.mean() / max(v.std(ddof=1), 1e-9))


def adjust_mean(y: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    """Return covariate-adjusted values y - Xc @ beta_c while preserving the intercept/mean.

    Raw OLS residuals are orthogonal to the intercept (mean identically zero)
    and cannot be tested against zero; subtracting only centered covariate effects
    retains the mean shift under test.
    """
    X = np.column_stack([np.ones(len(y)), Xc])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - Xc @ beta[1:]


def build_covariates(data: dict, recs: list[str]) -> tuple[np.ndarray, list[str]]:
    demo = pd.read_csv(DEMO).set_index("Record")
    rows, names = [], []
    for r in recs:
        w = data[r]["windows"]["airflow"]["300"]
        med = lambda k: float(np.nanmedian(w[k])) if len(w.get(k, [])) else np.nan  # noqa: E731
        meta = data[r]["meta"]
        age = float(demo.loc[r, "Age"]) if r in demo.index else np.nan
        sex = 1.0 if (r in demo.index and str(demo.loc[r, "Sex"]).upper().startswith("M")) else 0.0
        rows.append([med("breath_rate"), med("resp_amp"), med("arousal_free"),
                     med("rsa"), age, sex,
                     float(meta.get("resp_events_per_h", np.nan)),
                     float(meta.get("n2_run_epochs", np.nan))])
        names.append(r)
    C = np.asarray(rows, float)
    # Impute missing covariates with column median and standardize (mean-center binary sex so intercept = overall mean)
    for j in range(C.shape[1]):
        col = C[:, j]
        m = np.nanmedian(col)
        col[~np.isfinite(col)] = m
        if j != 5:
            C[:, j] = (col - col.mean()) / max(col.std(ddof=0), 1e-9)
        else:
            C[:, j] = col - col.mean()
    return C, names


def main() -> None:
    data = json.loads(FORMAL.read_text(encoding="utf-8"))
    usable = [r for r in data
              if "N2" in data[r]["segments"]
              and all(ch in data[r]["segments"]["N2"] for ch in CHANNELS)
              and all(is_usable(data[r]["segments"]["N2"][ch]) for ch in CHANNELS)]
    print(f"Usable records n={len(usable)} (QC: phase_occupancy>=0.8 and kurtosis<={KURT_MAX})")

    # Subject-level surrogate-centered coupling values
    vals: dict[tuple[str, str, str], np.ndarray] = {}
    for metric in METRICS:
        for ch in CHANNELS:
            for band in BANDS:
                col = []
                for r in usable:
                    e = data[r]["segments"]["N2"][ch]
                    null = e.get(f"{metric}_null", {}).get(band)
                    col.append(centered(e[metric][band], null))
                vals[(metric, ch, band)] = np.asarray(col, float)

    rng = np.random.default_rng(SEED)
    rows = []
    for metric in METRICS:
        for ch in CHANNELS:
            for band in BANDS:
                v = vals[(metric, ch, band)]
                ok = np.isfinite(v)
                vv = v[ok]
                lo, hi = boot_ci(vv, rng)
                rows.append(dict(metric=metric, channel=ch, band=band, n=int(ok.sum()),
                                 mean=float(vv.mean()), sd=float(vv.std(ddof=1)),
                                 d=cohen_d(vv), ci_lo=lo, ci_hi=hi,
                                 p=sign_flip_p(vv, rng)))

    # Joint FDR (20 tests) + channel/metric stratified FDR
    q_joint = fdr_bh([r["p"] for r in rows])
    for r, q in zip(rows, q_joint):
        r["q_joint"] = float(q)
    for metric in METRICS:
        for ch in CHANNELS:
            sub = [r for r in rows if r["metric"] == metric and r["channel"] == ch]
            for r, q in zip(sub, fdr_bh([r["p"] for r in sub])):
                r["q_channel"] = float(q)

    # Confound adjustment (covariate-adjusted values retaining mean)
    C, names = build_covariates(data, usable)
    for r in rows:
        v = vals[(r["metric"], r["channel"], r["band"])]
        ok = np.isfinite(v)
        res = adjust_mean(v[ok], C[ok])
        r["d_adj"] = cohen_d(res)
        r["p_adj"] = sign_flip_p(res, rng)
    for r, q in zip(rows, fdr_bh([r["p_adj"] for r in rows])):
        r["q_adj"] = float(q)

    # Cross-channel concordance (airflow vs. effort)
    conc = []
    for metric in METRICS:
        for band in BANDS:
            a = vals[(metric, "airflow", band)]
            b = vals[(metric, "effort", band)]
            ok = np.isfinite(a) & np.isfinite(b)
            rr = float(np.corrcoef(a[ok], b[ok])[0, 1])
            # Permutation test shuffling effort subject indices
            perm = np.array([abs(np.corrcoef(a[ok], b[ok][rng.permutation(ok.sum())])[0, 1])
                             for _ in range(2000)])
            p = float((1 + np.sum(perm >= abs(rr))) / (1 + perm.size))
            conc.append(dict(metric=metric, band=band, n=int(ok.sum()), r=rr, p=p))

    # Sensitivity analyses
    events = np.array([data[r]["meta"].get("resp_events_per_h", np.nan) for r in usable], float)
    n2len = np.array([data[r]["meta"].get("n2_run_epochs", np.nan) for r in usable], float)
    sens = {}
    med_vals = {(m, c, b): np.asarray([centered(data[r]["segments"]["N2"][c][m][b],
                                                data[r]["segments"]["N2"][c].get(f"{m}_null", {}).get(b),
                                                how="median") for r in usable], float)
                for m in METRICS for c in CHANNELS for b in BANDS}
    for tag, mask in (("exclude_high_events", events <= np.nanmedian(events)),
                      ("n2_ge_20", n2len >= 20),
                      ("median_centering", np.ones(len(usable), bool))):
        rows2 = []
        for metric in METRICS:
            for ch in CHANNELS:
                for band in BANDS:
                    v = (med_vals[(metric, ch, band)] if tag == "median_centering"
                         else vals[(metric, ch, band)])
                    ok = np.isfinite(v) & mask
                    if ok.sum() < 30:
                        continue
                    rows2.append(dict(metric=metric, channel=ch, band=band, n=int(ok.sum()),
                                      d=cohen_d(v[ok]), p=sign_flip_p(v[ok], rng)))
        q = fdr_bh([r["p"] for r in rows2])
        for r, qq in zip(rows2, q):
            r["q_joint"] = float(qq)
        sens[tag] = rows2

    out = dict(n_usable=len(usable), kurt_max=KURT_MAX, n_perm=N_PERM,
               rows=rows, concordance=conc, sensitivity=sens)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    # Print summary tables
    def show(title: str, rs: list[dict]) -> None:
        print(f"\n{title}")
        print(f"  {'metric':8s} {'channel':8s} {'band':6s} {'n':>4s} {'d':>7s} "
              f"{'95%CI':>16s} {'p_perm':>8s} {'q_joint':>8s} {'d_adj':>7s} {'p_adj':>7s} {'q_adj':>7s}")
        for r in rs:
            ci = (f"[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}]"
                  if "ci_lo" in r else f"{'—':>15s}")
            print(f"  {r['metric']:8s} {r['channel']:8s} {r['band']:6s} {r['n']:4d} "
                  f"{r['d']:+7.3f} {ci:>15s} "
                  f"{r['p']:8.4f} {r.get('q_joint', float('nan')):8.4f} "
                  f"{r.get('d_adj', float('nan')):+7.3f} {r.get('p_adj', float('nan')):7.4f} "
                  f"{r.get('q_adj', float('nan')):7.4f}")

    show("Main table (joint FDR across 2x2x5=20 tests)", rows)
    print("\nCross-channel concordance (airflow vs. effort subject-level correlation)")
    for c in conc:
        print(f"  {c['metric']:8s} {c['band']:6s} r={c['r']:+.3f} p={c['p']:.4f} n={c['n']}")
    for tag, rs in sens.items():
        show(f"Sensitivity: {tag}", rs)
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
