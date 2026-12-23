"""Stage-stratified significance testing on 15-dim block-level net coupling.

Computes net coupling (real minus circularly shifted respiratory surrogate)
from `coupling_blocks.npz` across pure 5-min blocks (stage purity >= 0.8),
aggregated per subject x stage (minimum 2 blocks per cell):
- Descriptive per-stage non-zero net coupling tests (15 features x 5 stages = 75
  two-sided subject-level sign-flip permutation tests, 10,000 permutations, joint BH-FDR).
- Primary within-subject sleep-depth trend tests (Spearman across W < N1 < N2 < N3).
- Primary adjacent-stage paired contrasts (N1-W, N2-N1, N3-N2, R-N3).
- Effect sizes d = mean / sd with 10,000-resample subject bootstrap 95% CIs.

Output: results/coupling_significance_blocks.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_subspace_probes import load_mod, split_masks      # noqa: E402
from audit_coupling_alignment import load_blocks, check_alignment  # noqa: E402

RES = ROOT / "results"
FEATS = [f"{fam}_{b}" for fam in ("corr0", "corr", "pac")
         for b in ("delta", "theta", "alpha", "sigma", "beta")]
STAGES = ["W", "N1", "N2", "N3", "R"]
N_PERM = 10000
MIN_BLOCKS = 2
PURITY = 0.8
SEED = 1


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        val = min(prev, p[i] * n / (rank + 1))
        q[i] = val
        prev = val
    return np.clip(q, 0, 1)


def sign_flip_p(v: np.ndarray, rng, n_perm: int = N_PERM) -> float:
    obs = abs(v.mean())
    S = rng.choice((-1.0, 1.0), size=(n_perm, v.size))
    perm = np.abs(S @ v) / v.size
    return float((1 + np.sum(perm >= obs)) / (1 + n_perm))


def boot_ci(v: np.ndarray, rng, n_boot: int = N_PERM):
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    samp = v[idx]
    mu = samp.mean(1)
    sd = samp.std(1, ddof=1)
    d = mu / np.maximum(sd, 1e-9)
    return float(np.mean(v) / max(v.std(ddof=1), 1e-9)), \
        float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    recs, rec_split = split_masks()
    _, stage, subj = load_mod("eeg")
    counts = np.bincount(subj, minlength=len(recs))

    C, BLK, SMODE, _ = load_blocks(recs, counts, key="feats")
    S, _, _, _ = load_blocks(recs, counts, key="feats_surr")
    agree, _, table = check_alignment(SMODE, stage)
    assert max(table, key=table.get) == 0, f"shift=0 is not the best alignment: {table}"
    _log(f"Alignment check shift0={agree*100:.1f}%; coverage={np.isfinite(C).all(1).mean()*100:.2f}%")

    cov = (BLK >= 0) & np.isfinite(C).all(1) & np.isfinite(S).all(1)
    idx = np.flatnonzero(cov)
    _, inv = np.unique(BLK[idx], return_inverse=True)
    n_blk = int(inv.max() + 1)
    cnt = np.bincount(inv, minlength=n_blk).astype(float)

    # Aggregate block-level features (real/surrogate), modal stage, and stage purity
    def agg(M):
        acc = np.zeros((n_blk, M.shape[1]))
        for k in range(M.shape[1]):
            acc[:, k] = np.bincount(inv, weights=M[idx, k], minlength=n_blk) / np.maximum(cnt, 1)
        return acc

    Cb, Sb = agg(C), agg(S)
    onehot = np.zeros((n_blk, 5))
    for k in range(5):
        onehot[:, k] = np.bincount(inv, weights=(stage[idx] == k).astype(float),
                                   minlength=n_blk) / np.maximum(cnt, 1)
    blk_stage = onehot.argmax(1)
    pure = onehot.max(1) >= PURITY
    subj_blk = np.zeros(n_blk, dtype=np.int64)
    subj_blk[inv[::-1]] = subj[idx][::-1]
    _log(f"Blocks={n_blk}, pure (>={PURITY})={pure.sum()} ({pure.mean()*100:.1f}%)"
         + "; per-stage blocks: " + " ".join(f"{STAGES[k]}:{int(((blk_stage==k)&pure).sum())}" for k in range(5)))

    # Compute per-subject x stage net coupling for:
    #   (a) descriptive non-zero tests per cell
    #   (b) primary stage-modulation tests (depth trend + adjacent-stage contrasts)
    per_subj = {feat: {sname: {} for sname in STAGES} for feat in FEATS}
    for fi, feat in enumerate(FEATS):
        for si, sname in enumerate(STAGES):
            m = pure & (blk_stage == si)
            if m.sum() < MIN_BLOCKS:
                continue
            for s in np.unique(subj_blk[m]):
                mm = m & (subj_blk == s)
                if mm.sum() < MIN_BLOCKS:
                    continue
                per_subj[feat][sname][int(s)] = float(Cb[mm, fi].mean() - Sb[mm, fi].mean())

    rows = []
    for fi, feat in enumerate(FEATS):
        for sname in STAGES:
            d_ = per_subj[feat][sname]
            if len(d_) < 30:
                continue
            v = np.array([d_[k] for k in sorted(d_)])
            p = sign_flip_p(v, rng)
            d, lo, hi = boot_ci(v, rng)
            rows.append({"feature": feat, "stage": sname, "n_subjects": len(v),
                         "net": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4),
                         "d": round(d, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                         "p": p})

    q = bh_fdr(np.array([r["p"] for r in rows]))
    for r, qq in zip(rows, q):
        r["q"] = round(float(qq), 6)

    n_sig = int(sum(1 for r in rows if r["q"] < 0.05))
    _log(f"Descriptive: {len(rows)} tests total, {n_sig} with q<0.05")

    # ==== Primary test 1: within-subject stage depth trend (Spearman across W<N1<N2<N3) ====
    trends = []
    for feat in FEATS:
        d4 = [per_subj[feat][k] for k in ("W", "N1", "N2", "N3")]
        common = set(d4[0]) & set(d4[1]) & set(d4[2]) & set(d4[3])
        if len(common) < 30:
            continue
        subs = sorted(common)
        M = np.array([[per_subj[feat][k][s] for k in ("W", "N1", "N2", "N3")] for s in subs])
        x = np.array([0.0, 1.0, 2.0, 3.0])
        rho = []
        from scipy.stats import rankdata
        for row in M:
            rx = rankdata(row, method="average")
            rho.append(float(np.corrcoef(rx, x)[0, 1]))
        rho = np.array(rho)
        p = sign_flip_p(rho, rng)
        trends.append({"feature": feat, "n_subjects": len(subs),
                       "mean_rho": round(float(rho.mean()), 3),
                       "sd": round(float(rho.std(ddof=1)), 3), "p": p})

    # ==== Primary test 2: adjacent-stage paired contrasts (N1-W, N2-N1, N3-N2, R-N3) ====
    contrasts = []
    pairs = [("N1", "W"), ("N2", "N1"), ("N3", "N2"), ("R", "N3")]
    for feat in FEATS:
        for a, b in pairs:
            da, db = per_subj[feat][a], per_subj[feat][b]
            common = set(da) & set(db)
            if len(common) < 30:
                continue
            subs = sorted(common)
            v = np.array([da[s] - db[s] for s in subs])
            p = sign_flip_p(v, rng)
            d, lo, hi = boot_ci(v, rng)
            contrasts.append({"feature": feat, "contrast": f"{a}-{b}", "n_subjects": len(subs),
                              "delta": round(float(v.mean()), 4), "d": round(d, 3),
                              "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "p": p})

    q_t = bh_fdr(np.array([r["p"] for r in trends]))
    for r, qq in zip(trends, q_t):
        r["q"] = round(float(qq), 6)
    q_c = bh_fdr(np.array([r["p"] for r in contrasts]))
    for r, qq in zip(contrasts, q_c):
        r["q"] = round(float(qq), 6)

    print(f"\n== Within-subject stage trend (Spearman across W<N1<N2<N3; {len(trends)} features)")
    print(f"{'feature':12s}{'n':>6s}{'rho':>8s}{'q':>9s}")
    for r in sorted(trends, key=lambda x: x["mean_rho"]):
        star = " *" if r["q"] < 0.05 else ""
        print(f"{r['feature']:12s}{r['n_subjects']:>6d}{r['mean_rho']:>8.3f}{r['q']:>9.4f}{star}")

    print(f"\n== Adjacent-stage paired contrasts ({len(contrasts)} tests)")
    print(f"{'feature':12s}{'contrast':>8s}{'n':>6s}{'delta':>9s}{'d':>8s}{'q':>9s}")
    for r in sorted(contrasts, key=lambda x: x["q"]):
        star = " *" if r["q"] < 0.05 else ""
        print(f"{r['feature']:12s}{r['contrast']:>8s}{r['n_subjects']:>6d}"
              f"{r['delta']:>9.4f}{r['d']:>8.3f}{r['q']:>9.4f}{star}")
    print(f"\n{'feature':12s}{'stage':>6s}{'n':>6s}{'net':>9s}{'d':>8s}{'q':>9s}")
    for r in sorted(rows, key=lambda x: x["q"]):
        star = " *" if r["q"] < 0.05 else ""
        print(f"{r['feature']:12s}{r['stage']:>6s}{r['n_subjects']:>6d}"
              f"{r['net']:>9.4f}{r['d']:>8.3f}{r['q']:>9.4f}{star}")

    by_stage = {}
    for sname in STAGES:
        sub = [r for r in rows if r["stage"] == sname]
        by_stage[sname] = {"n_tests": len(sub),
                           "n_sig": int(sum(1 for r in sub if r["q"] < 0.05)),
                           "min_q": round(min((r["q"] for r in sub), default=1.0), 6)}
    out = {"n_blocks": int(n_blk), "pure_blocks": int(pure.sum()), "purity": PURITY,
           "min_blocks_per_cell": MIN_BLOCKS, "n_perm": N_PERM,
           "n_tests": len(rows), "n_sig_q05": n_sig, "by_stage": by_stage, "rows": rows,
           "trends": trends, "contrasts": contrasts,
           "n_trend_sig": int(sum(1 for r in trends if r["q"] < 0.05)),
           "n_contrast_sig": int(sum(1 for r in contrasts if r["q"] < 0.05)),
           "note": "Net coupling = real minus respiratory circular-shift surrogate; unit = subject x stage; joint BH-FDR."}
    out_p = RES / "coupling_significance_blocks.json"
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, out_p)
    _log(f"Saved -> results/coupling_significance_blocks.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
