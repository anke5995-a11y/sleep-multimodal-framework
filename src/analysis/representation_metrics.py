"""Evaluation metrics for multimodal shared representation spaces.

Implements alignment, uniformity, spectral effective rank, linear CKA,
cross-covariance subspace diagnostics, chunked cross-modal retrieval,
and group-aware linear probing using NumPy and scikit-learn.

Key numerical conventions:
1. `uniformity` uses squared Euclidean distance (d^2 = 2 - 2 * cos) so complete
   collapse yields 0.0 (maximum/worst) while well-spread embeddings are negative.
2. `participation_ratio` guards against constant inputs by returning 1.0 instead of NaN.
3. Collapse diagnostics should be inspected per modality alongside cross-covariance
   spectra, since alignment alone is minimized under complete collapse.
"""

from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

# ------------------------ Basic Metrics ------------------------


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with zero-vector protection (returns zeros, not NaN)."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def alignment(z_a: np.ndarray, z_b: np.ndarray) -> float:
    """Mean squared Euclidean distance between normalized positive pairs (Wang & Isola)."""
    a, b = l2_normalize(z_a), l2_normalize(z_b)
    return float(((a - b) ** 2).sum(axis=1).mean())


def uniformity(z: np.ndarray, t: float = 2.0) -> float:
    """Log mean Gaussian potential over pairwise squared distances d^2 = 2 - 2 * cos.

    Collapsed embeddings yield d^2 = 0 -> 0.0 (worst); more uniform embeddings
    yield more negative values.
    """
    z = l2_normalize(z)
    sq = 2.0 - 2.0 * (z @ z.T)
    iu = np.triu_indices(len(z), k=1)
    if len(iu[0]) == 0:
        return float("nan")
    return float(np.log(np.mean(np.exp(-t * sq[iu]))))


def participation_ratio(z: np.ndarray) -> float:
    """Effective rank (exponential of singular-value spectral entropy); returns 1.0 for constant input."""
    x = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    energy = s ** 2
    total = energy.sum()
    if total <= 1e-12:
        return 1.0
    p = energy / total
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def per_dim_std(z: np.ndarray) -> tuple[float, float]:
    """Return (min, median) per-dimension standard deviation; near-zero min signals dimensional collapse."""
    s = z.std(axis=0)
    return float(s.min()), float(np.median(s))


def cka_linear(z_a: np.ndarray, z_b: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (CKA), invariant to orthogonal transforms and isotropic scaling."""
    a = z_a - z_a.mean(axis=0, keepdims=True)
    b = z_b - z_b.mean(axis=0, keepdims=True)
    num = np.linalg.norm(a.T @ b, "fro") ** 2
    den = np.linalg.norm(a.T @ a, "fro") * np.linalg.norm(b.T @ b, "fro")
    return float(num / den) if den > 1e-12 else 0.0


# -------- Shared Subspace: Cross-Covariance Spectrum & Permutation Null --------


def cross_cov_spectrum(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """Singular-value spectrum of the cross-covariance matrix after centering and per-dimension standardization."""
    a = z_a - z_a.mean(axis=0, keepdims=True)
    b = z_b - z_b.mean(axis=0, keepdims=True)
    a /= np.maximum(a.std(axis=0, keepdims=True), 1e-8)
    b /= np.maximum(b.std(axis=0, keepdims=True), 1e-8)
    return np.linalg.svd(a.T @ b / len(a), compute_uv=False)


def diagnose_shared_subspace(z_a: np.ndarray, z_b: np.ndarray,
                             n_permutations: int = 200,
                             seed: int = 0) -> dict:
    """Compare the observed cross-covariance spectrum against a row-permutation null.

    True pairings concentrate cross-covariance energy into fewer singular values
    (lower participation ratio and higher top-1 energy fraction) than shuffled pairs,
    so `detects_shared` requires `pr < pr_null_p05` and `top1_frac > top1_frac_null_p95`.

    Collapse caveat: if either modality is near-constant, zero-variance protection sets
    `pr = 1.0`; always verify `std_min_a` and `std_min_b` are non-degenerate.
    """
    rng = np.random.default_rng(seed)
    obs = cross_cov_spectrum(z_a, z_b)
    obs_energy = obs ** 2
    obs_top1 = float(obs_energy[0] / max(obs_energy.sum(), 1e-12))

    null_pr, null_top1 = [], []
    n = len(z_b)
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        s = cross_cov_spectrum(z_a, z_b[perm])
        e = s ** 2
        if e.sum() <= 1e-12:
            null_pr.append(1.0)
        else:
            p = e / e.sum()
            null_pr.append(float(np.exp(-(p * np.log(p + 1e-12)).sum())))
        null_top1.append(float(e[0] / max(e.sum(), 1e-12)))

    null_pr = np.array(null_pr)
    null_top1 = np.array(null_top1)
    e_obs = obs_energy
    pr_obs = 1.0 if e_obs.sum() <= 1e-12 else float(
        np.exp(-((e_obs / e_obs.sum()) * np.log(e_obs / e_obs.sum() + 1e-12)).sum()))

    std_a = z_a.std(axis=0)
    std_b = z_b.std(axis=0)
    return {
        "pr": pr_obs,
        "pr_null_mean": float(null_pr.mean()),
        "pr_null_p05": float(np.percentile(null_pr, 5)),
        "top1_frac": obs_top1,
        "top1_frac_null_mean": float(null_top1.mean()),
        "top1_frac_null_p95": float(np.percentile(null_top1, 95)),
        # True pairing concentrates spectral energy (lower PR and higher top-1 fraction)
        "detects_shared": bool(pr_obs < np.percentile(null_pr, 5)
                               and obs_top1 > np.percentile(null_top1, 95)),
        "std_min_a": float(std_a.min()), "std_median_a": float(np.median(std_a)),
        "std_min_b": float(std_b.min()), "std_median_b": float(np.median(std_b)),
        "spectrum_top20": obs[:20].tolist(),
    }


# ------------------------ Retrieval ------------------------


def retrieval(z_query: np.ndarray, z_gallery: np.ndarray,
              q_meta: Optional[list[tuple]] = None,
              g_meta: Optional[list[tuple]] = None,
              exclude_radius: Optional[int] = 10,
              ks=(1, 5),
              chunk_size: int = 512) -> dict:
    """Exact chunked cross-modal retrieval over a fixed gallery without O(N^2) memory.

    Args:
        z_query, z_gallery: Arrays of shape [N, d] where row i is the true pair.
        q_meta, g_meta: Optional [(subject_id, epoch_idx), ...] tuples for masking
            and auditing temporally adjacent same-subject candidates.
        exclude_radius: Mask same-subject candidates with `|delta_epoch| <= radius`
            (excluding the true diagonal match) to prevent temporal-autocorrelation leakage.

    Returns:
        Dict containing top-k recall, median rank, MRR, and near-neighbor top-1 hit rate.
    """
    zq = l2_normalize(z_query).astype(np.float32, copy=False)
    zg = l2_normalize(z_gallery).astype(np.float32, copy=False)
    n = len(zq)
    ranks = np.empty(n, dtype=np.int64)
    col_idx = np.arange(n, dtype=np.int64)

    has_meta = (q_meta is not None) and (g_meta is not None)
    if has_meta:
        g_subj = np.array([m[0] for m in g_meta])
        g_ep = np.array([m[1] for m in g_meta], dtype=np.int64)
        q_subj = np.array([m[0] for m in q_meta])
        q_ep = np.array([m[1] for m in q_meta], dtype=np.int64)
        audit_rad = int(exclude_radius) if exclude_radius is not None else 10
    near_hits = 0

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        rows = np.arange(s, e, dtype=np.int64)
        sim_c = zq[s:e] @ zg.T  # [B, N]

        near_mask = None
        if has_meta:
            near_mask = (g_subj[None, :] == q_subj[s:e, None]) & (
                np.abs(g_ep[None, :] - q_ep[s:e, None]) <= audit_rad
            )
            near_mask[np.arange(e - s), rows] = False
            if exclude_radius is not None:
                sim_c[near_mask] = -np.inf

        diag = sim_c[np.arange(e - s), rows]
        greater = (sim_c > diag[:, None]).sum(axis=1)
        ties_before = ((sim_c == diag[:, None]) & (col_idx[None, :] < rows[:, None])).sum(axis=1)
        ranks[s:e] = greater + ties_before

        if has_meta and near_mask is not None:
            top1_cols = np.argmax(sim_c, axis=1)
            near_hits += int(near_mask[np.arange(e - s), top1_cols].sum())

    out = {f"top{k}": float((ranks < k).mean()) for k in ks}
    out["median_rank"] = float(np.median(ranks))
    out["mrr"] = float((1.0 / (ranks + 1)).mean())
    out["near_neighbor_top1_rate"] = float(near_hits / max(n, 1)) if has_meta else 0.0
    return out


# -------- Group-Aware Linear Probes & Permutation Null --------


def _clamp_folds(groups: np.ndarray, n_folds: int) -> int:
    """Clamp fold count to available subject groups (at least 2 folds)."""
    return max(2, min(n_folds, len(np.unique(groups))))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def ridge_probe_grouped(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                        n_folds: int = 5, alpha: float = 1.0) -> dict:
    """Subject-grouped Ridge regression probe to prevent within-subject temporal leakage.

    Returns out-of-fold overall R^2 along with fold-wise mean and standard deviation.
    """
    n_folds = _clamp_folds(groups, n_folds)
    gkf = GroupKFold(n_splits=n_folds)
    preds = np.full(len(y), np.nan, dtype=np.float64)
    fold_r2 = []
    for tr, te in gkf.split(X, y, groups):
        xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-8
        ym = y[tr].mean()
        model = Ridge(alpha=alpha)
        model.fit((X[tr] - xm) / xs, y[tr] - ym)
        p = model.predict((X[te] - xm) / xs) + ym
        preds[te] = p
        fold_r2.append(_r2(y[te], p))
    ok = ~np.isnan(preds)
    return {
        "r2": _r2(y[ok], preds[ok]),
        "fold_r2_mean": float(np.mean(fold_r2)),
        "fold_r2_std": float(np.std(fold_r2)),
    }


def ridge_probe_null(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     n_permutations: int = 200, n_folds: int = 5,
                     alpha: float = 1.0, seed: int = 0) -> dict:
    """Empirical permutation null for `ridge_probe_grouped` obtained by shuffling y."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_permutations):
        yp = y[rng.permutation(len(y))]
        null.append(ridge_probe_grouped(X, yp, groups, n_folds=n_folds, alpha=alpha)["r2"])
    null = np.array(null)
    return {
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "null_std": float(null.std()),
    }


def stage_probe(X: np.ndarray, y_stage: np.ndarray, groups: np.ndarray,
                n_folds: int = 5, max_iter: int = 500) -> dict:
    """Subject-grouped multinomial logistic regression probe for sleep-stage decoding."""
    n_folds = _clamp_folds(groups, n_folds)
    gkf = GroupKFold(n_splits=n_folds)
    accs = []
    for tr, te in gkf.split(X, y_stage, groups):
        xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-8
        clf = LogisticRegression(max_iter=max_iter)   # Defaults to multinomial for multi-class targets
        clf.fit((X[tr] - xm) / xs, y_stage[tr])
        accs.append(float((clf.predict((X[te] - xm) / xs) == y_stage[te]).mean()))
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs))}


def regress_out(X: np.ndarray, y_stage: np.ndarray) -> np.ndarray:
    """Linearly regress sleep-stage one-hot indicators out of representations.

    Note: Fits on the full dataset and is intended only for exploratory checks.
    For leak-free confound control, use `residualize_stage_cv`.
    """
    n_classes = int(y_stage.max()) + 1
    onehot = np.eye(n_classes)[y_stage]
    design = np.hstack([onehot, np.ones((len(y_stage), 1))])
    coef, *_ = np.linalg.lstsq(design, X, rcond=None)
    return X - design @ coef


def residualize_stage_cv(X: np.ndarray, y_stage: np.ndarray, groups: np.ndarray,
                         n_folds: int = 5) -> np.ndarray:
    """Cross-validated removal of sleep-stage variance without subject leakage.

    For each GroupKFold split, fits OLS projection of X onto stage one-hot indicators
    on the training subjects and subtracts that projection from held-out test subjects.
    """
    n_classes = int(y_stage.max()) + 1
    onehot = np.eye(n_classes)[y_stage]
    design = np.hstack([onehot, np.ones((len(y_stage), 1))])
    out = np.empty_like(X)
    n_folds = _clamp_folds(groups, n_folds)
    gkf = GroupKFold(n_splits=n_folds)
    for tr, te in gkf.split(X, y_stage, groups):
        coef, *_ = np.linalg.lstsq(design[tr], X[tr], rcond=None)
        out[te] = X[te] - design[te] @ coef
    return out
