# -*- coding: utf-8 -*-
"""Discriminative linear probes on shared vs. modality-specific subspaces (CPU-only).

Evaluates whether cross-modal shared representations carry sleep-staging
discriminative information:
1. Loads cached 30-s projection embeddings (`emb_881800b21fed_{eeg,ecg,resp}.npz`,
   994 records, 733,343 epochs x 256 dims).
2. Fits pairwise CCA on the training split (eeg-ecg, eeg-resp, ecg-resp, k
   directions each). For each modality, the shared subspace is the union of
   canonical directions shared with any other modality, and the specific
   subspace is its orthogonal complement.
3. Trains subject-disjoint linear staging probes (full, shared, specific),
   selecting regularization C on validation and evaluating once on test.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "_cache"
KEY = "881800b21fed"          # Cached projection embedding key for 994 records
MODS = ("eeg", "ecg", "resp")
N_CCA = 16                    # Number of CCA directions per modality pair
PROBE_N = 60000               # Max training rows for linear probes to bound CPU runtime
SEED = 1


def load_mod(m):
    z = np.load(CACHE / f"emb_{KEY}_{m}.npz", allow_pickle=False)
    return z["f"].astype(np.float32), z["stage"].astype(np.int64), z["subj"].astype(np.int64)


def split_masks():
    sp = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json")
                    .read_text(encoding="utf-8"))
    recs = sorted(set(sp["train"] + sp["val"] + sp["test"]))
    lab = {}
    for r in sp["train"]:
        lab[r] = "train"
    for r in sp["val"]:
        lab[r] = "val"
    for r in sp["test"]:
        lab[r] = "test"
    return recs, np.array([lab[r] for r in recs])


def proj_from_weights(W):
    """Map weight matrix W [d, k] to orthogonal projector P [d, d] onto its column space."""
    P = W @ np.linalg.pinv(W)
    return P.astype(np.float32)


def _inv_sqrt(C, eps=1e-6):
    """Compute C^(-1/2) via eigendecomposition with eigenvalue floor for stability."""
    w, V = np.linalg.eigh(C.astype(np.float64))
    w = np.clip(w, eps, None)
    return V @ np.diag(w ** -0.5) @ V.T


def fit_cca(A, B, k):
    """Exact SVD-based CCA via SVD of Cxx^(-1/2) Cxy Cyy^(-1/2).

    Returns top-k canonical weight matrices for both modalities (directions are
    not constrained to be orthogonal; orthogonal projection uses pinv).
    """
    n = A.shape[0]
    Af = A.astype(np.float64)
    Bf = B.astype(np.float64)
    Cxx = (Af.T @ Af) / n
    Cyy = (Bf.T @ Bf) / n
    Cxy = (Af.T @ Bf) / n
    Kx, Ky = _inv_sqrt(Cxx), _inv_sqrt(Cyy)
    T = Kx @ Cxy @ Ky
    U, S, Vt = np.linalg.svd(T)
    k = min(k, len(S))
    return ((Kx @ U[:, :k]).astype(np.float32),
            (Ky @ Vt.T[:, :k]).astype(np.float32))


def probe(Xtr, ytr, Xva, yva, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    best = (-1.0, None)
    for C in (0.05, 0.5):
        clf = LogisticRegression(C=C, max_iter=150)
        clf.fit(Xtr, ytr)
        a = float((clf.predict(Xva) == yva).mean())
        if a > best[0]:
            best = (a, C)
    C = best[1]
    clf = LogisticRegression(C=C, max_iter=200)
    clf.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    acc = float((clf.predict(Xte) == yte).mean())
    return acc, C, best[0]


def main():
    rng = np.random.default_rng(SEED)
    recs, rec_split = split_masks()
    X, y, subj = {}, None, None
    for m in MODS:
        f, st, sj = load_mod(m)
        X[m] = f
        if y is None:
            y, subj = st, sj
        else:                    # Verify row alignment across modalities
            assert len(st) == len(y) and np.array_equal(st, y), f"{m} row alignment mismatch"
    row_split = rec_split[subj]
    print(f"n={len(y)}  records={len(recs)}  split rows: " +
          ", ".join(f"{s}={int((row_split == s).sum())}" for s in ("train", "val", "test")), flush=True)

    tr = row_split == "train"
    va = row_split == "val"
    te = row_split == "test"

    # Standardize using training-split statistics only
    for m in MODS:
        mu = X[m][tr].mean(0, keepdims=True)
        sd = X[m][tr].std(0, keepdims=True) + 1e-6
        X[m] = (X[m] - mu) / sd
    print("Standardization complete", flush=True)

    # Pairwise CCA on subsampled training rows
    idx_tr = np.flatnonzero(tr)
    sub = rng.choice(idx_tr, size=min(200000, len(idx_tr)), replace=False)
    W = {m: [] for m in MODS}
    pairs = [("eeg", "ecg"), ("eeg", "resp"), ("ecg", "resp")]
    for a, b in pairs:
        Wa, Wb = fit_cca(X[a][sub], X[b][sub], N_CCA)
        W[a].append(Wa)
        W[b].append(Wb)
        print(f"CCA {a}-{b}: k={Wa.shape[1]} done", flush=True)

    # Shared vs. modality-specific orthogonal decomposition
    Xs, Xp = {}, {}
    for m in MODS:
        Wm = np.concatenate(W[m], axis=1)
        P = proj_from_weights(Wm)
        Xs[m] = X[m] @ P
        Xp[m] = X[m] - Xs[m]
        r = float(np.trace(P) / P.shape[0])
        print(f"{m}: shared subspace dim~={np.linalg.matrix_rank(Wm)}, {r*100:.1f}% of full space", flush=True)

    # Linear probes
    res = {}
    for m in MODS:
        for kind, M in (("full", X[m]), ("shared", Xs[m]), ("specific", Xp[m])):
            sel = np.flatnonzero(tr)
            if len(sel) > PROBE_N:
                sel = rng.choice(sel, PROBE_N, replace=False)
            acc, C, va_acc = probe(M[sel], y[sel],
                                   M[np.flatnonzero(va)], y[va],
                                   M[np.flatnonzero(te)], y[te])
            res[f"{m}/{kind}"] = {"test_acc": acc, "C": C, "val_acc": va_acc}
            print(f"  {m:4s} {kind:8s} test_acc={acc:.4f}  (C={C}, val={va_acc:.4f})", flush=True)

    out = {"cache_key": KEY, "n_epochs": int(len(y)), "n_train_rows": int(tr.sum()),
           "probe_train_rows": PROBE_N, "n_cca": N_CCA, "results": res,
           "reference": {"linear_probe_known": 0.723, "finetune_main_arm": 0.7760}}
    p = ROOT / "results" / "probe_subspace.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    print(f"\nSaved: {p}")


if __name__ == "__main__":
    main()
