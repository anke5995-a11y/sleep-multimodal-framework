#!/usr/bin/env python3
"""Task-Axis & Multi-Resolution Representation Audit.

1. Unified CCA Shared vs. Private Subspace Double Dissociation (k in {8, 16, 32}):
   Using frozen contrastive 30-s embeddings (emb_881800b21fed_{eeg,ecg,resp}.npz, 733,343 epochs x 256),
   evaluates Full, Shared (P_shared), and Private (I - P_shared) subspaces simultaneously on:
     - State Axis: 5-class 30-s sleep staging (Accuracy, macro-F1, subject-mean acc, n=100 test)
     - Event Axis (Epoch): 30-s respiratory event detection (AUROC, AUPRC, aggregated AHI rho)
     - Event Axis (Subject): full-night subject-mean Ridge AHI regression (Spearman rho, AUROC15)
2. Multi-Resolution Representation Geometry & Cross-Cohort Shift:
   - Effective rank (participation ratio) and top-10 variance ratio across 1 Hz, 30 s, and 128 Hz representations.
   - Cross-cohort representation shift (CinC test n=100 vs UCDDB n=25) on 128 Hz EventNet penultimate BiLSTM
     features for ev_eeg_c4, ev_ecg, ev_eeg-ecg, ev_chest, and ev_eeg-resp (standardized Wasserstein & mean L2 shift).

Output: results/fw_representation_audit.json (atomic write).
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
import torch
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "data"))

import eval_ucddb_zero_shot as e4mod  # noqa: E402
from train_event_detector import EPOCH_N, EventNet, SLEEP_STAGES, load_ahi_and_spo2  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "_cache"
H5_OFF = ROOT / "data" / "processed" / "tri_epoch" / "official"
H5_TR = ROOT / "data" / "processed" / "tri_epoch" / "train"
CHEST_DIR = ROOT / "data" / "processed" / "chest_epoch"
EV_DIR = ROOT / "data" / "processed" / "event_labels"
E3_DIR = RES / "event_e3"
OUT = RES / "fw_representation_audit.json"

KEY = "881800b21fed"
MODS = ("eeg", "ecg", "resp")
SEED = 1
PROBE_N = 60000


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _inv_sqrt(C: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    w, V = np.linalg.eigh(C.astype(np.float64))
    w = np.clip(w, eps, None)
    return V @ np.diag(w ** -0.5) @ V.T


def fit_cca(A: np.ndarray, B: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = A.shape[0]
    Af, Bf = A.astype(np.float64), B.astype(np.float64)
    Cxx = (Af.T @ Af) / n
    Cyy = (Bf.T @ Bf) / n
    Cxy = (Af.T @ Bf) / n
    Kx, Ky = _inv_sqrt(Cxx), _inv_sqrt(Cyy)
    U, S, Vt = np.linalg.svd(Kx @ Cxy @ Ky)
    k = min(k, len(S))
    return (Kx @ U[:, :k]).astype(np.float32), (Ky @ Vt.T[:, :k]).astype(np.float32), S[:k]


def proj_from_weights(W: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(W.astype(np.float64), mode="reduced")
    return (Q @ Q.T).astype(np.float32)


def effective_rank(X: np.ndarray) -> dict:
    Xc = X.astype(np.float64) - X.mean(0, keepdims=True)
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)[::-1]
    s1 = float(eig.sum())
    s2 = float((eig ** 2).sum())
    pr = (s1 * s1 / s2) if s2 > 0 else 0.0
    top10 = float(eig[:10].sum() / s1) if s1 > 0 else 0.0
    return {"dim": int(X.shape[1]), "participation_ratio": round(pr, 2), "top10_var_frac": round(top10, 4)}


def load_aligned_event_labels(recs: list[str], subj_arr: np.ndarray, stage_arr: np.ndarray) -> np.ndarray:
    """Align per-epoch binary respiratory event labels to the exact 733,343 rows of emb_{KEY}."""
    ev_chunks = []
    for si, rec in enumerate(recs):
        n_rows = int((subj_arr == si).sum())
        if n_rows == 0:
            continue
        with h5py.File(H5_OFF / f"{rec}.h5", "r") as f:
            keep = f["keep"][:].astype(bool)
            stg = f["stage"][:].astype(np.int8)
        idx = np.flatnonzero(keep & (stg >= 0))
        if len(idx) != n_rows:
            raise AssertionError(f"Row mismatch on {rec}: idx={len(idx)} vs emb={n_rows}")
        ev = np.load(EV_DIR / f"{rec}.npy").astype(np.int8)
        ev_chunks.append(ev[idx])
    ev_all = np.concatenate(ev_chunks, axis=0)
    assert len(ev_all) == len(stage_arr), f"Total event len {len(ev_all)} != stage len {len(stage_arr)}"
    return ev_all


def fit_eval_probe_stage(Xtr, ytr, Xva, yva, Xte, yte, subj_te) -> dict:
    best_a, best_C = -1.0, 0.5
    for C in (0.05, 0.5):
        clf = LogisticRegression(C=C, max_iter=150)
        clf.fit(Xtr, ytr)
        a = float((clf.predict(Xva) == yva).mean())
        if a > best_a:
            best_a, best_C = a, C
    clf = LogisticRegression(C=best_C, max_iter=200)
    clf.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    pred = clf.predict(Xte)
    acc = float((pred == yte).mean())
    mf1 = float(f1_score(yte, pred, average="macro"))
    per_s = [float((pred[subj_te == s] == yte[subj_te == s]).mean()) for s in np.unique(subj_te)]
    return {"acc": round(acc * 100.0, 3), "macro_f1": round(mf1, 4), "subj_mean_acc": round(float(np.mean(per_s)) * 100.0, 3), "C": best_C}


def fit_eval_probe_event(Xtr, ytr, Xva, yva, Xte, yte, subj_te, ahi_by_subj: dict[int, float]) -> dict:
    best_ap, best_C = -1.0, 0.5
    for C in (0.05, 0.5):
        clf = LogisticRegression(C=C, max_iter=150, class_weight="balanced")
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
        ap = float(average_precision_score(yva, p))
        if ap > best_ap:
            best_ap, best_C = ap, C
    clf = LogisticRegression(C=best_C, max_iter=200, class_weight="balanced")
    clf.fit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]))
    p_te = clf.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, p_te))
    ap = float(average_precision_score(yte, p_te))
    # Subject-level aggregated probability vs AHI
    s_ids = np.unique(subj_te)
    sc = np.array([float(p_te[subj_te == s].mean()) for s in s_ids])
    yy = np.array([ahi_by_subj.get(int(s), np.nan) for s in s_ids])
    ok = np.isfinite(yy)
    rho = float(spearmanr(sc[ok], yy[ok]).statistic)
    au15 = float(roc_auc_score((yy[ok] >= 15.0).astype(int), sc[ok]))
    return {"epoch_auroc": round(auc, 4), "epoch_auprc": round(ap, 4), "agg_ahi_rho": round(rho, 4), "agg_au15": round(au15, 4), "C": best_C}


def fit_eval_subject_ahi(X_all: np.ndarray, subj_arr: np.ndarray, rec_split: np.ndarray, ahi_vec: np.ndarray) -> dict:
    n_rec = len(rec_split)
    S = np.full((n_rec, X_all.shape[1]), np.nan, dtype=np.float64)
    for si in range(n_rec):
        m = subj_arr == si
        if m.any():
            S[si] = X_all[m].mean(axis=0)
    ok = np.isfinite(ahi_vec) & np.isfinite(S).all(1)
    tr = ok & (rec_split == "train")
    va = ok & (rec_split == "val")
    te = ok & (rec_split == "test")
    mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-6
    Atr, Ava, Ate = (S[tr] - mu) / sd, (S[va] - mu) / sd, (S[te] - mu) / sd
    ytr, yva, yte = np.log1p(ahi_vec[tr]), np.log1p(ahi_vec[va]), ahi_vec[te]
    y0 = float(ytr.mean())
    yc = ytr - y0
    w_eig, V = np.linalg.eigh(Atr.T @ Atr)
    vty = V.T @ (Atr.T @ yc)
    best_mse, best_coef, best_a = float("inf"), None, 100.0
    for a in (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0):
        coef = V @ (vty / (np.maximum(w_eig, 0.0) + a))
        mse = float(np.mean((Ava @ coef + y0 - yva) ** 2))
        if mse < best_mse:
            best_mse, best_coef, best_a = mse, coef, a
    pred = Ate @ best_coef + y0
    rho = float(spearmanr(pred, yte).statistic)
    au15 = float(roc_auc_score((yte >= 15.0).astype(int), pred))
    return {"n_test": int(te.sum()), "ahi_rho": round(rho, 4), "au15": round(au15, 4), "alpha": best_a}


@torch.no_grad()
def analyze_e3_cross_cohort_shift(test_recs: list[str]) -> dict:
    """Extract penultimate BiLSTM representations of 128 Hz EventNet models on CinC test (n=100) vs UCDDB (n=25)
    to quantify cross-cohort distribution shift per modality."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"== Computing 128 Hz EventNet penultimate representation geometry & CinC->UCDDB shift (device={dev})...")

    # Load UCDDB once
    rec_ids_u = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    ucddb = e4mod.load_all_ucddb(rec_ids_u)

    # Load CinC test waveforms for eeg/ecg/resp/chest
    cinc_w = []
    for r in test_recs:
        with h5py.File(H5_TR / f"{r}.h5", "r") as f:
            keep = f["keep"][:].astype(bool)
            st = f["stage"][:].astype(np.int8)
            idx = np.flatnonzero(keep & (st >= 0))
            d = {m: torch.from_numpy(np.ascontiguousarray(f[m][:][idx], dtype=np.float32)) for m in ("eeg", "ecg", "resp")}
        cp = CHEST_DIR / f"{r}.npy"
        if cp.exists():
            arr = np.load(cp, mmap_mode="r")
            d["chest"] = torch.from_numpy(np.ascontiguousarray(arr[idx], dtype=np.float32))
        cinc_w.append(d)

    out = {}
    for arm in ("ev_eeg_c4", "ev_ecg", "ev_eeg-ecg", "ev_chest", "ev_eeg-resp"):
        ck = torch.load(E3_DIR / f"{arm}_seed0" / "best.pt", map_location="cpu", weights_only=False)
        a = ck["args"]
        mods = list(a["modalities_list"])
        model = EventNet(mods, int(a.get("fuse_dim", 128)), int(a.get("seq_hidden", 128)), float(a.get("dropout", 0.1))).to(dev)
        model.load_state_dict(ck["model"])
        model.eval()

        # Hook penultimate input to final linear head
        buf = []
        def hook_fn(_mod, inp, _out):
            buf.append(inp[0].detach().float().cpu().numpy())
        h = model.head.register_forward_hook(hook_fn)

        def collect(recs_list, is_ucd: bool) -> np.ndarray:
            feats = []
            for item in recs_list:
                buf.clear()
                x = {m: (item["x"][m] if is_ucd else item[m]).unsqueeze(0).to(dev) for m in mods}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    _ = model(x)
                f_rec = buf[0][0]  # (T, D)
                # Subsample evenly up to 150 epochs per subject for balanced representation stats
                step = max(1, len(f_rec) // 150)
                feats.append(f_rec[::step])
            return np.concatenate(feats, axis=0)

        F_cinc = collect(cinc_w, False)
        F_ucd = collect(ucddb, True)
        h.remove()

        # Standardize by CinC test stats so shifts are directly comparable across arms!
        mu_c = F_cinc.mean(0)
        sd_c = F_cinc.std(0) + 1e-6
        Zc = (F_cinc - mu_c) / sd_c
        Zu = (F_ucd - mu_c) / sd_c

        mean_shift_l2 = float(np.linalg.norm(Zu.mean(0)) / np.sqrt(Zc.shape[1]))
        std_shift_mae = float(np.mean(np.abs(Zu.std(0) - 1.0)))
        w1_per_dim = [float(wasserstein_distance(Zc[:, j], Zu[:, j])) for j in range(Zc.shape[1])]
        er_cinc = effective_rank(F_cinc)
        er_ucd = effective_rank(F_ucd)

        out[arm] = {
            "cinc_geom": er_cinc,
            "ucddb_geom": er_ucd,
            "mean_shift_rms_z": round(mean_shift_l2, 4),
            "std_shift_mae": round(std_shift_mae, 4),
            "wasserstein_mean": round(float(np.mean(w1_per_dim)), 4),
            "wasserstein_median": round(float(np.median(w1_per_dim)), 4),
            "wasserstein_p90": round(float(np.percentile(w1_per_dim, 90)), 4),
        }
        _log(f"  [128Hz shift] {arm:12s}: PR(CinC)={er_cinc['participation_ratio']:5.1f} | W1_mean={out[arm]['wasserstein_mean']:.3f} W1_p90={out[arm]['wasserstein_p90']:.3f} mean_z={mean_shift_l2:.3f}")
    return out


def main() -> None:
    t0 = time.time()
    _log("== Task-Axis & Multi-Resolution Representation Audit")

    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    recs = sorted(set(splits["train"] + splits["val"] + splits["test"]))
    lab = {r: k for k in ("train", "val", "test") for r in splits[k]}
    rec_split = np.array([lab[r] for r in recs])
    test_recs = sorted(splits["test"])

    ahi_map, _ = load_ahi_and_spo2(RES)
    ahi_vec = np.array([ahi_map.get(r, np.nan) for r in recs], dtype=np.float64)
    ahi_by_subj = {i: float(ahi_vec[i]) for i in range(len(recs)) if np.isfinite(ahi_vec[i])}

    X, y_stage, subj = {}, None, None
    for m in MODS:
        z = np.load(CACHE / f"emb_{KEY}_{m}.npz", allow_pickle=False)
        X[m] = z["f"].astype(np.float32)
        if y_stage is None:
            y_stage, subj = z["stage"].astype(np.int64), z["subj"].astype(np.int64)
        else:
            assert np.array_equal(z["stage"], y_stage) and np.array_equal(z["subj"], subj)

    y_event = load_aligned_event_labels(recs, subj, y_stage)
    row_split = rec_split[subj]
    tr, va, te = (row_split == "train"), (row_split == "val"), (row_split == "test")
    _log(f"  Aligned rows={len(y_stage)} (train={tr.sum()}, val={va.sum()}, test={te.sum()}), event_pos_rate={y_event.mean():.4f}")

    # Standardize embeddings strictly on train
    for m in MODS:
        mu = X[m][tr].mean(0, keepdims=True)
        sd = X[m][tr].std(0, keepdims=True) + 1e-6
        X[m] = (X[m] - mu) / sd

    # Geometry of A1 30-s embeddings & 1 Hz features
    rng = np.random.default_rng(SEED)
    tr_idx = np.flatnonzero(tr)
    va_idx = np.flatnonzero(va)
    te_idx = np.flatnonzero(te)
    sub_tr = rng.choice(tr_idx, size=min(PROBE_N, len(tr_idx)), replace=False)
    sub_va = rng.choice(va_idx, size=min(25000, len(va_idx)), replace=False)

    a1_geom = {m: effective_rank(X[m][sub_tr]) for m in MODS}
    z_e2 = np.load(CACHE / "e2_sensor_coupling_994.npz", allow_pickle=False)
    e2_ok = np.isfinite(z_e2["uni"][:, 3, :]).all(1)
    e2_geom = {
        "uni_63": effective_rank(z_e2["uni"][e2_ok, 3, :]),
        "coupling_60": effective_rank(z_e2["cr"][e2_ok, 3, :]),
    }

    # CCA shared vs private across k in {8, 16, 32} on one fixed 200k train subsample
    subspace_results = {}
    ortho_errors = {}
    cca_idx = rng.choice(tr_idx, size=min(200000, len(tr_idx)), replace=False)
    for k in (16, 8, 32):
        _log(f"  Running CCA Shared vs Private Double Dissociation (k={k})...")
        pairs = [("eeg", "resp"), ("eeg", "ecg"), ("ecg", "resp")]
        W_by_m = {m: [] for m in MODS}
        cca_corrs = {}
        for m1, m2 in pairs:
            w1, w2, s = fit_cca(X[m1][cca_idx], X[m2][cca_idx], k)
            W_by_m[m1].append(w1)
            W_by_m[m2].append(w2)
            cca_corrs[f"{m1}-{m2}"] = [round(float(v), 4) for v in s[:5]]

        k_res = {"cca_top5_corrs": cca_corrs, "modalities": {}}
        for m in MODS:
            P_sh = proj_from_weights(np.hstack(W_by_m[m]))
            P_pr = np.eye(P_sh.shape[0], dtype=np.float32) - P_sh
            err = float(np.linalg.norm(P_sh @ P_pr))
            ortho_errors[f"k{k}_{m}"] = err
            assert err < 1e-4, f"Orthogonality failed: {err}"

            X_full = X[m]
            X_sh = X_full @ P_sh
            X_pr = X_full @ P_pr

            m_dict = {}
            for sub_name, X_sub in (("full", X_full), ("shared", X_sh), ("private", X_pr)):
                st_res = fit_eval_probe_stage(X_sub[sub_tr], y_stage[sub_tr], X_sub[sub_va], y_stage[sub_va], X_sub[te_idx], y_stage[te_idx], subj[te_idx])
                ev_res = fit_eval_probe_event(X_sub[sub_tr], y_event[sub_tr], X_sub[sub_va], y_event[sub_va], X_sub[te_idx], y_event[te_idx], subj[te_idx], ahi_by_subj)
                ahi_res = fit_eval_subject_ahi(X_sub, subj, rec_split, ahi_vec)
                m_dict[sub_name] = {"state_staging": st_res, "event_epoch": ev_res, "event_subject_ahi": ahi_res}
            k_res["modalities"][m] = m_dict
            _log(
                f"    [k={k:2d} {m:4s}] State acc: full={m_dict['full']['state_staging']['acc']:.2f} "
                f"sh={m_dict['shared']['state_staging']['acc']:.2f} pr={m_dict['private']['state_staging']['acc']:.2f} | "
                f"Event AUC: full={m_dict['full']['event_epoch']['epoch_auroc']:.3f} "
                f"sh={m_dict['shared']['event_epoch']['epoch_auroc']:.3f} pr={m_dict['private']['event_epoch']['epoch_auroc']:.3f} | "
                f"Subj AHI ρ: full={m_dict['full']['event_subject_ahi']['ahi_rho']:.3f} "
                f"sh={m_dict['shared']['event_subject_ahi']['ahi_rho']:.3f} pr={m_dict['private']['event_subject_ahi']['ahi_rho']:.3f}"
            )
        subspace_results[f"k_{k}"] = k_res

    e3_shift = analyze_e3_cross_cohort_shift(test_recs)

    out = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cache_key": KEY,
            "n_epochs": int(len(y_stage)),
            "n_test_subjects": int(len(test_recs)),
            "ortho_max_error": round(max(ortho_errors.values()), 8),
            "elapsed_s": round(time.time() - t0, 1),
        },
        "geometry": {"e2_1hz": e2_geom, "a1_30s": a1_geom},
        "cca_double_dissociation": subspace_results,
        "e3_128hz_cross_cohort_shift": e3_shift,
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Representation audit done -> {OUT} ({out['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
