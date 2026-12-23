#!/usr/bin/env python3
"""End-to-end sequence respiratory event detector with bottom-up AHI aggregation.

Trains a CNN + BiLSTM sequence model on 30 s epochs (128 Hz) for binary respiratory
event detection across single- or multi-modality combinations (`eeg`, `ecg`, `resp`,
`chest`), then evaluates two layers:
  Layer A: per-epoch respiratory event detection (AUROC, AUPRC, F1 with threshold
           selected strictly on the validation set).
  Layer B: parameter-free bottom-up probability integration across short windows
           (`from_sleep_onset` & `from_start`: 10/20/30/60/90 min / full) and
           10-min stage-pure blocks (W / Light / N3 / REM) against AHI and SpO2.

Data and protocol:
- Default waveforms: `data/processed/tri_epoch/train` + `data/processed/chest_epoch/{rec}.npy`.
- Splits: `data/processed/tri_epoch/splits.json` (asserts `seed == 1`, subject-level 795/99/100).
- Model selection: best validation AUPRC saved atomically to `best.pt`, followed by
  post-training checkpoint reload verification on the validation set.

Usage:
    python scripts/train_event_detector.py --modalities eeg,ecg \\
        --init-a1 results/loo_cl/a1_994_d256/best.pt --smoke
    python scripts/train_event_detector.py --modalities eeg,ecg \\
        --init-a1 results/loo_cl/a1_994_d256/best.pt --seed 0 --name ev_eeg-ecg_seed0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.signal as ss
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
for _p in ("src/analysis", "src", str(ROOT / "scripts")):
    sys.path.insert(0, str(ROOT / _p) if not Path(_p).is_absolute() else _p)

from models.shared_space import EEGEncoder  # noqa: E402
from train_contrastive_pretrain import ConvStack  # noqa: E402

EPOCH_N = 3840          # 30 s @ 128 Hz
SLEEP_STAGES = (1, 2, 3, 4)
WIN_MIN = (10, 20, 30, 60, 90)
AHI_CUTS = (5, 15, 30)
BLOCK_EP = 20           # 10 min = 20 epochs
BLOCK_MIN_KEPT = 15
PURITY_CUT = 0.70
N_DRAW = 200
RECIPE_VERSION = "e3-event-detector-20261129"
VALID_MODS = ("eeg", "ecg", "resp", "chest")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- Data
class EventSeqStore:
    """Load kept epochs (float16 in memory) alongside per-epoch respiratory event labels and metadata."""

    def __init__(self, data_dir: Path, event_dir: Path, records: list[str],
                 mods: list[str], chest_dir: Path | None = None, min_epochs: int = 8,
                 chest_lowpass_hz: float = 0.0):
        self.recs: list[dict] = []
        self.skipped: list[tuple[str, str]] = []
        self.mods = list(mods)
        sos_lp = (ss.butter(4, float(chest_lowpass_hz), btype="low", fs=128.0, output="sos")
                  if chest_lowpass_hz and chest_lowpass_hz > 0 else None)
        for rec in records:
            h5_p = data_dir / f"{rec}.h5"
            ev_p = event_dir / f"{rec}.npy"
            if not h5_p.exists():
                self.skipped.append((rec, "missing_h5"))
                continue
            if not ev_p.exists():
                self.skipped.append((rec, "missing_event"))
                continue
            with h5py.File(h5_p, "r") as f:
                keep = f["keep"][:].astype(bool)
                stage = f["stage"][:].astype(np.int8)
                mask = keep & (stage >= 0)
                idx = np.flatnonzero(mask)
                if len(idx) < min_epochs:
                    self.skipped.append((rec, "too_short"))
                    continue
                ev_all = np.load(ev_p)
                if ev_all.size != stage.size:
                    raise AssertionError(f"{rec}: event len {ev_all.size} != stage len {stage.size}")
                x = {}
                for m in mods:
                    if m == "chest":
                        assert chest_dir is not None, "--chest-dir is required when using the chest modality"
                        cp = chest_dir / f"{rec}.npy"
                        if not cp.exists():
                            raise FileNotFoundError(f"Missing chest cache: {cp}")
                        arr = np.load(cp, mmap_mode="r")
                        if arr.shape[0] != stage.size:
                            raise AssertionError(f"{rec}: chest len {arr.shape[0]} != stage len {stage.size}")
                        if sos_lp is not None:
                            # Sanitize non-finite values and run zero-phase SOS low-pass filter in float64.
                            flat = np.nan_to_num(np.asarray(arr, dtype=np.float64).reshape(-1),
                                                 nan=0.0, posinf=0.0, neginf=0.0)
                            flt = ss.sosfiltfilt(sos_lp, flat)
                            mu, sd = float(flt.mean()), float(flt.std())
                            if sd > 1e-8:
                                flt = (flt - mu) / sd
                            flt = np.clip(np.nan_to_num(flt, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)
                            ep_flt = flt.reshape(arr.shape)
                            x[m] = torch.from_numpy(np.ascontiguousarray(ep_flt[idx], dtype=np.float16))
                        else:
                            x[m] = torch.from_numpy(np.ascontiguousarray(arr[idx], dtype=np.float16))
                    else:
                        x[m] = torch.from_numpy(np.ascontiguousarray(f[m][:][idx], dtype=np.float16))
                y = torch.from_numpy(np.ascontiguousarray(ev_all[idx], dtype=np.int8))
                st_kept = stage[idx].astype(np.int8)
            self.recs.append({
                "name": rec,
                "x": x,
                "y": y,
                "stage": st_kept,
                "raw_idx": idx.astype(np.int64),
                "n": int(len(idx)),
            })
        self.n_epochs = int(sum(r["n"] for r in self.recs))
        self.n_pos = int(sum(int(r["y"].sum()) for r in self.recs))

    def chunks(self, seq_len: int, min_tail: int = 8) -> list[tuple[int, int, int]]:
        out = []
        for ri, r in enumerate(self.recs):
            cs = [(s, min(s + seq_len, r["n"])) for s in range(0, r["n"], seq_len)]
            if len(cs) > 1 and cs[-1][1] - cs[-1][0] < min_tail:
                cs = cs[:-1]
            out.extend((ri, s, e) for s, e in cs)
        return out


def make_batch(store: EventSeqStore, items: list[tuple[int, int, int]], device: str):
    mods = store.mods
    Lmax = max(e - s for _, s, e in items)
    B = len(items)
    xb = {m: torch.zeros(B, Lmax, EPOCH_N, dtype=torch.float32) for m in mods}
    yb = torch.zeros(B, Lmax, dtype=torch.float32)
    mb = torch.zeros(B, Lmax, dtype=torch.float32)
    for i, (ri, s, e) in enumerate(items):
        r = store.recs[ri]
        ln = e - s
        for m in mods:
            xb[m][i, :ln] = r["x"][m][s:e].float()
        yb[i, :ln] = r["y"][s:e].float()
        mb[i, :ln] = 1.0
    return (
        {m: v.to(device, non_blocking=True) for m, v in xb.items()},
        yb.to(device, non_blocking=True),
        mb.to(device, non_blocking=True),
    )


# ---------------------------------------------------------------- Model
class EventNet(nn.Module):
    """Multimodal encoder (compatible with contrastive pretraining) + adapters + BiLSTM + binary event head."""

    def __init__(self, mods: list[str], fuse_dim: int = 128, seq_hidden: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.mods = list(mods)
        dims = {}
        if "eeg" in self.mods:
            self.eeg = EEGEncoder(in_channels=1, dropout=dropout)
            dims["eeg"] = self.eeg.out_dim
        if "ecg" in self.mods:
            self.ecg = ConvStack(dropout=dropout)
            dims["ecg"] = self.ecg.out_dim
        if "resp" in self.mods:
            self.resp = ConvStack(widths=(16, 32, 64), kernels=(15, 9, 7),
                                  strides=(4, 2, 2), dropout=dropout)
            dims["resp"] = self.resp.out_dim
        if "chest" in self.mods:
            self.chest = ConvStack(widths=(16, 32, 64), kernels=(15, 9, 7),
                                   strides=(4, 2, 2), dropout=dropout)
            dims["chest"] = self.chest.out_dim
        self.adapt = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(dims[m], fuse_dim), nn.ReLU(True))
            for m in self.mods
        })
        self.seq = nn.LSTM(fuse_dim * len(self.mods), seq_hidden, num_layers=1,
                           batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(seq_hidden * 2, 1)

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """x: {m: [B, L, T]} -> logits [B, L]."""
        hs = []
        for m in self.mods:
            B, L, T = x[m].shape
            h = getattr(self, m)(x[m].reshape(B * L, 1, T))
            hs.append(self.adapt[m](h).reshape(B, L, -1))
        z = torch.cat(hs, dim=-1)
        out, _ = self.seq(z)
        return self.head(self.drop(out)).squeeze(-1)


def load_a1_encoder(model: EventNet, path: str, init_chest_from_resp: bool = True) -> dict:
    """Load pretrained encoder weights by module prefix; optionally warm-start chest.* from resp.*."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    own = model.state_dict()
    hit = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    chest_loaded = 0
    if init_chest_from_resp and "chest" in model.mods:
        for k, v in sd.items():
            if k.startswith("resp."):
                ck_key = "chest." + k[len("resp."):]
                if ck_key in own and own[ck_key].shape == v.shape:
                    hit[ck_key] = v
                    chest_loaded += 1
    own.update(hit)
    model.load_state_dict(own)
    return {
        "ckpt": str(path),
        "loaded_keys": len(hit),
        "chest_from_resp_keys": chest_loaded,
        "loaded_prefixes": sorted({k.split(".")[0] for k in hit}),
    }


# ---------------------------------------------------------------- Evaluation (Layer A + Layer B)
def _safe_auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    ok = np.isfinite(s)
    y, s = y[ok], np.asarray(s, dtype=float)[ok]
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def _safe_auprc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    ok = np.isfinite(s)
    y, s = y[ok], np.asarray(s, dtype=float)[ok]
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, s))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 8 or len(np.unique(x[ok])) < 2 or len(np.unique(y[ok])) < 2:
        return None, None, n
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), n


@torch.no_grad()
def predict_store(model: EventNet, store: EventSeqStore, device: str, use_amp: bool) -> list[np.ndarray]:
    """Run full-night forward inference and return per-record epoch event probability arrays."""
    model.eval()
    probs_list = []
    for r in store.recs:
        x = {m: r["x"][m].unsqueeze(0).float().to(device, non_blocking=True) for m in store.mods}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        p = torch.sigmoid(logits[0].float()).cpu().numpy().astype(np.float32)
        probs_list.append(p)
    return probs_list


def pick_best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Select the F1-maximizing probability threshold from the validation PR curve."""
    prec, rec, thr = precision_recall_curve(y.astype(int), p)
    if len(thr) == 0:
        return 0.5, 0.0
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    k = int(np.argmax(f1s))
    return float(thr[k]), float(f1s[k])


def compute_epoch_metrics(store: EventSeqStore, probs_list: list[np.ndarray],
                          thr: float | None = None) -> dict:
    """Layer A: compute pooled and per-record epoch-level event detection metrics."""
    p_all = np.concatenate(probs_list)
    y_all = np.concatenate([r["y"].numpy().astype(np.int8) for r in store.recs])
    auroc = _safe_auroc(y_all, p_all)
    auprc = _safe_auprc(y_all, p_all)

    def _at_thr(t: float) -> dict:
        pred = (p_all >= t).astype(np.int8)
        tp = int(((pred == 1) & (y_all == 1)).sum())
        fp = int(((pred == 1) & (y_all == 0)).sum())
        fn = int(((pred == 0) & (y_all == 1)).sum())
        tn = int(((pred == 0) & (y_all == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        return {
            "threshold": round(float(t), 4),
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "specificity": round(float(spec), 4),
            "balanced_acc": round(float(0.5 * (rec + spec)), 4),
            "pred_pos_rate": round(float(pred.mean()), 4),
        }

    per_au, per_ap = [], []
    for r, p in zip(store.recs, probs_list):
        y = r["y"].numpy().astype(np.int8)
        a = _safe_auroc(y, p)
        ap = _safe_auprc(y, p)
        if a is not None:
            per_au.append(a)
        if ap is not None:
            per_ap.append(ap)

    out = {
        "n_records": len(store.recs),
        "n_epochs": int(len(y_all)),
        "n_pos": int(y_all.sum()),
        "pos_rate": round(float(y_all.mean()), 4),
        "mean_pred_prob": round(float(p_all.mean()), 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "per_record_auroc_mean": round(float(np.mean(per_au)), 4) if per_au else None,
        "per_record_auroc_std": round(float(np.std(per_au)), 4) if per_au else None,
        "per_record_auprc_mean": round(float(np.mean(per_ap)), 4) if per_ap else None,
        "per_record_n_valid": len(per_au),
        "at_0p5": _at_thr(0.5),
    }
    if thr is not None:
        out["at_val_f1_thr"] = _at_thr(thr)
    return out


def load_ahi_and_spo2(res_dir: Path) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Load reference AHI (resp_* events/hour) and SpO2 desaturation metrics (desat_burden, t90, odi3)."""
    ev = json.loads((res_dir / "arousal_events.json").read_text(encoding="utf-8"))
    ahi_map: dict[str, float] = {}
    for rec, e in ev.items():
        h = float(e["duration_s"]) / 3600.0
        if h > 0:
            ahi_map[rec] = sum(len(v) for k, v in e["events"].items() if k.startswith("resp_")) / h

    spo2_map: dict[str, dict[str, float]] = {}
    csv_p = res_dir / "spo2_odi.csv"
    if csv_p.exists():
        with open(csv_p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rec = row["rec"]
                d = {}
                for c in ("desat_burden", "t90", "odi3"):
                    try:
                        d[c] = float(row[c])
                    except (KeyError, TypeError, ValueError):
                        d[c] = float("nan")
                spo2_map[rec] = d
    return ahi_map, spo2_map


def _window_mean_probs(store: EventSeqStore, probs_list: list[np.ndarray],
                       protocol: str, t_min: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean predicted event probability per record within the specified window protocol (NaN if invalid)."""
    n = len(store.recs)
    scores = np.full(n, np.nan, dtype=np.float64)
    cnts = np.zeros(n, dtype=np.int32)
    t_ep = None if t_min is None else int(t_min * 2)

    for i, (r, p) in enumerate(zip(store.recs, probs_list)):
        raw_idx = r["raw_idx"]
        st = r["stage"]
        if protocol == "from_start":
            m = np.ones(len(raw_idx), dtype=bool) if t_ep is None else (raw_idx < t_ep)
        else:
            sl = np.flatnonzero(np.isin(st, SLEEP_STAGES))
            if len(sl) == 0:
                m = np.zeros(len(raw_idx), dtype=bool)
            else:
                onset = int(raw_idx[sl[0]])
                m = (raw_idx >= onset) if t_ep is None else ((raw_idx >= onset) & (raw_idx < onset + t_ep))
        c = int(m.sum())
        cnts[i] = c
        ok = (c > 0) if (t_ep is None or protocol == "from_start") else (c >= max(5, t_ep // 4))
        if ok:
            scores[i] = float(np.mean(p[m], dtype=np.float64))
    return scores, cnts


def _fit_val_linear_cal(x_val: np.ndarray, ahi_val: np.ndarray) -> tuple[float, float, float] | None:
    """Fit a 2-parameter linear calibration log1p(AHI) ~ a * mean_prob + b strictly on validation records."""
    ok = np.isfinite(x_val) & np.isfinite(ahi_val)
    if ok.sum() < 8 or np.std(x_val[ok]) < 1e-12:
        return None
    xv = x_val[ok]
    yv = np.log1p(ahi_val[ok])
    a, b = np.polyfit(xv, yv, 1)
    return float(a), float(b), float(yv.mean())


def _eval_subject_scores(scores: np.ndarray, ahi: np.ndarray,
                         desat: np.ndarray, t90: np.ndarray,
                         cal: tuple[float, float, float] | None = None) -> dict:
    ok = np.isfinite(scores) & np.isfinite(ahi)
    n_te = int(ok.sum())
    if n_te < 5:
        return {"n_test": n_te, "spearman_ahi": None}
    s = scores[ok]
    y = ahi[ok]
    rho, pval, _ = _safe_spearman(s, y)
    rho_des, p_des, n_des = _safe_spearman(scores, desat)
    rho_t90, p_t90, n_t90 = _safe_spearman(scores, t90)

    out = {
        "n_test": n_te,
        "spearman_ahi": round(rho, 4) if rho is not None else None,
        "p_ahi": float(pval) if pval is not None else None,
        "spearman_desat": round(rho_des, 4) if rho_des is not None else None,
        "spearman_desat_p": float(p_des) if p_des is not None else None,
        "spearman_desat_n": n_des,
        "spearman_t90": round(rho_t90, 4) if rho_t90 is not None else None,
        "spearman_t90_n": n_t90,
        "clf_raw_prob": {},
    }
    for c in AHI_CUTS:
        yb = (y >= c).astype(int)
        au = _safe_auroc(yb, s)
        ap = _safe_auprc(yb, s)
        out["clf_raw_prob"][f"ahi_ge{c}"] = {
            "auroc": round(au, 4) if au is not None else None,
            "auprc": round(ap, 4) if ap is not None else None,
            "pos_rate": round(float(yb.mean()), 4),
        }
    if cal is not None:
        a, b, y_ref_mean = cal
        pred_log = a * s + b
        yy = np.log1p(y)
        den = float(((yy - y_ref_mean) ** 2).sum())
        out["r2_log_val_cal"] = round(float(1.0 - ((pred_log - yy) ** 2).sum() / den), 4) if den > 0 else None
    else:
        out["r2_log_val_cal"] = None
    return out


def _emp_dist(vals: list[float]) -> dict:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"mean": None, "sd": None, "ci95": None, "n": 0, "ci_kind": "empirical_percentile"}
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {
        "mean": round(float(v.mean()), 4),
        "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(len(v)),
        "ci_kind": "empirical_percentile",
    }


def evaluate_bottom_up_ahi(val_store: EventSeqStore, val_probs: list[np.ndarray],
                           test_store: EventSeqStore, test_probs: list[np.ndarray],
                           res_dir: Path) -> dict:
    """Layer B: evaluate bottom-up short-window convergence and 10-min stage-pure block AHI aggregation."""
    ahi_map, spo2_map = load_ahi_and_spo2(res_dir)
    ahi_val = np.array([ahi_map.get(r["name"], np.nan) for r in val_store.recs], dtype=np.float64)
    ahi_te = np.array([ahi_map.get(r["name"], np.nan) for r in test_store.recs], dtype=np.float64)
    des_te = np.array([spo2_map.get(r["name"], {}).get("desat_burden", np.nan) for r in test_store.recs], dtype=np.float64)
    t90_te = np.array([spo2_map.get(r["name"], {}).get("t90", np.nan) for r in test_store.recs], dtype=np.float64)

    # 1. Short-window convergence curves
    short_window: dict[str, dict] = {"from_sleep_onset": {}, "from_start": {}}
    for protocol in ("from_sleep_onset", "from_start"):
        for t_min in (*WIN_MIN, None):
            key = "full" if t_min is None else f"{t_min}min"
            s_val, _ = _window_mean_probs(val_store, val_probs, protocol, t_min)
            s_te, cnt_te = _window_mean_probs(test_store, test_probs, protocol, t_min)
            cal = _fit_val_linear_cal(s_val, ahi_val)
            d = _eval_subject_scores(s_te, ahi_te, des_te, t90_te, cal=cal)
            d["n_excluded_test"] = int((~np.isfinite(s_te)).sum())
            d["median_epochs_test"] = int(np.median(cnt_te[np.isfinite(s_te)])) if np.isfinite(s_te).any() else 0
            short_window[protocol][key] = d

    # 2. 10-min stage-pure blocks
    blocks = []
    for i, (r, p) in enumerate(zip(test_store.recs, test_probs)):
        raw_idx = r["raw_idx"]
        st = r["stage"]
        if len(raw_idx) < BLOCK_MIN_KEPT:
            continue
        lo, hi = int(raw_idx[0]), int(raw_idx[-1])
        for start in range(lo, hi - BLOCK_MIN_KEPT + 2, BLOCK_EP):
            m = (raw_idx >= start) & (raw_idx < start + BLOCK_EP)
            if int(m.sum()) < BLOCK_MIN_KEPT:
                continue
            loc = np.flatnonzero(m)
            sh = np.bincount(st[loc], minlength=5) / len(loc)
            main = int(sh.argmax())
            lab = None
            if sh[main] >= PURITY_CUT:
                lab = {0: "W", 3: "N3", 4: "REM"}.get(main)
            if lab is None and (sh[1] + sh[2]) >= PURITY_CUT:
                lab = "Light"
            blocks.append({
                "subj": i,
                "label": lab,
                "score": float(np.mean(p[loc], dtype=np.float64)),
                "ev_rate": float(r["y"].numpy()[loc].mean()),
            })

    stage_blocks = {"n_test_blocks": len(blocks), "by_stage": {}}
    rng = np.random.default_rng(1)

    for lab_key in ("ALL", "W", "Light", "N3", "REM"):
        sel = blocks if lab_key == "ALL" else [b for b in blocks if b["label"] == lab_key]
        by_subj: dict[int, list[float]] = {}
        for b in sel:
            by_subj.setdefault(b["subj"], []).append(b["score"])
        u_idx = sorted(by_subj.keys())
        mean_scores = np.full(len(test_store.recs), np.nan, dtype=np.float64)
        for u in u_idx:
            mean_scores[u] = float(np.mean(by_subj[u]))
        d = _eval_subject_scores(mean_scores, ahi_te, des_te, t90_te, cal=None)
        d["n_blocks"] = len(sel)
        d["true_event_rate"] = round(float(np.mean([b["ev_rate"] for b in sel])), 4) if sel else None

        # Empirical distribution across 200 random single-block draws per subject (finite AHI only)
        valid_u = [u for u in u_idx if np.isfinite(ahi_te[u])]
        if len(valid_u) >= 8:
            y_sub = np.array([ahi_te[u] for u in valid_u], dtype=np.float64)
            yb15 = (y_sub >= 15).astype(int)
            pools = [np.asarray(by_subj[u], dtype=np.float64) for u in valid_u]
            rhos, aus = [], []
            for _ in range(N_DRAW):
                draw = np.array([pl[int(rng.integers(0, len(pl)))] for pl in pools])
                r_s, _, _ = _safe_spearman(draw, y_sub)
                au_s = _safe_auroc(yb15, draw)
                if r_s is not None:
                    rhos.append(r_s)
                if au_s is not None:
                    aus.append(au_s)
            d["random_1block"] = {
                "spearman_ahi": _emp_dist(rhos),
                "auroc_15": _emp_dist(aus),
            }
        else:
            d["random_1block"] = None
        stage_blocks["by_stage"][lab_key] = d

    return {"short_window": short_window, "stage_blocks_10min": stage_blocks}


def save_test_preds(path: Path, store: EventSeqStore, probs_list: list[np.ndarray]) -> None:
    recs = np.array([r["name"] for r in store.recs])
    lens = np.array([r["n"] for r in store.recs], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    probs = np.concatenate(probs_list).astype(np.float32)
    labels = np.concatenate([r["y"].numpy().astype(np.int8) for r in store.recs])
    stages = np.concatenate([r["stage"].astype(np.int8) for r in store.recs])
    raw_idx = np.concatenate([r["raw_idx"].astype(np.int64) for r in store.recs])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, recs=recs, off=off, probs=probs, labels=labels, stages=stages, raw_idx=raw_idx)
    os.replace(tmp, path)


# ---------------------------------------------------------------- Main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["train", "official"], default="train")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--chest-dir", default=str(ROOT / "data" / "processed" / "chest_epoch"))
    ap.add_argument("--event-dir", default=str(ROOT / "data" / "processed" / "event_labels"))
    ap.add_argument("--splits-file", default=str(ROOT / "data" / "processed" / "tri_epoch" / "splits.json"))
    ap.add_argument("--modalities", default="eeg,ecg", help="Comma-separated modalities from {eeg,ecg,resp,chest}")
    ap.add_argument("--init-a1", default="", help="Path to pretrained contrastive checkpoint best.pt (empty = train from scratch)")
    ap.add_argument("--init-chest-from-resp", action=argparse.BooleanOptionalAction, default=True,
                    help="Warm-start chest.* encoder from pretrained resp.* weights (default: True)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--chunks-per-batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="Learning rate (default: 1e-4 with --init-a1, 3e-4 from scratch)")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fuse-dim", type=int, default=128)
    ap.add_argument("--seq-hidden", type=int, default=128)
    ap.add_argument("--pos-weight", type=float, default=1.0,
                    help="Positive class weight for BCE loss (default: 1.0 to preserve probability calibration)")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="Binary Focal Loss gamma (0 = standard BCE)")
    ap.add_argument("--chest-lowpass-hz", type=float, default=0.0,
                    help="Whole-night 4th-order low-pass cutoff (Hz) for chest signal (0 = off; e.g. 3.5 for 8 Hz passband alignment)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip-if-done", action="store_true", help="Skip training if eval_test.json already exists")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    mods = [m.strip() for m in args.modalities.split(",") if m.strip()]
    assert mods and all(m in VALID_MODS for m in mods), f"Invalid modalities: {mods}"
    assert len(set(mods)) == len(mods), f"Duplicate modalities: {mods}"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(args.amp and device == "cuda")

    data_dir = Path(args.data_root) if args.data_root else (ROOT / "data" / "processed" / "tri_epoch" / args.pipeline)
    chest_dir = Path(args.chest_dir) if "chest" in mods else None
    event_dir = Path(args.event_dir)
    splits_file = Path(args.splits_file)
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    assert int(splits["seed"]) == 1, f"splits seed={splits['seed']} != 1"

    lr = args.lr if args.lr is not None else (1e-4 if args.init_a1 else 3e-4)
    name = args.name or f"ev_{'-'.join(mods)}_{'a1init' if args.init_a1 else 'scratch'}_seed{args.seed}"
    if args.smoke and args.name is None:
        name = "smoke_" + name
    out_dir = ROOT / "results" / "event_e3" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "eval_test.json").exists():
        _log(f"== Skipping completed run: {name} ({out_dir / 'eval_test.json'})")
        return

    train_recs, val_recs, test_recs = splits["train"], splits["val"], splits["test"]
    if args.smoke:
        train_recs, val_recs, test_recs = train_recs[:16], val_recs[:12], test_recs[:12]
        args.epochs, args.eval_every, args.chunks_per_batch = 2, 1, 4

    resolved = {
        **vars(args),
        "modalities_list": mods,
        "lr_resolved": lr,
        "recipe": RECIPE_VERSION,
        "data_dir": str(data_dir),
        "device": device,
        "use_amp": use_amp,
    }

    _log(f"== Starting event detector: {name} | mods={mods} | lr={lr:g} | pos_w={args.pos_weight:g} | dev={device}")
    t0 = time.time()
    tr = EventSeqStore(data_dir, event_dir, train_recs, mods, chest_dir=chest_dir,
                       chest_lowpass_hz=args.chest_lowpass_hz)
    va = EventSeqStore(data_dir, event_dir, val_recs, mods, chest_dir=chest_dir,
                       chest_lowpass_hz=args.chest_lowpass_hz)
    _log(f"   Data loaded ({time.time()-t0:.1f}s): train {len(tr.recs)} recs/{tr.n_epochs} ep "
         f"(pos {tr.n_pos/max(tr.n_epochs,1)*100:.2f}%), val {len(va.recs)} recs/{va.n_epochs} ep "
         f"(pos {va.n_pos/max(va.n_epochs,1)*100:.2f}%), skipped={len(tr.skipped)+len(va.skipped)}")
    assert tr.n_epochs > 0 and va.n_epochs > 0, "Empty train/val dataset"

    model = EventNet(mods, fuse_dim=args.fuse_dim, seq_hidden=args.seq_hidden, dropout=args.dropout).to(device)
    init_info = None
    if args.init_a1:
        init_info = load_a1_encoder(model, args.init_a1, init_chest_from_resp=args.init_chest_from_resp)
        _log(f"   Pretrained init: loaded {init_info['loaded_keys']} keys (prefixes={init_info['loaded_prefixes']}, "
             f"chest_from_resp={init_info['chest_from_resp_keys']})")

    pos_weight = torch.tensor(float(args.pos_weight), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < args.warmup_epochs:
            return (ep_idx + 1) / max(1, args.warmup_epochs)
        prog = (ep_idx - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)
    chunks = tr.chunks(args.seq_len)
    _log(f"   Training chunks={len(chunks)} (L={args.seq_len}, batch={args.chunks_per_batch}, epochs={args.epochs})")

    hist: list[dict] = []
    best = {"val_auprc": -1.0, "val_auroc": -1.0, "epoch": -1, "val_f1_thr": 0.5}
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(chunks))
        run_loss, nb = 0.0, 0
        for s in range(0, len(order), args.chunks_per_batch):
            items = [chunks[i] for i in order[s:s + args.chunks_per_batch]]
            if not items:
                continue
            xb, yb, mb = make_batch(tr, items, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
            # Compute BCE / Focal loss in float32 for numerical stability with pos_weight.
            logits_f = logits.float()
            bce = F.binary_cross_entropy_with_logits(
                logits_f, yb, pos_weight=pos_weight, reduction="none"
            )
            if args.focal_gamma > 0:
                pt = torch.exp(-F.binary_cross_entropy_with_logits(logits_f, yb, reduction="none"))
                bce = ((1.0 - pt) ** float(args.focal_gamma)) * bce
            loss = (bce * mb).sum() / mb.sum().clamp(min=1.0)
            if not torch.isfinite(loss):
                _log(f"[FATAL] Non-finite loss @ ep{epoch} step{nb+1}")
                raise SystemExit(3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += float(loss.detach())
            nb += 1
        sched.step()

        entry: dict = {
            "epoch": epoch,
            "train_loss": round(run_loss / max(nb, 1), 5),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "minutes": round((time.time() - t_start) / 60.0, 2),
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            vp = predict_store(model, va, device, use_amp)
            vm = compute_epoch_metrics(va, vp)
            val_ap = vm["auprc"] if vm["auprc"] is not None else -1.0
            val_au = vm["auroc"] if vm["auroc"] is not None else -1.0
            y_va_all = np.concatenate([r["y"].numpy().astype(np.int8) for r in va.recs])
            thr_f1, f1_va = pick_best_f1_threshold(y_va_all, np.concatenate(vp))
            entry["val"] = {
                "auroc": vm["auroc"],
                "auprc": vm["auprc"],
                "f1_at_best_thr": round(f1_va, 4),
                "best_thr": round(thr_f1, 4),
                "mean_pred_prob": vm["mean_pred_prob"],
            }
            if val_ap > best["val_auprc"]:
                best = {
                    "val_auprc": val_ap,
                    "val_auroc": val_au,
                    "epoch": epoch,
                    "val_f1_thr": round(thr_f1, 6),
                }
                ckpt = {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val": entry["val"],
                    "val_f1_thr": best["val_f1_thr"],
                    "args": resolved,
                    "init": init_info,
                }
                tmp = out_dir / "best.pt.tmp"
                torch.save(ckpt, tmp)
                os.replace(tmp, out_dir / "best.pt")
            _log(f"   ep{epoch:02d} loss={entry['train_loss']:.4f} "
                 f"val_auroc={val_au:.4f} val_auprc={val_ap:.4f} val_f1={f1_va:.4f}@{thr_f1:.2f} "
                 f"(best_ap={best['val_auprc']:.4f}@{best['epoch']}) [{entry['minutes']:.1f}m]")
        hist.append(entry)
        _atomic_json(out_dir / "history.json", {"history": hist, "best": best})
        if epoch - best["epoch"] >= args.patience and best["epoch"] > 0:
            _log(f"== Early stopping ({args.patience} epochs without val_auprc improvement)")
            break

    # Free training set from RAM before reloading checkpoint and test data.
    n_train_recs, n_train_ep, n_train_pos = len(tr.recs), tr.n_epochs, tr.n_pos
    del tr

    # Post-training reload verification on validation set.
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    val_probs = predict_store(model, va, device, use_amp)
    val_recheck = compute_epoch_metrics(va, val_probs, thr=best["val_f1_thr"])
    d_ap = (val_recheck["auprc"] or 0.0) - best["val_auprc"]
    _log(f"== Reload check: val_auprc {best['val_auprc']:.4f} -> {val_recheck['auprc']:.4f} (delta={d_ap:+.6f})")
    assert abs(d_ap) < 1e-3, f"Checkpoint reload verification failed: delta={d_ap}"

    # Release validation waveform tensors (keep metadata for calibration) before loading test data.
    for r in va.recs:
        r["x"].clear()

    # Load test split and run two-layer evaluation.
    te = EventSeqStore(data_dir, event_dir, test_recs, mods, chest_dir=chest_dir,
                       chest_lowpass_hz=args.chest_lowpass_hz)
    test_probs = predict_store(model, te, device, use_amp)
    epoch_metrics = compute_epoch_metrics(te, test_probs, thr=best["val_f1_thr"])
    bottom_up = evaluate_bottom_up_ahi(va, val_probs, te, test_probs, ROOT / "results")
    save_test_preds(out_dir / "test_preds.npz", te, test_probs)

    n_val_recs, n_val_ep = len(va.recs), va.n_epochs
    del va

    out = {
        "recipe": RECIPE_VERSION,
        "name": name,
        "modalities": mods,
        "init_a1": bool(args.init_a1),
        "init_info": init_info,
        "splits": {
            "file": str(splits_file),
            "seed": int(splits["seed"]),
            "n_train_records": n_train_recs,
            "n_val_records": n_val_recs,
            "n_test_records": len(te.recs),
            "n_train_epochs": n_train_ep,
            "n_train_pos": n_train_pos,
            "n_val_epochs": n_val_ep,
            "n_test_epochs": te.n_epochs,
        },
        "val_best": best,
        "val_recheck": {
            "auroc": val_recheck["auroc"],
            "auprc": val_recheck["auprc"],
            "delta_auprc_vs_best": round(float(d_ap), 6),
        },
        "epoch_metrics_test": epoch_metrics,
        "bottom_up_ahi_test": bottom_up,
        "epochs_ran": len(hist),
        "minutes_total": round((time.time() - t_start) / 60.0, 2),
        "args": resolved,
    }
    _atomic_json(out_dir / "eval_test.json", out)

    sw_on = bottom_up["short_window"]["from_sleep_onset"]
    sb = bottom_up["stage_blocks_10min"]["by_stage"]
    _log(f"== Done {name} ({out['minutes_total']:.1f}m):")
    _log(f"   Epoch Test: AUROC={epoch_metrics['auroc']} AUPRC={epoch_metrics['auprc']} "
         f"F1={epoch_metrics['at_val_f1_thr']['f1']}@{epoch_metrics['at_val_f1_thr']['threshold']}")
    for k in ("10min", "30min", "90min", "full"):
        d = sw_on[k]
        au15 = d.get("clf_raw_prob", {}).get("ahi_ge15", {}).get("auroc")
        _log(f"   Onset {k:5s}: n={d['n_test']:3d} rho={d['spearman_ahi']} "
             f"AU15={au15} desat={d['spearman_desat']} r2_cal={d['r2_log_val_cal']}")
    for st_k in ("W", "Light", "N3", "REM"):
        d = sb[st_k]
        au15 = d.get("clf_raw_prob", {}).get("ahi_ge15", {}).get("auroc")
        _log(f"   Block10 {st_k:5s}: n_subj={d['n_test']:3d} n_blk={d['n_blocks']:4d} "
             f"rho={d['spearman_ahi']} AU15={au15}")


if __name__ == "__main__":
    main()
