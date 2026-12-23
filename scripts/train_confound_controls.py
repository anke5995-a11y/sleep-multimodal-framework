#!/usr/bin/env python3
"""GPU Matched-Retrain Confound Controls for 128 Hz Event Detection:
  1. ev_eeg_c4_hp1_seed0       : EEG(C4) strictly >1.0 Hz high-pass filtered during BOTH train & test/UCDDB.
  2. ev_ecg_noedr_seed0        : ECG replaced by constant-amplitude pure-RR QRS template (zero EDR) during BOTH train & test/UCDDB.
  3. ev_eeg-ecg_hp1_noedr_seed0: EEG(>1 Hz HP) + ECG(zero-EDR pure-RR) trained end-to-end.

Eliminates the out-of-distribution (OOD) mismatch caveat of zero-retrain inference ablations by
matching training and evaluation preprocessing bit-for-bit, with post-training checkpoint reload
verification and immediate evaluation on CinC unseen test (n=100) + UCDDB zero-shot (n=25).

Output: results/fw_e3_matched_retrain.json (atomic write) + checkpoints in results/event_e3_controls/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
import scipy.signal as ss
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "analysis"))
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "scripts"))

import cardio_coupling as cardio  # noqa: E402
import eval_ucddb_zero_shot as e4mod  # noqa: E402
import ucddb_loader as ul  # noqa: E402
from train_event_detector import (  # noqa: E402
    EPOCH_N,
    EventNet,
    SLEEP_STAGES,
    load_a1_encoder,
    load_ahi_and_spo2,
)

RES = ROOT / "results"
H5_TR = ROOT / "data" / "processed" / "tri_epoch" / "train"
EV_DIR = ROOT / "data" / "processed" / "event_labels"
A1_CKPT = RES / "loo_cl" / "a1_994_d256" / "best.pt"
CTRL_DIR = RES / "event_e3_controls"
OUT = RES / "fw_e3_matched_retrain.json"
FS = 128.0


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_clip(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m, s = float(np.nanmean(x)), float(np.nanstd(x))
    y = (x - m) / s if s > 1e-8 else (x - m)
    return np.clip(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)


def _hp1(x_1d: np.ndarray) -> np.ndarray:
    sos = ss.butter(4, 1.0, btype="high", fs=FS, output="sos")
    return _zscore_clip(ss.sosfiltfilt(sos, np.asarray(x_1d, dtype=np.float64)))


def _pure_rr_ecg(ecg_1d: np.ndarray) -> np.ndarray:
    x = _hp1(ecg_1d)
    peaks = cardio.detect_rpeaks(x, FS)
    n = len(x)
    half_w = int(round(0.20 * FS))
    valid_p = peaks[(peaks >= half_w) & (peaks < n - half_w)]
    if len(valid_p) < 20:
        return np.zeros_like(x)
    sel = valid_p[:: max(1, len(valid_p) // 1500)]
    segs = np.stack([x[p - half_w : p + half_w + 1] for p in sel], axis=0)
    tpl = np.median(segs, axis=0) * np.hanning(2 * half_w + 1)
    pk = float(np.max(np.abs(tpl)))
    if pk > 1e-8:
        tpl = tpl / pk
    out = np.zeros(n, dtype=np.float64)
    for p in valid_p:
        out[p - half_w : p + half_w + 1] += tpl
    return _zscore_clip(out)


def _prep_one_cinc(rec: str) -> dict | None:
    hp = H5_TR / f"{rec}.h5"
    ep = EV_DIR / f"{rec}.npy"
    if not hp.exists() or not ep.exists():
        return None
    with h5py.File(hp, "r") as f:
        keep = f["keep"][:].astype(bool)
        stage = f["stage"][:].astype(np.int8)
        mask = keep & (stage >= 0)
        idx = np.flatnonzero(mask)
        if len(idx) < 8:
            return None
        eeg_raw = f["eeg"][:].astype(np.float32)
        ecg_raw = f["ecg"][:].astype(np.float32)
    n_ep = int(stage.size)
    eeg_hp1 = _hp1(eeg_raw.reshape(-1)).reshape(n_ep, EPOCH_N)[idx].astype(np.float16)
    ecg_rr = _pure_rr_ecg(ecg_raw.reshape(-1)).reshape(n_ep, EPOCH_N)[idx].astype(np.float16)
    ev = np.load(ep).astype(np.int8)[idx]
    st_k = stage[idx]
    sl = np.flatnonzero(np.isin(st_k, SLEEP_STAGES))
    onset = int(idx[sl[0]]) if len(sl) else -1
    return {
        "name": rec,
        "eeg": eeg_hp1,
        "ecg": ecg_rr,
        "y": ev,
        "raw_idx": idx.astype(np.int64),
        "onset": onset,
        "n": int(len(idx)),
    }


def _prep_ucddb() -> list[dict]:
    """Load UCDDB once (no duplicate disk reads) and apply >1 Hz HP EEG + pure-RR zero-EDR ECG."""
    rec_ids = sorted(p.stem for p in e4mod.UCDDB_DIR.glob("*.rec"))
    raw_list = e4mod.load_all_ucddb(rec_ids)
    out = []
    for d in raw_list:
        n_ep = int(d["n_ep"])
        idx = d["raw_idx"].astype(np.int64)
        # Reconstruct full kept-sequence waveforms directly from 128 Hz z-scored tensors
        eeg_ep = d["x"]["eeg"].numpy().astype(np.float64)
        ecg_ep = d["x"]["ecg"].numpy().astype(np.float64)
        n_kept = len(idx)
        eeg_hp1 = _hp1(eeg_ep.reshape(-1)).reshape(n_kept, EPOCH_N).astype(np.float16)
        ecg_rr = _pure_rr_ecg(ecg_ep.reshape(-1)).reshape(n_kept, EPOCH_N).astype(np.float16)
        out.append({
            "name": d["rec"],
            "eeg": eeg_hp1,
            "ecg": ecg_rr,
            "y": d["y15"].astype(np.int8),
            "raw_idx": idx,
            "onset": int(d["onset"]),
            "ahi": float(d["ahi_tst"]),
            "desat": float(d["desat_burden"]),
        })
    return out


def _make_chunks(recs: list[dict], seq_len: int = 32) -> list[tuple[int, int, int]]:
    out = []
    for ri, r in enumerate(recs):
        cs = [(s, min(s + seq_len, r["n"])) for s in range(0, r["n"], seq_len)]
        if len(cs) > 1 and cs[-1][1] - cs[-1][0] < 8:
            cs = cs[:-1]
        out.extend((ri, s, e) for s, e in cs)
    return out


@torch.no_grad()
def _eval_cohort(model: EventNet, recs: list[dict], mods: list[str], dev: str,
                 ahi_map: dict | None = None, spo2_map: dict | None = None) -> dict:
    model.eval()
    ys, ps = [], []
    sc_full = np.full(len(recs), np.nan)
    ahis = np.full(len(recs), np.nan)
    desats = np.full(len(recs), np.nan)
    for i, r in enumerate(recs):
        x = {m: torch.from_numpy(np.asarray(r[m], dtype=np.float32)).unsqueeze(0).to(dev) for m in mods}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            logits = model(x)
        pr = torch.sigmoid(logits[0].float()).cpu().numpy()
        ys.append(r["y"]); ps.append(pr)
        if r["onset"] >= 0:
            mf = r["raw_idx"] >= r["onset"]
            if mf.any():
                sc_full[i] = float(pr[mf].mean())
        if ahi_map is not None:
            ahis[i] = float(ahi_map.get(r["name"], np.nan))
            desats[i] = float(spo2_map.get(r["name"], {}).get("desat_burden", np.nan))
        else:
            ahis[i] = float(r["ahi"])
            desats[i] = float(r["desat"])
    y_all = np.concatenate(ys)
    p_all = np.concatenate(ps)
    ok_a = np.isfinite(sc_full) & np.isfinite(ahis)
    ok_d = np.isfinite(sc_full) & np.isfinite(desats)
    yb = (ahis[ok_a] >= 15.0).astype(int)
    return {
        "epoch_auroc": round(float(roc_auc_score(y_all, p_all)), 4),
        "epoch_auprc": round(float(average_precision_score(y_all, p_all)), 4),
        "full_ahi_rho": round(float(spearmanr(sc_full[ok_a], ahis[ok_a]).statistic), 4),
        "full_au15": round(float(roc_auc_score(yb, sc_full[ok_a])), 4),
        "full_desat_rho": round(float(spearmanr(sc_full[ok_d], desats[ok_d]).statistic), 4),
    }


def _train_arm(name: str, mods: list[str], tr_recs: list[dict], va_recs: list[dict],
               te_recs: list[dict], ucd_recs: list[dict], ahi_map: dict, spo2_map: dict,
               dev: str, seed: int = 0, epochs: int = 20, patience: int = 6,
               warmup_epochs: int = 1, batch_size: int = 8, lr: float = 1e-4,
               weight_decay: float = 0.01) -> dict:
    """Strictly hyperparameter-matched to scripts/train_event_detector.py (--init-a1 recipe)."""
    import math
    import random

    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = EventNet(mods, fuse_dim=128, seq_hidden=128, dropout=0.1).to(dev)
    if A1_CKPT.exists():
        load_a1_encoder(model, str(A1_CKPT), init_chest_from_resp=False)

    loss_fn = nn.BCEWithLogitsLoss(reduction="none")  # pos_weight=1.0, matched to train_event_detector.py
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(e: int) -> float:
        if e < warmup_epochs:
            return (e + 1) / max(1, warmup_epochs)
        p = (e - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    chunks = _make_chunks(tr_recs, seq_len=32)
    rng = np.random.default_rng(seed)
    best_ap = -1.0
    best_ep = 0
    ckpt_path = CTRL_DIR / f"{name}.pt"
    CTRL_DIR.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(chunks))
        for b0 in range(0, len(order), batch_size):
            items = [chunks[i] for i in order[b0 : b0 + batch_size]]
            Lmax = max(e - s for _, s, e in items)
            B = len(items)
            xb = {m: torch.zeros(B, Lmax, EPOCH_N, dtype=torch.float32) for m in mods}
            yb = torch.zeros(B, Lmax, dtype=torch.float32)
            mb = torch.zeros(B, Lmax, dtype=torch.float32)
            for bi, (ri, s, e) in enumerate(items):
                r = tr_recs[ri]
                ln = e - s
                for m in mods:
                    xb[m][bi, :ln] = torch.from_numpy(r[m][s:e].astype(np.float32))
                yb[bi, :ln] = torch.from_numpy(r["y"][s:e].astype(np.float32))
                mb[bi, :ln] = 1.0
            xb = {m: v.to(dev, non_blocking=True) for m, v in xb.items()}
            yb, mb = yb.to(dev, non_blocking=True), mb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                logits = model(xb)
            # Compute BCE in float32 outside autocast (matched to train_event_detector.py)
            loss = (loss_fn(logits.float(), yb) * mb).sum() / mb.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        va_m = _eval_cohort(model, va_recs, mods, dev, ahi_map, spo2_map)
        if va_m["epoch_auprc"] > best_ap:
            best_ap = va_m["epoch_auprc"]
            best_ep = ep
            tmp = ckpt_path.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "mods": mods, "val_auprc": best_ap, "epoch": ep,
                        "recipe": "e3-matched-v2", "seed": seed, "lr": lr, "wd": weight_decay}, tmp)
            os.replace(tmp, ckpt_path)
        if ep - best_ep >= patience and best_ep > 0:
            break

    # Post-training checkpoint reload check
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    va_re = _eval_cohort(model, va_recs, mods, dev, ahi_map, spo2_map)
    assert abs(va_re["epoch_auprc"] - best_ap) < 1e-4, f"Reload drift: {va_re['epoch_auprc']} vs {best_ap}"

    te_m = _eval_cohort(model, te_recs, mods, dev, ahi_map, spo2_map)
    uc_m = _eval_cohort(model, ucd_recs, mods, dev)
    _log(f"  [Retrained {name:26s}] best_ep={best_ep:2d} val_AP={best_ap:.4f} | CinC AUC={te_m['epoch_auroc']:.3f} rho={te_m['full_ahi_rho']:.3f} desat={te_m['full_desat_rho']:.3f} | "
         f"UCDDB AUC={uc_m['epoch_auroc']:.3f} rho={uc_m['full_ahi_rho']:.3f} AU15={uc_m['full_au15']:.3f} desat={uc_m['full_desat_rho']:.3f} ({time.time()-t0:.1f}s)")
    return {"best_epoch": best_ep, "val_best_auprc": best_ap, "cinc_test": te_m, "ucddb_zero_shot": uc_m,
            "hyperparams": {"lr": lr, "weight_decay": weight_decay, "pos_weight": 1.0, "batch_size": batch_size,
                            "epochs": epochs, "patience": patience, "warmup_epochs": warmup_epochs, "clip_grad": 1.0},
            "seconds": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    splits = json.loads((ROOT / "data" / "processed" / "tri_epoch" / "splits.json").read_text(encoding="utf-8"))
    ahi_map, spo2_map = load_ahi_and_spo2(RES)

    all_recs = sorted(set(splits["train"] + splits["val"] + splits["test"]))
    _log(f"== Matched-Retrain Controls: preprocessing {len(all_recs)} CinC records (>1 Hz HP EEG + zero-EDR pure-RR ECG)...")
    by_rec = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_prep_one_cinc, r) for r in all_recs]
        for i, fut in enumerate(as_completed(futs), 1):
            d = fut.result()
            if d is not None:
                by_rec[d["name"]] = d
            if i % 200 == 0 or i == len(all_recs):
                _log(f"   preproc {i}/{len(all_recs)} ({time.time()-t0:.1f}s)")

    tr_recs = [by_rec[r] for r in splits["train"] if r in by_rec]
    va_recs = [by_rec[r] for r in splits["val"] if r in by_rec]
    te_recs = [by_rec[r] for r in splits["test"] if r in by_rec]
    ucd_recs = _prep_ucddb()
    _log(f"   Ready: train={len(tr_recs)}, val={len(va_recs)}, test={len(te_recs)}, ucddb={len(ucd_recs)}")

    res = {"meta": {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "device": dev}, "arms": {}}
    for name, mods in (
        ("ev_eeg_c4_hp1_seed0", ["eeg"]),
        ("ev_ecg_noedr_seed0", ["ecg"]),
        ("ev_eeg-ecg_hp1_noedr_seed0", ["eeg", "ecg"]),
    ):
        res["arms"][name] = _train_arm(name, mods, tr_recs, va_recs, te_recs, ucd_recs, ahi_map, spo2_map, dev)

    res["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT)
    _log(f"== Matched-Retrain Controls complete -> {OUT} ({res['meta']['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
