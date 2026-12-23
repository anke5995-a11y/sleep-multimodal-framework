"""Compute Oxygen Desaturation Index (ODI3) and SpO2 burden as an independent severity endpoint.

Method
------
1. Reads the SaO2 channel directly from MAT v4 files (13 rows x N cols, column-major int16)
   via strided np.memmap for fast single-channel access.
2. Converts raw ADC units to SaO2% using (raw + 32768) / 655.35 (from .hea gain/baseline).
3. Downsamples to 1 Hz medians, computes a 120 s median baseline, and counts desaturation
   events >= 3% below baseline lasting >= 10 s (after closing <= 5 s gaps).
4. Correlates SpO2 metrics with event-derived AHI and representation-predicted AHI.

Outputs: results/spo2_odi.json, results/spo2_odi.csv
Usage: python scripts/eval_spo2_desaturation.py [--n-records 994]
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

RAW = ROOT / "data" / "raw" / "challenge2018" / "training"
RES = ROOT / "results"
FS = 200.0
SAO2_CH = 11


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_channel(path: Path, ch: int, n_ch: int = 13):
    """Read a single channel from a column-major int16 MAT v4 file via strided memmap."""
    with open(path, "rb") as f:
        head = f.read(20)
        typ, rows, cols, imagf, namelen = struct.unpack("<5i", head)
        f.read(namelen)
    if rows != n_ch:
        raise ValueError(f"{path.name}: rows={rows}")
    data = np.memmap(path, dtype="<i2", mode="r", offset=20 + namelen)
    return np.asarray(data[ch::n_ch], dtype=np.float32)


def desat_index(spo2: np.ndarray, fs: float = FS):
    """Compute 1 Hz median SpO2, 120 s baseline, and >=3% (>=10 s) desaturation metrics."""
    n_sec = len(spo2) // int(fs)
    s = spo2[: n_sec * int(fs)].reshape(n_sec, int(fs))
    s = np.median(s, axis=1)
    s = np.where(s < 50, np.nan, s)                 # mask sensor drop-outs as NaN
    valid = np.isfinite(s).mean()
    if valid < 0.3:
        return None
    # Linearly interpolate short gaps before baseline filtering.
    idx = np.arange(len(s))
    ok = np.isfinite(s)
    s = np.interp(idx, idx[ok], s[ok])
    base = median_filter(s, size=120, mode="nearest")
    below = s < (base - 3.0)
    # Close <=5 s gaps and count connected desaturation runs lasting >=10 s.
    from scipy.ndimage import binary_closing, label
    closed = binary_closing(below, structure=np.ones(5, dtype=bool))
    lab, n_lab = label(closed)
    lens = np.bincount(lab.ravel())[1:]
    events = int((lens >= 10).sum())
    burden = float(below.mean())
    hours = n_sec / 3600.0
    return {"odi3": events / max(hours, 1e-6), "n_desat": events, "hours": hours,
            "desat_burden": burden, "mean": float(np.mean(s)), "min": float(np.min(s)),
            "t90": float((s < 90).mean()), "valid_frac": float(valid)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-records", type=int, default=994)
    args = ap.parse_args()

    ev = json.loads((RES / "arousal_events.json").read_text(encoding="utf-8"))
    recs = sorted(ev)[: args.n_records]
    rows = []
    t0 = time.time()
    for i, rec in enumerate(recs):
        p = RAW / rec / f"{rec}.mat"
        if not p.exists():
            continue
        try:
            spo2 = (read_channel(p, SAO2_CH) + 32768.0) / 655.35
        except Exception:
            continue
        d = desat_index(spo2)
        if d is None:
            continue
        hrs = ev[rec]["duration_s"] / 3600.0
        ahi = sum(len(v) for k, v in ev[rec]["events"].items() if k.startswith("resp_")) / max(hrs, 1e-6)
        rows.append({"rec": rec, "ahi_events": round(ahi, 2), **{k: (round(v, 3) if isinstance(v, float) else v)
                                                                 for k, v in d.items()}})
        if (i + 1) % 100 == 0:
            _log(f"{i+1}/{len(recs)}, valid {len(rows)} ({time.time()-t0:.0f}s)")

    _log(f"Valid records: {len(rows)}")
    cols = list(rows[0].keys())
    with open(RES / "spo2_odi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    from scipy.stats import spearmanr
    odi = np.array([r["odi3"] for r in rows])
    ahi = np.array([r["ahi_events"] for r in rows])
    rho, p = spearmanr(odi, ahi)
    t90 = np.array([r["t90"] for r in rows])
    burden = np.array([r["desat_burden"] for r in rows])
    out = {"n": len(rows),
           "spearman_t90_vs_ahi": round(float(spearmanr(t90, ahi).statistic), 4),
           "spearman_burden_vs_ahi": round(float(spearmanr(burden, ahi).statistic), 4),
           "odi_median": round(float(np.median(odi)), 2),
           "ahi_median": round(float(np.median(ahi)), 2),
           "spearman_odi_vs_ahi": round(float(rho), 4), "p": float(p),
           "t90_median": round(float(np.median([r["t90"] for r in rows])), 4)}

    # ---- Independent endpoint validation: correlate embedding-predicted AHI with ODI3
    try:
        from scipy.sparse import csr_matrix
        from sklearn.linear_model import Ridge

        from eval_subspace_probes import load_mod, split_masks

        recs_all, rec_split = split_masks()
        ridx = {r: i for i, r in enumerate(recs_all)}
        n = len(recs_all)
        feats = {}
        for m in ("eeg", "resp"):
            x, stage, subj = load_mod(m)
            E = csr_matrix((np.ones(len(subj), np.float32), (np.arange(len(subj)), subj)),
                           shape=(len(subj), n))
            cnt = np.bincount(subj, minlength=n).astype(np.float64)
            feats[m] = np.asarray(E.T @ x, dtype=np.float64) / np.maximum(cnt, 1)[:, None]
            del x, E
        X = np.hstack([feats["eeg"], feats["resp"]])
        y = np.full(n, np.nan)
        for r in rows:
            i = ridx.get(r["rec"])
            if i is not None:
                y[i] = r["ahi_events"]
        sp = np.asarray(rec_split)
        ok = np.isfinite(y)
        tr, va, te = ok & (sp == "train"), ok & (sp == "val"), ok & (sp == "test")
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = (X - mu) / sd
        yy = np.log1p(y)
        best = (1e18, 100)
        for a in (30, 100, 300, 1000, 3000):
            mdl = Ridge(alpha=a).fit(Xs[tr], yy[tr])
            mse = float(((mdl.predict(Xs[va]) - yy[va]) ** 2).mean())
            if mse < best[0]:
                best = (mse, a)
        mdl = Ridge(alpha=best[1]).fit(Xs[tr], yy[tr])
        pred = mdl.predict(Xs)
        odi_arr = np.full(n, np.nan)
        for r in rows:
            i = ridx.get(r["rec"])
            if i is not None:
                odi_arr[i] = r["odi3"]
        m2 = te & np.isfinite(odi_arr) & (odi_arr > 0)
        rho2, p2 = spearmanr(pred[m2], odi_arr[m2])
        out["pred_ahi_vs_odi"] = {"n_test": int(m2.sum()),
                                  "spearman": round(float(rho2), 4), "p": float(p2)}
        _log(f"Predicted AHI vs ODI3 (test n={int(m2.sum())}): rho={rho2:+.3f} p={p2:.1e}")
    except Exception as exc:
        out["pred_ahi_vs_odi"] = {"error": f"{type(exc).__name__}: {exc}"}

    (RES / "spo2_odi.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    _log(f"ODI3 median {out['odi_median']}; ODI3 vs AHI rho={out['spearman_odi_vs_ahi']:+.3f}")
    _log(f"Output -> results/spo2_odi.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
