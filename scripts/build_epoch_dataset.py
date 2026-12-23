#!/usr/bin/env python3
"""Build tri-modal (EEG, ECG, respiration) 30 s epoch HDF5 dataset for Challenge 2018.

Output schema (`data/processed/tri_epoch/<pipeline>/<rec>.h5`):
    eeg / ecg / resp   float16  (n_epochs, 3840)  # 30 s epochs at fs=128 Hz
    stage              int8     (n_epochs,)       # -1=U, 0..4 = W/N1/N2/N3/R
    qc/*               float32/int32 (n_epochs,)  # Per-gate quality metrics
    keep               bool     (n_epochs,)       # All QC gates passed and stage >= 0
    attrs: subject, fs=128, pipeline, source, n_epochs

Resampling pipelines (`--pipeline`):
    train     Anti-aliased polyphase resampling (`resample_poly`) for training from scratch.
    official  Zero-phase 4th-order 60 Hz Butterworth low-pass + linear interpolation
              matching the SleepFM clinical preprocessing pipeline.
Both apply record-wise per-channel z-scoring.

Epoch-level QC gates:
    1) Per-channel NaN fraction <= 1% and std > 0 (reject flatline/missing segments);
    2) Respiratory phase occupancy >= 0.8 (0.1-0.5 Hz SOS bandpass + Hilbert, 20 bins);
    3) RR quality: >= 3 beats/epoch, max RR gap <= 4 s, out-of-range RR (<250 or
       >3000 ms) fraction <= 5%;
    4) Respiratory amplitude >= 0.1x record median std and >= 0.10 absolute z-score std.

Unified QC path:
    QC metrics (including R-peak detection via `cardio.detect_rpeaks`) are always
    computed on polyphase-resampled waveforms so `train` and `official` pipelines
    share the exact same `keep` mask, avoiding high-frequency linear-interpolation
    ripple perturbing R-peak detection. Stored waveforms still follow `--pipeline`.

Writes outputs atomically (`.h5.tmp` + `os.replace`) and skips completed records
on re-run for safe resumability.

Usage:
    python scripts/build_epoch_dataset.py --limit 3
    python scripts/build_epoch_dataset.py --records tr03-0396 --pipeline official
    python scripts/build_epoch_dataset.py --make-splits
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.signal as ss

ROOT = Path(__file__).resolve().parent.parent
for _p in ("src", "src/analysis", "src/data"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import cardio_coupling as cardio
from utils.io import atomic_write_json

RAW_CINC = ROOT / "data" / "raw" / "challenge2018" / "training"


def _list_cinc_records() -> list[str]:
    return sorted(p.name for p in RAW_CINC.iterdir() if p.is_dir() and (p / f"{p.name}.hea").exists())

FS = 128.0
EPOCH_S = 30.0
EPOCH_N = int(FS * EPOCH_S)          # 3840
FS_IN = 200.0

# Epoch-level QC thresholds
NAN_FRAC_MAX = 0.01
OCC_MIN = 0.8
OCC_BINS  = 20
RR_GAP_MAX_MS = 4000.0
RR_LO_MS, RR_HI_MS = 250.0, 3000.0
RR_FILT_FRAC_MAX = 0.05
BEATS_MIN = 3
RESP_STD_REL_MIN = 0.1
# Absolute std floor (in z-score units) to reject flatline segments in recordings
# that are mostly flat with brief active periods, where the relative median gate fails.
RESP_STD_ABS_MIN = 0.10

CH_EEG, CH_ECG, CH_RESP = "C4-M1", "ECG", "AIRFLOW"


# ---------------------------------------------------------------- Resampling

def target_len(n: int) -> int:
    """Common output sample count so both resampling pipelines share identical epoch grids."""
    return (n * 128) // 200


def resample_train(x: np.ndarray) -> np.ndarray:
    """Polyphase anti-aliased resampling from 200 Hz to 128 Hz, truncated to target length."""
    y = ss.resample_poly(x, 16, 25)
    return y[: target_len(len(x))]


def resample_official(x: np.ndarray) -> np.ndarray:
    """Zero-phase 4th-order Butterworth low-pass (60 Hz) followed by linear interpolation to 128 Hz."""
    sos = ss.butter(4, 60.0, "low", fs=FS_IN, output="sos")
    xf = ss.sosfiltfilt(sos, x)
    n_out = target_len(len(x))
    t_out = np.arange(n_out) / FS
    return np.interp(t_out, np.arange(len(x)) / FS_IN, xf)


def zscore(x: np.ndarray) -> np.ndarray:
    """Record-wise z-score normalization; falls back to mean-centering if std == 0."""
    m, s = np.nanmean(x), np.nanstd(x)
    return (x - m) / s if s > 0 else (x - m)


# ---------------------------------------------------------------- QC

def epoch_occupancy(resp_ep: np.ndarray) -> float:
    """Respiratory phase occupancy across 20 phase bins (0.1-0.5 Hz SOS bandpass + Hilbert)."""
    sos = ss.butter(4, (0.1, 0.5), "band", fs=FS, output="sos")
    bp = ss.sosfiltfilt(sos, resp_ep)
    phase = np.angle(ss.hilbert(bp))
    bins = np.floor((phase + np.pi) / (2 * np.pi) * OCC_BINS).astype(int)
    bins = np.clip(bins, 0, OCC_BINS - 1)
    return np.unique(bins).size / OCC_BINS


def rr_epoch_qc(peaks: np.ndarray, n_epochs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-epoch (beats, max_gap_ms, filt_frac) from full-record R-peaks.

    Each RR interval is assigned to the epoch containing its midpoint.
    """
    beats = np.zeros(n_epochs, dtype=np.int32)
    max_gap = np.full(n_epochs, np.nan, dtype=np.float64)
    filt_frac = np.full(n_epochs, np.nan, dtype=np.float64)

    ep_of_beat = (peaks // EPOCH_N).astype(int)
    valid = (ep_of_beat >= 0) & (ep_of_beat < n_epochs)
    np.add.at(beats, ep_of_beat[valid], 1)

    if len(peaks) >= 2:
        rr_ms = np.diff(peaks) / FS * 1000.0
        mid_ep = ((peaks[:-1] + peaks[1:]) // 2 // EPOCH_N).astype(int)
        ok = (mid_ep >= 0) & (mid_ep < n_epochs)
        mid_ep, rr_ms = mid_ep[ok], rr_ms[ok]
        for e in np.unique(mid_ep):
            rrs = rr_ms[mid_ep == e]
            max_gap[e] = float(rrs.max())
            filt_frac[e] = float(np.mean((rrs < RR_LO_MS) | (rrs > RR_HI_MS)))
    return beats, max_gap, filt_frac


# ---------------------------------------------------------------- Pipeline

def build_record(rec_dir: Path, out_dir: Path, pipeline: str, redo: bool = False) -> dict:
    rec = rec_dir.name
    out_path = out_dir / f"{rec}.h5"
    if out_path.exists() and not redo:
        return {"record": rec, "skipped": True}

    t0 = time.time()
    data = challenge_load(rec_dir)
    sig = data["signals"]
    stage200 = data["hypnogram"]

    fn = resample_train if pipeline == "train" else resample_official
    eeg_raw = np.asarray(sig[CH_EEG], dtype=float)
    ecg_raw = np.asarray(sig[CH_ECG], dtype=float)
    resp_raw = np.asarray(sig[CH_RESP], dtype=float)
    eeg, ecg, resp = (zscore(fn(x)) for x in (eeg_raw, ecg_raw, resp_raw))
    # Always compute QC on polyphase-resampled waveforms so both pipelines yield
    # the exact same valid-epoch mask; reuse directly when pipeline == "train".
    if pipeline == "train":
        eeg_qc, ecg_qc, resp_qc = eeg, ecg, resp
    else:
        eeg_qc, ecg_qc, resp_qc = (
            zscore(resample_train(x)) for x in (eeg_raw, ecg_raw, resp_raw))

    n_epochs = min(len(eeg_qc) // EPOCH_N, len(ecg_qc) // EPOCH_N,
                   len(resp_qc) // EPOCH_N, len(stage200))
    if n_epochs < 20:
        raise RuntimeError(f"{rec}: too few valid epochs ({n_epochs})")
    eeg = eeg[: n_epochs * EPOCH_N].reshape(n_epochs, EPOCH_N)
    ecg = ecg[: n_epochs * EPOCH_N].reshape(n_epochs, EPOCH_N)
    resp = resp[: n_epochs * EPOCH_N].reshape(n_epochs, EPOCH_N)
    eeg_qc = eeg_qc[: n_epochs * EPOCH_N].reshape(n_epochs, EPOCH_N)
    ecg_qc = ecg_qc[: n_epochs * EPOCH_N].reshape(n_epochs, EPOCH_N)
    resp_qc = resp_qc[: n_epochs * EPOCH_N].reshape(n_epochs, EPOCH_N)
    stage = np.asarray(stage200[:n_epochs], dtype=np.int8)

    # Per-channel NaN fraction and standard deviation on QC signals
    def ch_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nan_frac = np.mean(~np.isfinite(x), axis=1)
        std = np.nanstd(x, axis=1)
        return nan_frac, std

    eeg_nan, eeg_std = ch_stats(eeg_qc)
    ecg_nan, ecg_std = ch_stats(ecg_qc)
    resp_nan, resp_std = ch_stats(resp_qc)

    # Respiratory phase occupancy (skip epochs with excessive NaNs or zero variance)
    occ = np.full(n_epochs, np.nan)
    for i in range(n_epochs):
        if resp_nan[i] <= NAN_FRAC_MAX and resp_std[i] > 0:
            try:
                occ[i] = epoch_occupancy(np.nan_to_num(resp_qc[i]))
            except Exception:
                occ[i] = np.nan

    # R-peak detection on polyphase-resampled ECG; linearly bridge short NaN gaps
    # (long dropouts are rejected by the RR max-gap gate).
    ecg_qc_full = ecg_qc.reshape(-1)
    finite = np.isfinite(ecg_qc_full)
    if finite.sum() < len(ecg_qc_full) * 0.5:
        raise RuntimeError(f"{rec}: <50% finite ECG samples")
    ecg_filled = np.interp(np.arange(len(ecg_qc_full)),
                           np.flatnonzero(finite), ecg_qc_full[finite])
    peaks = cardio.detect_rpeaks(ecg_filled, FS)
    beats, rr_gap, rr_ff = rr_epoch_qc(peaks, n_epochs)

    # Relative respiratory amplitude compared against the record median
    resp_med = float(np.nanmedian(resp_std[resp_std > 0])) if np.any(resp_std > 0) else 0.0
    resp_rel = resp_std / resp_med if resp_med > 0 else np.zeros(n_epochs)

    # Combine all epoch-level QC gates
    keep = (
        (stage >= 0)
        & (eeg_nan <= NAN_FRAC_MAX) & (ecg_nan <= NAN_FRAC_MAX) & (resp_nan <= NAN_FRAC_MAX)
        & (eeg_std > 0) & (ecg_std > 0) & (resp_std > 0)
        & (occ >= OCC_MIN)
        & (beats >= BEATS_MIN)
        & (np.nan_to_num(rr_gap, nan=np.inf) <= RR_GAP_MAX_MS)
        & (np.nan_to_num(rr_ff, nan=np.inf) <= RR_FILT_FRAC_MAX)
        & (resp_rel >= RESP_STD_REL_MIN)
        & (resp_std >= RESP_STD_ABS_MIN)          # Absolute z-score amplitude floor
    )

    tmp = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("eeg", data=eeg.astype(np.float16), compression="gzip", compression_opts=4)
        f.create_dataset("ecg", data=ecg.astype(np.float16), compression="gzip", compression_opts=4)
        f.create_dataset("resp", data=resp.astype(np.float16), compression="gzip", compression_opts=4)
        f.create_dataset("stage", data=stage)
        f.create_dataset("keep", data=keep)
        qc = f.create_group("qc")
        qc.create_dataset("occ", data=occ.astype(np.float32))
        qc.create_dataset("beats", data=beats)
        qc.create_dataset("rr_max_gap_ms", data=rr_gap.astype(np.float32))
        qc.create_dataset("rr_filt_frac", data=rr_ff.astype(np.float32))
        qc.create_dataset("resp_std_rel", data=resp_rel.astype(np.float32))
        qc.create_dataset("resp_std_abs", data=resp_std.astype(np.float32))
        f.attrs.update({"subject": rec, "fs": FS, "pipeline": pipeline,
                        "source": str(rec_dir), "n_epochs": n_epochs})
    os.replace(tmp, out_path)

    # Track primary rejection reason per epoch (first failing gate) for summary reporting
    reasons = np.zeros(n_epochs, dtype=np.int32)   # 0: keep, 1: U, 2: nan/std, 3: occ, 4: rr, 5: resp_flat, 6: resp_abs
    reasons[stage < 0] = 1
    reasons[(reasons == 0) & ((eeg_nan > NAN_FRAC_MAX) | (ecg_nan > NAN_FRAC_MAX)
                              | (resp_nan > NAN_FRAC_MAX))] = 2
    reasons[(reasons == 0) & (occ < OCC_MIN)] = 3
    reasons[(reasons == 0) & ((beats < BEATS_MIN)
                              | (np.nan_to_num(rr_gap, nan=np.inf) > RR_GAP_MAX_MS)
                              | (np.nan_to_num(rr_ff, nan=np.inf) > RR_FILT_FRAC_MAX))] = 4
    reasons[(reasons == 0) & (resp_rel < RESP_STD_REL_MIN)] = 5
    reasons[(reasons == 0) & (resp_std < RESP_STD_ABS_MIN)] = 6

    stage_names = {-1: "U", 0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R"}
    kept_by_stage = {stage_names[s]: int(np.sum(keep & (stage == s)))
                     for s in sorted(stage_names)}
    return {
        "record": rec, "n_epochs": int(n_epochs), "kept": int(keep.sum()),
        "kept_by_stage": kept_by_stage,
        "beats_per_min": float(len(peaks) / (n_epochs * EPOCH_S / 60.0)),
        "reject_counts": {
            "U": int(np.sum(reasons == 1)),
            "nan_flat": int(np.sum(reasons == 2)),
            "occ": int(np.sum(reasons == 3)),
            "rr": int(np.sum(reasons == 4)),
            "resp_flat": int(np.sum(reasons == 5)),
            "resp_abs": int(np.sum(reasons == 6)),
        },
        "resp_std_abs_p50": float(np.median(resp_std)) if n_epochs else 0.0,
        "resp_flat_frac": float(np.mean(resp_std < RESP_STD_ABS_MIN)) if n_epochs else 1.0,
        "seconds": round(time.time() - t0, 1),
    }


def challenge_load(rec_dir: Path) -> dict:
    """Lazily import src/data/challenge2018_loader and load one recording."""
    import challenge2018_loader as ch2018
    return ch2018.load_record(rec_dir)


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["train", "official"], default="train")
    ap.add_argument("--records", nargs="*", default=None, help="Specific record IDs to process (default: all downloaded records)")
    ap.add_argument("--limit", type=int, default=None, help="Process only the first N records")
    ap.add_argument("--out", default=None, help="Output directory (default: data/processed/tri_epoch/<pipeline>)")
    ap.add_argument("--make-splits", action="store_true",
                    help="Generate subject-level 80/10/10 train/val/test splits JSON only")
    ap.add_argument("--split-seed", type=int, default=1,
                    help="Random seed for subject-level splits (default: 1)")
    ap.add_argument("--redo", action="store_true", help="Overwrite existing outputs instead of skipping completed records")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else ROOT / "data" / "processed" / "tri_epoch" / args.pipeline
    out_dir.mkdir(parents=True, exist_ok=True)

    records = args.records or _list_cinc_records()
    if args.limit:
        records = records[: args.limit]

    if args.make_splits:
        rng = np.random.default_rng(args.split_seed)
        recs = sorted(records)
        perm = rng.permutation(len(recs))
        n_tr = int(len(recs) * 0.8)
        n_va = int(len(recs) * 0.1)
        splits = {
            "train": [recs[i] for i in perm[:n_tr]],
            "val": [recs[i] for i in perm[n_tr : n_tr + n_va]],
            "test": [recs[i] for i in perm[n_tr + n_va :]],
            "seed": args.split_seed, "n_records": len(recs),
        }
        p = out_dir.parent / "splits.json"
        atomic_write_json(p, splits, indent=1)
        print(f"splits -> {p} (train/val/test = {n_tr}/{n_va}/{len(recs)-n_tr-n_va})")
        return

    print(f"pipeline={args.pipeline} | {len(records)} records | out={out_dir}", flush=True)
    summaries = []
    for i, rec in enumerate(records, 1):
        rec_dir = ROOT / "data" / "raw" / "challenge2018" / "training" / rec
        try:
            s = build_record(rec_dir, out_dir, args.pipeline, redo=args.redo)
        except Exception as e:                      # Isolate per-record failures
            s = {"record": rec, "error": repr(e)}
        summaries.append(s)
        if s.get("skipped"):
            print(f"[{i}/{len(records)}] {rec} skipped (exists)", flush=True)
        elif "error" in s:
            print(f"[{i}/{len(records)}] {rec} ERROR: {s['error']}", flush=True)
        else:
            print(f"[{i}/{len(records)}] {rec} epochs={s['n_epochs']} kept={s['kept']} "
                  f"({s['seconds']}s) reject={s['reject_counts']} stage={s['kept_by_stage']}",
                  flush=True)

    summary_path = out_dir / "build_summary.json"
    prev = {}
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    prev.setdefault("records", {})
    for s in summaries:
        prev["records"][s["record"]] = s
    tmp = summary_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, summary_path)

    done = [s for s in summaries if "error" not in s]
    kept = sum(s.get("kept", 0) for s in done)
    epochs = sum(s.get("n_epochs", 0) for s in done)
    print(f"== Summary: {len(done)}/{len(records)} succeeded, kept {kept}/{epochs} "
          f"({100*kept/max(epochs,1):.1f}%); summary -> {summary_path}")


if __name__ == "__main__":
    main()
