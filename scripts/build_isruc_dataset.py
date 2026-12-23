#!/usr/bin/env python3
"""Build tri-modal epoch HDF5 dataset for ISRUC-Sleep (NEMAR BIDS nm000111, Cohort I).

Mirrors the Challenge 2018 preprocessing pipeline (`build_epoch_dataset.py`) for
external generalization evaluation: 30 s epochs at 128 Hz, record-wise per-channel
z-scoring, and identical QC gates.

Outputs: data/processed/isruc_epoch/<pipeline>/<rec>.h5
    eeg / ecg / resp  float16 (n_epochs, 3840)
    stage int8 (-1=U, 0..4 = W/N1/N2/N3/R); keep bool; qc/*;
    attrs (subject, fs, pipeline, source, n_epochs, eeg_ch, ecg_ch, resp_ch, sf_in)
    Also writes `build_summary_<pipeline>.json` and `splits.json` (`{"test": ...}`).

Channel mapping:
    EEG  = C4-* (e.g. C4-A1 / C4-M2, or bare C4 fallback)
    ECG  = X2 (or positional numeric alias)
    resp = X6 (airflow; falls back to X7/X8 or positional numeric alias)
Stage mapping from events.tsv `value`: 0=W, 1=N1, 2=N2, 3=N3, 5=R, 6=U (scorer 1).

Usage:
    python scripts/build_isruc_dataset.py --limit 2
    python scripts/build_isruc_dataset.py --workers 6
    python scripts/build_isruc_dataset.py --probe sub-I001,sub-I042,sub-I056,sub-I073,sub-I090
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py
import numpy as np
import scipy.signal as ss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_epoch_dataset as bed  # noqa: E402  (reuse zscore, resampling, QC gates, constants)

RAW = ROOT / "data" / "raw" / "isruc_bids"
OUT = ROOT / "data" / "processed" / "isruc_epoch"

STAGE_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: -1}   # ISRUC codes -> W/N1/N2/N3/R/U


def resolve_channels(names):
    low = {}
    for c in names:
        low.setdefault(c.strip().lower(), c)
    eeg = next((orig for k, orig in low.items()
                if k.startswith("c4-") or k.startswith("c4_")), None)
    fallback = None
    if eeg is None and "c4" in low:            # Fallback for unreferenced C4 label (e.g. sub-I040)
        eeg = low["c4"]
        fallback = "eeg=plain-C4"
    ecg = low.get("x2")
    resp = low.get("x6") or low.get("x7") or low.get("x8")
    if resp is not None and resp.strip().lower() != "x6":
        fallback = (fallback + " " if fallback else "") + f"resp={resp}"
    if ecg is None or resp is None:
        # Some subjects label auxiliary channels X1..X8 as consecutive integers (e.g. 24..31).
        # Sorting numeric channel names maps index 1 -> X2 (ECG) and index 5 -> X6 (respiration).
        nums = sorted((c.strip() for c in names if c.strip().isdigit()), key=int)
        if len(nums) >= 8:
            if ecg is None:
                ecg = nums[1]
                fallback = (fallback + " " if fallback else "") + f"ecg=num({nums[1]})"
            if resp is None:
                resp = nums[5]
                fallback = (fallback + " " if fallback else "") + f"resp=num({nums[5]})"
    return eeg, ecg, resp, fallback


def isruc_load(rec_dir: Path):
    """Load one BIDS subject: raw-rate signals dict, 30 s int8 hypnogram, and channel metadata."""
    import mne
    edf = next((rec_dir / "eeg").glob("*_eeg.edf"))
    ev = next((rec_dir / "eeg").glob("*_events.tsv"))
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    sf_in = float(raw.info["sfreq"])
    eeg_ch, ecg_ch, resp_ch, fallback = resolve_channels(raw.ch_names)
    if eeg_ch is None or ecg_ch is None or resp_ch is None:
        raise RuntimeError(f"{rec_dir.name}: failed to resolve channels "
                           f"(eeg={eeg_ch}, ecg={ecg_ch}, resp={resp_ch})")
    sig = {m: np.asarray(raw.get_data(picks=ch)[0], dtype=float)
           for m, ch in (("eeg", eeg_ch), ("ecg", ecg_ch), ("resp", resp_ch))}
    n_epochs_edf = len(sig["eeg"]) // int(bed.EPOCH_S * sf_in)
    del raw

    stage = np.full(n_epochs_edf, -1, dtype=np.int8)
    with open(ev, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            try:
                v = int(float(row["value"]))
            except (KeyError, ValueError):
                continue
            onset, dur = float(row["onset"]), float(row["duration"])
            s = int(onset // bed.EPOCH_S)
            e = int((onset + dur) // bed.EPOCH_S)
            if e > s:
                stage[s:min(e, n_epochs_edf)] = STAGE_MAP.get(v, -1)
    meta = {"subject": rec_dir.name, "sf_in": sf_in, "eeg_ch": eeg_ch,
            "ecg_ch": ecg_ch, "resp_ch": resp_ch, "resp_fallback": fallback}
    return {"signals": sig, "hypnogram": stage, "meta": meta}


def resample_generic(x, sf_in, sf_out=128.0):
    """Resample from arbitrary input rate `sf_in` to `sf_out` (128 Hz) via polyphase filtering."""
    fr = Fraction(int(round(sf_out)), int(round(sf_in))).limit_denominator(1000)
    return ss.resample_poly(x, fr.numerator, fr.denominator)


def build_record(rec_dir: Path, out_dir: Path, pipeline: str, redo: bool = False) -> dict:
    rec = rec_dir.name
    out_path = out_dir / f"{rec}.h5"
    if out_path.exists() and not redo:
        return {"record": rec, "skipped": True}
    t0 = time.time()
    try:
        data = isruc_load(rec_dir)
    except Exception as e:                      # noqa: BLE001 - record error without aborting batch
        return {"record": rec, "error": f"{type(e).__name__}: {e}"}

    sig, stage, meta = data["signals"], data["hypnogram"], data["meta"]
    sf_in = meta["sf_in"]
    if pipeline == "train":
        fn = lambda x: resample_generic(x, sf_in)          # noqa: E731
    else:
        if abs(sf_in - 200.0) > 1e-6:
            return {"record": rec, "error": f"official pipeline only supports 200 Hz (sf={sf_in})"}
        fn = bed.resample_official
    eeg_raw, ecg_raw, resp_raw = sig["eeg"], sig["ecg"], sig["resp"]
    eeg, ecg, resp = (bed.zscore(fn(x)) for x in (eeg_raw, ecg_raw, resp_raw))
    if pipeline == "train":
        eeg_qc, ecg_qc, resp_qc = eeg, ecg, resp
    else:
        eeg_qc, ecg_qc, resp_qc = (bed.zscore(resample_generic(x, sf_in))
                                   for x in (eeg_raw, ecg_raw, resp_raw))

    EN = bed.EPOCH_N
    n_epochs = min(len(eeg_qc) // EN, len(ecg_qc) // EN, len(resp_qc) // EN, len(stage))
    if n_epochs < 20:
        return {"record": rec, "error": f"too few valid epochs ({n_epochs})"}
    eeg, ecg, resp = (x[: n_epochs * EN].reshape(n_epochs, EN) for x in (eeg, ecg, resp))
    eeg_qc, ecg_qc, resp_qc = (x[: n_epochs * EN].reshape(n_epochs, EN)
                               for x in (eeg_qc, ecg_qc, resp_qc))
    stage = np.asarray(stage[:n_epochs], dtype=np.int8)

    def ch_stats(x):
        return np.mean(~np.isfinite(x), axis=1), np.nanstd(x, axis=1)

    eeg_nan, eeg_std = ch_stats(eeg_qc)
    ecg_nan, ecg_std = ch_stats(ecg_qc)
    resp_nan, resp_std = ch_stats(resp_qc)

    occ = np.full(n_epochs, np.nan)
    for i in range(n_epochs):
        if resp_nan[i] <= bed.NAN_FRAC_MAX and resp_std[i] > 0:
            try:
                occ[i] = bed.epoch_occupancy(np.nan_to_num(resp_qc[i]))
            except Exception:                    # noqa: BLE001
                occ[i] = np.nan

    ecg_full = ecg_qc.reshape(-1)
    finite = np.isfinite(ecg_full)
    if finite.sum() < len(ecg_full) * 0.5:
        return {"record": rec, "error": "<50% finite ECG samples"}
    ecg_filled = np.interp(np.arange(len(ecg_full)),
                           np.flatnonzero(finite), ecg_full[finite])
    peaks = bed.cardio.detect_rpeaks(ecg_filled, bed.FS)
    beats, rr_gap, rr_ff = bed.rr_epoch_qc(peaks, n_epochs)

    resp_med = float(np.nanmedian(resp_std[resp_std > 0])) if np.any(resp_std > 0) else 0.0
    resp_rel = resp_std / resp_med if resp_med > 0 else np.zeros(n_epochs)

    keep = (
        (stage >= 0)
        & (eeg_nan <= bed.NAN_FRAC_MAX) & (ecg_nan <= bed.NAN_FRAC_MAX)
        & (resp_nan <= bed.NAN_FRAC_MAX)
        & (eeg_std > 0) & (ecg_std > 0) & (resp_std > 0)
        & (occ >= bed.OCC_MIN)
        & (beats >= bed.BEATS_MIN)
        & (np.nan_to_num(rr_gap, nan=np.inf) <= bed.RR_GAP_MAX_MS)
        & (np.nan_to_num(rr_ff, nan=np.inf) <= bed.RR_FILT_FRAC_MAX)
        & (resp_rel >= bed.RESP_STD_REL_MIN)
        & (resp_std >= bed.RESP_STD_ABS_MIN)
    )

    tmp = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        for k, x in (("eeg", eeg), ("ecg", ecg), ("resp", resp)):
            f.create_dataset(k, data=x.astype(np.float16),
                             compression="gzip", compression_opts=4)
        f.create_dataset("stage", data=stage)
        f.create_dataset("keep", data=keep)
        qc = f.create_group("qc")
        qc.create_dataset("occ", data=occ.astype(np.float32))
        qc.create_dataset("beats", data=beats)
        qc.create_dataset("rr_max_gap_ms", data=rr_gap.astype(np.float32))
        qc.create_dataset("rr_filt_frac", data=rr_ff.astype(np.float32))
        qc.create_dataset("resp_std_rel", data=resp_rel.astype(np.float32))
        qc.create_dataset("resp_std_abs", data=resp_std.astype(np.float32))
        f.attrs.update({"subject": rec, "fs": bed.FS, "pipeline": pipeline,
                        "source": str(rec_dir), "n_epochs": n_epochs,
                        "eeg_ch": meta["eeg_ch"], "ecg_ch": meta["ecg_ch"],
                        "resp_ch": meta["resp_ch"], "sf_in": sf_in})
    os.replace(tmp, out_path)

    stage_names = {-1: "U", 0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R"}
    kept_by_stage = {stage_names[s]: int(np.sum(keep & (stage == s)))
                     for s in sorted(stage_names)}
    return {
        "record": rec, "n_epochs": int(n_epochs), "kept": int(keep.sum()),
        "kept_by_stage": kept_by_stage,
        "resp_ch": meta["resp_ch"], "fallback": bool(meta["resp_fallback"]),
        "sf_in": sf_in,
        "beats_per_min": float(len(peaks) / (n_epochs * bed.EPOCH_S / 60.0)),
        "seconds": round(time.time() - t0, 1),
    }


def probe(recs):
    """Inspect candidate respiratory channels (X6/X7/X8): band power fraction, peak rate, and pairwise correlations."""
    import mne

    def band(x, sf):
        sos = ss.butter(3, [0.1, 0.5], btype="bandpass", fs=sf, output="sos")
        return ss.sosfiltfilt(sos, x - x.mean())

    out = {}
    for rec in recs:
        edf = next((RAW / rec / "eeg").glob("*_eeg.edf"))
        raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
        low = {c.strip().lower(): c for c in raw.ch_names}
        sf = float(raw.info["sfreq"])
        row = {"sf": sf}
        sigs = {}
        for ch in ("x6", "x7", "x8"):
            if ch in low:
                x = np.asarray(raw.get_data(picks=low[ch])[0], dtype=float)
                b = band(x, sf)
                sigs[ch] = b
                f, p = ss.welch(b, fs=sf, nperseg=int(sf * 120))
                m = (f > 0.08) & (f < 0.6)
                row[ch] = {"band_frac": float(p[m].sum() / max(p.sum(), 1e-12)),
                           "resp_hz": float(f[m][np.argmax(p[m])])}
        for a, b_ in (("x6", "x7"), ("x6", "x8"), ("x7", "x8")):
            if a in sigs and b_ in sigs:
                n = min(len(sigs[a]), len(sigs[b_]))
                row[f"r_{a}_{b_}"] = float(np.corrcoef(sigs[a][:n], sigs[b_][:n])[0, 1])
        out[rec] = row
        print(json.dumps({rec: row}, ensure_ascii=False))
    p = ROOT / "results" / "isruc_channel_probe.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    print(f"-> {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["train", "official"], default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--records", default="")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--probe", default="")
    args = ap.parse_args()

    if args.probe:
        probe([r.strip() for r in args.probe.split(",") if r.strip()])
        return

    if args.records:
        rec_dirs = [RAW / r.strip() for r in args.records.split(",") if r.strip()]
    else:
        rec_dirs = sorted(p for p in RAW.glob("sub-*") if p.is_dir())
    if args.limit:
        rec_dirs = rec_dirs[: args.limit]
    out_dir = OUT / args.pipeline
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(build_record, d, out_dir, args.pipeline, args.redo): d
                    for d in rec_dirs}
            for fu in as_completed(futs):
                r = fu.result()
                results.append(r)
                tag = r.get("error", "skip" if r.get("skipped") else
                            f"kept {r.get('kept')}/{r.get('n_epochs')}")
                print(f"[{len(results)}/{len(rec_dirs)}] {r['record']}: {tag}", flush=True)
    else:
        for i, d in enumerate(rec_dirs, 1):
            r = build_record(d, out_dir, args.pipeline, args.redo)
            results.append(r)
            tag = r.get("error", "skip" if r.get("skipped") else
                        f"kept {r.get('kept')}/{r.get('n_epochs')}")
            print(f"[{i}/{len(rec_dirs)}] {r['record']}: {tag}", flush=True)

    ok = [r for r in results if "error" not in r and not r.get("skipped")]
    err = [r for r in results if "error" in r]
    summary = {"pipeline": args.pipeline, "done": len(ok), "errors": len(err),
               "records": results}
    p_sum = OUT / f"build_summary_{args.pipeline}.json"
    tmp_s = p_sum.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp_s, p_sum)
    if not args.records and not args.limit:
        recs = sorted(p.stem for p in out_dir.glob("*.h5"))
        p_sp = OUT / "splits.json"
        tmp_sp = p_sp.with_suffix(".json.tmp")
        tmp_sp.write_text(json.dumps({"test": recs, "note": "ISRUC external test set only"},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp_sp, p_sp)
    print(f"\nDONE {len(ok)} ok / {len(err)} err / {len(results)} total")
    for r in err:
        print("ERR:", r["record"], r["error"])


if __name__ == "__main__":
    main()
