"""Multi-seed retrieval summary on ISRUC-Sleep vs Challenge 2018.

Aggregates 30 s epoch-level and matched-pool 5-min retrieval top-1 accuracy
across seeds (mean, sample SD, range) and computes cross-cohort ratios normalized
by SleepFM zero-shot reference baselines:
  - 30 s epoch-level: tiers.main["eeg->ecg"] from results/isruc_eval/test_<run>.json
  - 5-min matched pool: ours_5min_agg from results/isruc_eval/sleepfm_test_<run>.json
  - Reference denominators: SleepFM zero-shot top-1 on Challenge 2018 (0.0607 / 0.0245)
    and ISRUC-Sleep (read from sleepfm_test_*.json).

Missing result files are skipped with an explicit N-MISMATCH warning.

Usage: python scripts/eval_isruc_summary.py
"""

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IE = ROOT / "results" / "isruc_eval"
SB = ROOT / "results" / "sleepfm_baseline"
LC = ROOT / "results" / "loo_cl"
SEED_N = 8   # default seeds 0..7 (softmask uses 5 seeds); --seed-n 12 for extended runs

# Challenge 2018 matched-pool SleepFM zero-shot reference (from results/sleepfm_baseline/test_994.json)
SF_CH = {"eeg->ecg": 0.0607, "ecg->eeg": 0.0245}


def build_models(seed_n):
    """Return run names and Challenge matched-pool filenames for each pretraining variant.

    Uses seed_n runs for A1 and vicreg_w3, and 5 runs for softmask.
    """
    return {
        "A1": {"runs": ["a1_994_d256"] + [f"a1_994_seed{i}" for i in range(1, seed_n)],
               "ch_pool": (["test_994.json", "test_994_seed1.json", "test_994_seed2.json"]
                           + [f"test_994_a1_994_seed{i}.json" for i in range(3, seed_n)])},
        "vicreg_w3": {"runs": ["a1_vicreg_w3"] + [f"a1_vicreg_w3_seed{i}" for i in range(1, seed_n)],
                      "ch_pool": [f"test_994_a1_vicreg_w3.json"]
                                 + [f"test_994_a1_vicreg_w3_seed{i}.json"
                                    for i in range(1, seed_n)]},
        "softmask": {"runs": ["a1_softmask"] + [f"a1_softmask_seed{i}" for i in range(1, 5)],
                     "ch_pool": [f"test_994_a1_softmask.json"]
                                + [f"test_994_a1_softmask_seed{i}.json" for i in range(1, 5)]},
    }


MODELS = build_models(SEED_N)
DIRS = ["eeg->ecg", "ecg->eeg"]


def _rd(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def epochs_top1(run):
    """Load 30 s epoch-level ISRUC top-1 retrieval metrics from test_<run>.json."""
    d = _rd(IE / f"test_{run}.json")
    if not d:
        return None
    m = d["tiers"]["main"]
    return {k: m[k]["top1"] for k in DIRS}


def isruc_pool(run):
    d = _rd(IE / f"sleepfm_test_{run}.json")
    if not d:
        return None
    o = d["ours_5min_agg"]
    return {k: o[k]["top1"] for k in DIRS}


def isruc_sf_ref():
    """Load ISRUC SleepFM zero-shot reference top-1 metrics from sleepfm_test_*.json."""
    for f in sorted(IE.glob("sleepfm_test_*.json")):
        d = _rd(f)
        if d and "sleepfm" in d:
            r = d["sleepfm"]["retrieval"]
            return {k: r[k]["top1"] for k in DIRS}, f.name
    return None, None


def challenge_main(run):
    d = _rd(LC / run / "eval_test_m1000000.json")
    if not d:
        return None
    m = d["tiers"]["main"]
    return {k: m[k]["top1"] for k in DIRS}


def challenge_pool(fn):
    d = _rd(SB / fn)
    if not d:
        return None
    o = d["ours_5min_agg"]
    return {k: o[k]["top1"] for k in DIRS}


def _stats(xs):
    sd = st.stdev(xs) if len(xs) > 1 else 0.0   # sample SD (ddof=1)
    return (st.mean(xs), sd, min(xs), max(xs)) if xs else None


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-n", type=int, default=SEED_N,
                    help="Number of paired seeds per model (default: 8; e.g. 12 for extended set)")
    args = ap.parse_args()
    models = build_models(args.seed_n)
    if args.seed_n != SEED_N:
        print(f"!! Extended seed count seed_n={args.seed_n} (non-default) -- report separately from n={SEED_N}")

    sf_isruc, sf_src = isruc_sf_ref()
    print(f"ISRUC SleepFM zero-shot ref (from {sf_src}): " +
          " ".join(f"{k}={v:.4f}" for k, v in sf_isruc.items()))
    print("Challenge SleepFM zero-shot ref: " + " ".join(f"{k}={v:.4f}" for k, v in SF_CH.items()))

    for name, spec in models.items():
        runs, chp = spec["runs"], spec["ch_pool"]
        n_exp = len(runs)
        print(f"\n===== {name} (expected n={n_exp}) =====")

        # 1. 30 s epoch-level retrieval
        rows = [(r, epochs_top1(r)) for r in runs]
        got = [(r, v) for r, v in rows if v]
        if len(got) != n_exp:
            print(f"  !! N-MISMATCH(epoch): {len(got)}/{n_exp}")
        for k in DIRS:
            xs = [v[k] for _, v in got]
            s = _stats(xs)
            if s:
                print(f"  [30s  {k}] mean={s[0]*100:.3f}%  SD={s[1]*100:.3f}pp  "
                      f"range=[{s[2]*100:.3f},{s[3]*100:.3f}]%  (chance 1/75478={1e5/75478:.2f}e-5 "
                      f"-> x{s[0]/(1/75478):.0f})")

        # 2. 5-min matched-pool retrieval
        pool = [(r, isruc_pool(r)) for r in runs]
        gotp = [(r, v) for r, v in pool if v]
        if len(gotp) != n_exp:
            print(f"  !! N-MISMATCH(5min): {len(gotp)}/{n_exp}")
        for k in DIRS:
            xs = [v[k] for _, v in gotp]
            s = _stats(xs)
            if s:
                ratio_ic = [v[k] / sf_isruc[k] for _, v in gotp]
                print(f"  [5min {k}] ours mean={s[0]*100:.2f}%  SD={s[1]*100:.2f}pp  "
                      f"range=[{s[2]*100:.2f},{s[3]*100:.2f}]%  "
                      f"| ISRUC/SleepFM(ISRUC)={s[0]/sf_isruc[k]:.2f}"
                      f"(per-seed SD {((st.stdev(ratio_ic) if len(ratio_ic) > 1 else 0.0)):.2f})")

        # 3. Cross-cohort SleepFM-normalized ratios (matched seeds)
        ch = []
        for i, r in enumerate(runs):
            m = challenge_main(r)
            p = challenge_pool(chp[i])
            if m and p:
                ch.append((i, m, p))
        if len(ch) != n_exp:
            print(f"  !! N-MISMATCH(cross-cohort): {len(ch)}/{n_exp}")
        for k in DIRS:
            ch_ratios = [p[k] / SF_CH[k] for _, _, p in ch]
            is_ratios = []
            for i, m, p in ch:
                ip = isruc_pool(runs[i])
                if ip and sf_isruc:
                    is_ratios.append(ip[k] / sf_isruc[k])
            if ch_ratios and is_ratios:
                print(f"  [ratio {k}] Challenge {st.mean(ch_ratios):.2f}"
                      f"+/-{(st.stdev(ch_ratios) if len(ch_ratios) > 1 else 0.0):.2f} -> ISRUC {st.mean(is_ratios):.2f}"
                      f"+/-{(st.stdev(is_ratios) if len(is_ratios) > 1 else 0.0):.2f} (n={len(is_ratios)})")
        # Per-seed breakdown (30s / 5min eeg->ecg top-1)
        print("  per-seed: " + " | ".join(
            f"s{i}:{v['eeg->ecg']*100:.2f}/{(p['eeg->ecg']*100 if (p := isruc_pool(r)) else float('nan')):.2f}"
            for i, (r, v) in enumerate(got)))


if __name__ == "__main__":
    main()
