#!/usr/bin/env python3
"""Summarize 3-seed event detector performance on Challenge 2018 test (n=100) and UCDDB zero-shot (n=25).

Aggregates all 6 modality arms across 3 seeds plus the 3.5 Hz chest low-pass ablation.

Output: results/event_e3/summary_3seed.json (atomic write)
Usage: python scripts/eval_event_summary.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
E3_DIR = ROOT / "results" / "event_e3"
E4_PATH = ROOT / "results" / "osa_e4_ucddb.json"
OUT_PATH = E3_DIR / "summary_3seed.json"

ARM_BASES = (
    "ev_ecg",
    "ev_eeg_c4",
    "ev_eeg-ecg",
    "ev_chest",
    "ev_chest-ecg",
    "ev_eeg-resp",
)
SEEDS = (0, 1, 2)


def _ms(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0,
        "vals": [round(float(x), 4) for x in a],
    }


def _extract_e3(d: dict) -> dict:
    ep = d["epoch_metrics_test"]
    sw = d["bottom_up_ahi_test"]["short_window"]["from_sleep_onset"]
    sb = d["bottom_up_ahi_test"]["stage_blocks_10min"]["by_stage"]
    return {
        "epoch_auroc": ep["auroc"],
        "epoch_auprc": ep["auprc"],
        "epoch_f1": ep["at_val_f1_thr"]["f1"],
        "per_rec_auroc": ep["per_record_auroc_mean"],
        "onset_10m_rho": sw["10min"]["spearman_ahi"],
        "onset_10m_au15": sw["10min"]["clf_raw_prob"]["ahi_ge15"]["auroc"],
        "onset_30m_rho": sw["30min"]["spearman_ahi"],
        "onset_30m_au15": sw["30min"]["clf_raw_prob"]["ahi_ge15"]["auroc"],
        "onset_90m_rho": sw["90min"]["spearman_ahi"],
        "onset_90m_au15": sw["90min"]["clf_raw_prob"]["ahi_ge15"]["auroc"],
        "onset_full_rho": sw["full"]["spearman_ahi"],
        "onset_full_au15": sw["full"]["clf_raw_prob"]["ahi_ge15"]["auroc"],
        "onset_full_au30": sw["full"]["clf_raw_prob"]["ahi_ge30"]["auroc"],
        "onset_full_desat": sw["full"]["spearman_desat"],
        "blk_W_rho": sb["W"]["spearman_ahi"],
        "blk_Light_rho": sb["Light"]["spearman_ahi"],
        "blk_Light_au15": sb["Light"]["clf_raw_prob"]["ahi_ge15"]["auroc"],
        "blk_N3_rho": sb["N3"]["spearman_ahi"],
        "blk_REM_rho": sb["REM"]["spearman_ahi"],
        "val_recheck_delta": d["val_recheck"]["delta_auprc_vs_best"],
    }


def _extract_e4(r: dict) -> dict:
    ep = r["epoch_ge15s"]
    ep0 = r["epoch_any_gt0"]
    bu = r["bottom_up_ahi"]
    sb = r["stage_blocks_10min"]
    return {
        "epoch_auroc": ep["auroc"],
        "epoch_auprc": ep["auprc"],
        "epoch_any_auroc": ep0["auroc"],
        "per_rec_auroc": ep["per_record_auroc_mean"],
        "onset_10m_rho": bu["10min"]["spearman_ahi_tst"],
        "onset_10m_au15": bu["10min"]["auroc_tst_ge15"],
        "onset_30m_rho": bu["30min"]["spearman_ahi_tst"],
        "onset_30m_au15": bu["30min"]["auroc_tst_ge15"],
        "onset_90m_rho": bu["90min"]["spearman_ahi_tst"],
        "onset_90m_au15": bu["90min"]["auroc_tst_ge15"],
        "onset_full_rho": bu["full"]["spearman_ahi_tst"],
        "onset_full_au15": bu["full"]["auroc_tst_ge15"],
        "onset_full_au30": bu["full"]["auroc_tst_ge30"],
        "onset_full_desat": bu["full"]["spearman_desat"],
        "sleep_only_rho": bu["sleep_only"]["spearman_ahi_tst"],
        "sleep_only_au15": bu["sleep_only"]["auroc_tst_ge15"],
        "sleep_only_au30": bu["sleep_only"]["auroc_tst_ge30"],
        "sleep_only_desat": bu["sleep_only"]["spearman_desat"],
        "blk_Light_rho": sb["Light"]["spearman_ahi_tst"],
        "blk_Light_au15": sb["Light"]["auroc_tst_ge15"],
    }


def main() -> None:
    e4 = json.loads(E4_PATH.read_text(encoding="utf-8"))["part_a_e3_zero_shot"]
    summary = {"arms_3seed": {}, "ablation_lp4": {}}

    for base in ARM_BASES:
        e3_rows, e4_rows = [], []
        for s in SEEDS:
            arm = f"{base}_seed{s}"
            d3 = json.loads((E3_DIR / arm / "eval_test.json").read_text(encoding="utf-8"))
            assert abs(d3["val_recheck"]["delta_auprc_vs_best"]) < 1e-4, f"Checkpoint reload check failed: {arm}"
            e3_rows.append(_extract_e3(d3))
            e4_rows.append(_extract_e4(e4[arm]))
        summary["arms_3seed"][base] = {
            "cinc_test": {k: _ms([r[k] for r in e3_rows]) for k in e3_rows[0]},
            "ucddb_zero_shot": {k: _ms([r[k] for r in e4_rows]) for k in e4_rows[0]},
        }

    # 3.5 Hz lowpass chest ablation
    lp_arm = "ev_chest_lp4_seed0"
    d3_lp = json.loads((E3_DIR / lp_arm / "eval_test.json").read_text(encoding="utf-8"))
    summary["ablation_lp4"][lp_arm] = {
        "cinc_test": _extract_e3(d3_lp),
        "ucddb_zero_shot": _extract_e4(e4[lp_arm]),
    }

    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT_PATH)

    print("=== Challenge 2018 Test (n=100, 3-seed mean +/- std) ===")
    for base in ARM_BASES:
        c = summary["arms_3seed"][base]["cinc_test"]
        print(
            f"{base:14s} | AUC={c['epoch_auroc']['mean']:.4f}+/-{c['epoch_auroc']['std']:.4f} "
            f"AP={c['epoch_auprc']['mean']:.4f}+/-{c['epoch_auprc']['std']:.4f} "
            f"F1={c['epoch_f1']['mean']:.4f} | "
            f"10m rho={c['onset_10m_rho']['mean']:.3f}+/-{c['onset_10m_rho']['std']:.3f} "
            f"full rho={c['onset_full_rho']['mean']:.4f}+/-{c['onset_full_rho']['std']:.4f} "
            f"AU15={c['onset_full_au15']['mean']:.4f}+/-{c['onset_full_au15']['std']:.4f} "
            f"desat={c['onset_full_desat']['mean']:.4f}+/-{c['onset_full_desat']['std']:.4f} "
            f"Light={c['blk_Light_rho']['mean']:.4f}"
        )

    print("\n=== UCDDB Zero-Shot (n=25, 3-seed mean +/- std) ===")
    for base in ARM_BASES:
        u = summary["arms_3seed"][base]["ucddb_zero_shot"]
        print(
            f"{base:14s} | AUC={u['epoch_auroc']['mean']:.4f}+/-{u['epoch_auroc']['std']:.4f} "
            f"AP={u['epoch_auprc']['mean']:.4f}+/-{u['epoch_auprc']['std']:.4f} | "
            f"10m rho={u['onset_10m_rho']['mean']:.3f}+/-{u['onset_10m_rho']['std']:.3f} "
            f"30m rho={u['onset_30m_rho']['mean']:.3f}+/-{u['onset_30m_rho']['std']:.3f} "
            f"full rho={u['onset_full_rho']['mean']:.4f}+/-{u['onset_full_rho']['std']:.4f} "
            f"AU15={u['onset_full_au15']['mean']:.4f}+/-{u['onset_full_au15']['std']:.4f} "
            f"desat={u['onset_full_desat']['mean']:.4f}+/-{u['onset_full_desat']['std']:.4f} "
            f"Light={u['blk_Light_rho']['mean']:.4f}"
        )

    print("\n=== Ablation: ev_chest_lp4_seed0 (3.5 Hz lowpass) ===")
    lp = summary["ablation_lp4"][lp_arm]
    print("  CinC :", {k: lp["cinc_test"][k] for k in ("epoch_auroc", "epoch_auprc", "onset_full_rho", "onset_full_au15", "onset_full_desat", "blk_Light_rho")})
    print("  UCDDB:", {k: lp["ucddb_zero_shot"][k] for k in ("epoch_auroc", "epoch_auprc", "onset_full_rho", "onset_full_au15", "onset_full_desat", "blk_Light_rho")})


if __name__ == "__main__":
    main()
