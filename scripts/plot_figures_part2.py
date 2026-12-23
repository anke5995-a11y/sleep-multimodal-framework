#!/usr/bin/env python3
"""Vector figure renderer (Part 2):
  - fig3_routing_and_loso (14.4 x 4.65 in): 2x2 grid
    (A: 4D State-Axis Pareto Frontier Acc x N1 Recall x Channels x mF1,
     B: 1 Hz Pruning across Ridge/TwoStage/RF/HGB/No-Flow + Subtype Dominance,
     C: ISRUC n=100 Subject IQR/p10 Shift Slope + 100-Fold LOSO Forest,
     D: UCDDB n=25 Exact 25-Fold LOSO + Integrated Clinical AHI Cutoff Heatmap).
  - fig4_event_locked_cascade (14.4 x 5.95 in): 2x3 neurophysiology grid
    (A: Empirical C4 Curves + Clean50% Artifact Reduction dB Inset,
     B: 6-Stage Cutoff & Rejection Ladder CinC + UCDDB,
     C: Dual 600-DPI Thin-Plate Spherical-Spline Cortical Scalp Topomaps + 6-Region Strip,
     D: Dual-Cohort Constant Offset Shifts + 5-Level Jitter Curve Inset,
     E: Single-Event P(t_delta<t_alpha) + Shuffled Null + Partial r|dur Strip,
     F: Airflow-Anchored 3-Stage Cascade Timeline + Paired SD Tightening).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from plot_svg_engine import (
    PALETTE as P,
    PlotBox,
    area_under_path,
    cmap_hex,
    draw_axes_grid,
    el_bezier_arrow,
    el_card,
    el_panel_header,
    el_pill,
    esc,
    export_vector_figure,
    polyline_path,
    render_scalp_topomap_svg,
    smooth_catmull_path,
)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"


def _load(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


# =============================================================================
# FIGURE 3: 2x2 HIGH-DENSITY ROUTING, SUBTYPE & EXACT LOSO (1440 x 465)
# =============================================================================
def build_fig3() -> None:
    wp3 = _load("fw_task_adaptive_router.json")
    wp4 = _load("fw_cross_dataset_loso.json")
    eq = _load("stats_equivalence_residual.json")
    isruc = wp4["isruc_state_axis_stability"]
    ucd = wp4["ucddb_event_axis_stability"]

    S: list[str] = []

    # =========================================================================
    # PANEL A (Top-Left, x=8..714, y=8..228): 4D State-Axis Pareto Frontier
    # =========================================================================
    S.append(el_card(8, 8, 706, 220, rx=9))
    S.append(el_panel_header(20, 18, "A", "State Axis: 7-Arm Pareto Frontier (Acc × N1 Recall × Channels)", "Bubble size = channel count; shaded band = ±0.652 pt seed noise; ★ = validation-routed", P["navy"]))

    st = wp3["state_axis_staging"]["all_arms"]
    pba = PlotBox(66, 56, 444, 134, (76.1, 82.2), (42.0, 61.2))
    S.append(draw_axes_grid(
        pba,
        xticks=[76.5, 77.5, 78.5, 79.5, 80.5, 81.5],
        yticks=[44, 48, 52, 56, 60],
        grid_x=True,
        grid_y=True,
        xlabel="CinC Unseen Test Accuracy (%, 3-seed mean ± SD)",
        ylabel="N1 Stage Recall (%)",
        xlabel_dy=24,
        ylabel_dx=34,
        tick_fs=7.8,
        label_fs=8.3,
    ))

    # Seed noise floor corridor around EEG (C4)
    c4_acc = st["EEG (C4)"]["test_acc_mean"]
    S.append(f'<rect x="{pba.sx(c4_acc - 0.652):.1f}" y="{pba.y0:.1f}" width="{pba.sx(c4_acc + 0.652) - pba.sx(c4_acc - 0.652):.1f}" height="{pba.h:.1f}" fill="{P["tint_slate"]}" stroke="{P["border"]}" stroke-width="0.6" stroke-dasharray="3,2"/>')
    S.append(f'<text x="{pba.sx(c4_acc):.1f}" y="{pba.y0 + 11:.1f}" text-anchor="middle" fill="{P["muted"]}" font-size="7.1" font-weight="700">±0.652 pt noise floor</text>')

    # Spatial EEG Pareto frontier curved arrow: EEG (C4) -> 6-ch EEG
    x_c4, y_c4 = pba.sx(st["EEG (C4)"]["test_acc_mean"]), pba.sy(st["EEG (C4)"]["test_n1_mean"])
    x_6c, y_6c = pba.sx(st["6-ch EEG"]["test_acc_mean"]), pba.sy(st["6-ch EEG"]["test_n1_mean"])
    S.append(
        f'<path d="M {x_c4 + 8:.1f} {y_c4 - 6:.1f} Q {(x_c4 + x_6c) / 2 - 4:.1f} {(y_c4 + y_6c) / 2 - 14:.1f} {x_6c - 14:.1f} {y_6c + 6:.1f}" '
        f'fill="none" stroke="{P["navy"]}" stroke-width="2.0" stroke-dasharray="5,3" marker-end="url(#arr-navy)"/>'
    )
    # Clean 2-line callout card placed in the open lower-right triangle BELOW the dashed arrow (100% zero overlap!)
    S.append(f'<rect x="330" y="136" width="170" height="31" rx="6" fill="{P["tint_navy"]}" stroke="{P["navy"]}" stroke-width="0.85" filter="url(#shadow-sm)"/>')
    S.append(f'<text x="415" y="148.5" text-anchor="middle" fill="{P["navy"]}" font-size="7.5" font-weight="800">+3.39 pts Acc · +10.6 pts N1</text>')
    S.append(f'<text x="415" y="161.0" text-anchor="middle" fill="{P["navy"]}" font-size="6.9" font-weight="700">Spatial sampling gain (p = 3.8×10⁻⁹)</text>')

    # Plot all 7 arms (draw routed stars LAST so their channel numerals are never occluded!)
    arm_specs = [
        ("EEG + ECG",        "EEG+ECG",   P["coral"], False, -2,  -15, "middle"),
        ("EEG + ECG + Resp", "Tri-Modal", P["slate"], False, -10, -14, "end"),
        ("EEG + Resp",       "EEG+Resp",  P["sky"],   False,  26,  12, "start"),
        ("CAF (Gate)",       "CAF Gate",  P["plum"],  False,  24,  -8, "start"),
        ("6-ch EEG + Resp",  "6-ch+Resp", P["coral"], False, -18, -15, "end"),
        ("EEG (C4)",         "EEG (C4)★", P["teal"],  True,  -18,  15, "end"),
        ("6-ch EEG",         "6-ch EEG★", P["navy"],  True,   -4,  26, "middle"),
    ]
    for key, lbl, col, is_star, dx_l, dy_l, anchor in arm_specs:
        d = st[key]
        ax_p = pba.sx(d["test_acc_mean"])
        ay_p = pba.sy(d["test_n1_mean"])
        sd_lo = pba.sx(d["test_acc_mean"] - d["test_acc_sd"])
        sd_hi = pba.sx(d["test_acc_mean"] + d["test_acc_sd"])
        nch = d["n_channels"]
        rad = 5.2 + np.sqrt(nch) * 2.8
        # Horizontal SD whisker
        S.append(f'<line x1="{sd_lo:.1f}" y1="{ay_p:.1f}" x2="{sd_hi:.1f}" y2="{ay_p:.1f}" stroke="{col}" stroke-width="1.35" opacity="0.75"/>')
        S.append(f'<line x1="{sd_lo:.1f}" y1="{ay_p - 2.5:.1f}" x2="{sd_lo:.1f}" y2="{ay_p + 2.5:.1f}" stroke="{col}" stroke-width="1.2"/>')
        S.append(f'<line x1="{sd_hi:.1f}" y1="{ay_p - 2.5:.1f}" x2="{sd_hi:.1f}" y2="{ay_p + 2.5:.1f}" stroke="{col}" stroke-width="1.2"/>')
        # Star glow ring for routed arms
        if is_star:
            S.append(f'<circle cx="{ax_p:.1f}" cy="{ay_p:.1f}" r="{rad + 3.8:.1f}" fill="{col}" fill-opacity="0.18" stroke="{col}" stroke-width="1.0" stroke-dasharray="2.5,1.5"/>')
        S.append(f'<circle cx="{ax_p:.1f}" cy="{ay_p:.1f}" r="{rad:.1f}" fill="{col}" fill-opacity="0.88" stroke="#FFFFFF" stroke-width="1.3"/>')
        S.append(f'<text x="{ax_p:.1f}" y="{ay_p + 2.6:.1f}" text-anchor="middle" fill="#FFFFFF" font-size="6.8" font-weight="800">{nch}</text>')
        # Leader + crisp label
        lx = ax_p + dx_l
        ly = ay_p + dy_l
        if abs(dx_l) > 10 or abs(dy_l) > 11:
            S.append(f'<line x1="{ax_p + np.sign(dx_l) * rad * 0.7:.1f}" y1="{ay_p + np.sign(dy_l) * rad * 0.7:.1f}" x2="{lx - np.sign(dx_l) * 2:.1f}" y2="{ly - 2.5 if dy_l > 0 else ly + 2.5:.1f}" stroke="{col}" stroke-width="0.75" opacity="0.65"/>')
        S.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="{col}" font-size="7.6" font-weight="800">{esc(lbl)} ({d["test_acc_mean"]:.1f}%)</text>')

    # Right Summary Equivalence Card inside Panel A (x=522..702)
    S.append(f'<rect x="522" y="54" width="180" height="160" rx="7" fill="#F8FAFC" stroke="{P["light_border"]}" stroke-width="0.85"/>')
    S.append(f'<text x="612" y="70" text-anchor="middle" fill="{P["ink"]}" font-size="8.2" font-weight="800">Equivalence &amp; mF1 Audit</text>')
    S.append(f'<line x1="532" y1="77" x2="692" y2="77" stroke="{P["light_border"]}" stroke-width="0.7"/>')
    # Compact mF1 bars for top 4 arms
    mf_rows = [
        ("6-ch EEG★",   st["6-ch EEG"]["test_mf1_mean"],       P["navy"]),
        ("6-ch+Resp",   st["6-ch EEG + Resp"]["test_mf1_mean"], P["coral"]),
        ("CAF Gate",    st["CAF (Gate)"]["test_mf1_mean"],      P["plum"]),
        ("EEG (C4)★",   st["EEG (C4)"]["test_mf1_mean"],        P["teal"]),
        ("EEG+ECG",     st["EEG + ECG"]["test_mf1_mean"],       P["slate"]),
    ]
    for mi, (mlbl, mval, mcol) in enumerate(mf_rows):
        my = 90 + mi * 17.5
        S.append(f'<text x="530" y="{my + 3}" fill="{mcol}" font-size="7.2" font-weight="700">{esc(mlbl)}</text>')
        S.append(f'<rect x="584" y="{my - 4.5}" width="76" height="7.5" rx="3.5" fill="#E2E8F0"/>')
        w_m = np.clip((mval - 0.70) / 0.11, 0.05, 1.0) * 76
        S.append(f'<rect x="584" y="{my - 4.5}" width="{w_m:.1f}" height="7.5" rx="3.5" fill="{mcol}"/>')
        S.append(f'<text x="665" y="{my + 3}" fill="{P["ink"]}" font-size="7.1" font-weight="800">{mval:.3f}</text>')
    S.append(el_pill(530, 175, 164, 16, "6-ch vs +Resp: TOST p = .035 · BF₀₁ = 8.3", P["tint_coral"], P["coral"], P["coral"], 0.6, fs=6.6))
    S.append(el_pill(530, 194, 164, 15, "CAF Gate vs Base: BF₀₁ = 7.56 (Null)", P["tint_slate"], P["muted"], P["border"], 0.6, fs=6.6, fw="600"))

    # =========================================================================
    # PANEL B (Top-Right, x=724..1432, y=8..228): 1 Hz Pruning & Subtype Axis
    # =========================================================================
    S.append(el_card(724, 8, 708, 220, rx=9))
    S.append(el_panel_header(736, 18, "B", "Event Burden 1 Hz Equivalence Pruning & Obstruction Subtype", "Validation-only SESOI pruning across Ridge, Two-Stage, RF, and HGB + Subtype AUROC", P["teal"]))

    eb = wp3["event_burden_1hz"]
    sub = wp3["subtype_axis"]["candidates"]
    e2nl = eq["e2_residual_and_nonlinear"]["cinc_Full_PSG"]

    rows_b = [
        ("CinC PSG (Ridge)",    eb["Full_PSG"]["fixed_all_test_rho"],                 eb["Full_PSG"]["routed_test_rho"],                 "123→63 (−48.8%)", P["teal"]),
        ("UCDDB PSG (Ridge)",   eb["Full_PSG"]["ucddb_zs_fixed_all_rho"],             eb["Full_PSG"]["ucddb_zs_routed_rho"],             "25/25 LOSO (+0.029)", P["teal"]),
        ("CinC Two-Stage Res.", e2nl["twostage_res_ridge_real_vs_uni"]["rho_A"],      e2nl["twostage_res_ridge_real_vs_uni"]["rho_B"],   "Prune Cpl (0 gain)", P["navy"]),
        ("CinC PSG (RF)",       e2nl["rf_real_vs_uni"]["rho_A"],                      e2nl["rf_real_vs_uni"]["rho_B"],                   "Nonlinear saturates", P["navy"]),
        ("CinC PSG (HGB)",      e2nl["hgb_real_vs_uni"]["rho_A"],                     e2nl["hgb_real_vs_uni"]["rho_B"],                  "Nonlinear saturates", P["navy"]),
        ("CinC No-Flow (Ridge)",eb["No-Airflow (CHEST+ECG+SaO2)"]["fixed_all_test_rho"], eb["No-Airflow (CHEST+ECG+SaO2)"]["routed_test_rho"], "Retain Cpl (val +0.032)", P["amber"]),
    ]
    pbb = PlotBox(854, 54, 408, 108, (0.71, 0.94), (-0.5, 5.5))
    S.append(draw_axes_grid(
        pbb,
        xticks=[0.72, 0.76, 0.80, 0.84, 0.88, 0.92],
        yticks=list(range(6)),
        ytick_labels=[r[0] for r in rows_b],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="Full-Night AHI Spearman ρ",
        xlabel_dy=19,
        tick_fs=7.6,
        label_fs=7.9,
    ))
    # Legend top-right
    S.append(f'<circle cx="1116" cy="48" r="3.4" fill="#FFFFFF" stroke="{P["slate"]}" stroke-width="1.5"/>')
    S.append(f'<text x="1123" y="50.8" fill="{P["ink_soft"]}" font-size="7.3" font-weight="600">Fixed All (Uni+Cpl)</text>')
    S.append(f'<rect x="1216" y="45" width="6.2" height="6.2" transform="rotate(45 1219.1 48.1)" fill="{P["teal"]}"/>')
    S.append(f'<text x="1227" y="50.8" fill="{P["ink_soft"]}" font-size="7.3" font-weight="600">Val-Routed</text>')

    for i, (_, fv, rv, badge, col) in enumerate(rows_b):
        py = pbb.sy_inv(i)
        xf, xr = pbb.sx(fv), pbb.sx(rv)
        S.append(f'<line x1="{xf:.1f}" y1="{py:.1f}" x2="{xr:.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>')
        S.append(f'<circle cx="{xf:.1f}" cy="{py:.1f}" r="3.7" fill="#FFFFFF" stroke="{P["slate"]}" stroke-width="1.4"/>')
        S.append(f'<rect x="{xr - 3.6:.1f}" y="{py - 3.6:.1f}" width="7.2" height="7.2" transform="rotate(45 {xr:.1f} {py:.1f})" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
        if abs(rv - fv) >= 0.008:
            S.append(f'<text x="{min(xf, xr) - 6:.1f}" y="{py + 2.7:.1f}" text-anchor="end" fill="{P["muted"]}" font-size="7.1" font-weight="600">{fv:.3f}</text>')
            S.append(f'<text x="{max(xf, xr) + 6:.1f}" y="{py + 2.7:.1f}" text-anchor="start" fill="{col}" font-size="7.4" font-weight="800">{rv:.3f}</text>')
        else:
            S.append(f'<text x="{max(xf, xr) + 6:.1f}" y="{py + 2.7:.1f}" text-anchor="start" fill="{col}" font-size="7.4" font-weight="800">{rv:.3f}</text>')
        # Right-hand policy pill
        pbg = P["tint_teal"] if col == P["teal"] else (P["tint_amber"] if col == P["amber"] else P["tint_navy"])
        S.append(el_pill(1272, py - 7.5, 148, 15.0, badge, pbg, col, col, 0.5, fs=6.9, rx=4.5))

    # Integrated Subtype Axis Highlight Strip at bottom of Panel B (y=192..220)
    S.append(f'<rect x="738" y="191" width="682" height="29" rx="6.5" fill="{P["tint_plum"]}" stroke="{P["plum"]}" stroke-opacity="0.45" stroke-width="0.8"/>')
    S.append(f'<text x="748" y="209" fill="{P["plum"]}" font-size="8.1" font-weight="800">Subtype (Obs vs. Cent):</text>')
    # Airflow vs Chest Effort gradient bar comparison
    af_v, ch_v = sub["Airflow"], sub["Chest_effort"]
    S.append(f'<text x="874" y="203" fill="{P["muted"]}" font-size="7.1" font-weight="700">Airflow</text>')
    S.append(f'<rect x="912" y="196.5" width="130" height="7" rx="3.5" fill="#FFFFFF"/>')
    S.append(f'<rect x="912" y="196.5" width="{130 * af_v:.1f}" height="7" rx="3.5" fill="{P["slate"]}"/>')
    S.append(f'<text x="1047" y="203" fill="{P["slate"]}" font-size="7.4" font-weight="800">{af_v:.3f}</text>')

    S.append(f'<text x="874" y="215" fill="{P["plum"]}" font-size="7.1" font-weight="800">Chest</text>')
    S.append(f'<rect x="912" y="208.5" width="130" height="7" rx="3.5" fill="#FFFFFF"/>')
    S.append(f'<rect x="912" y="208.5" width="{130 * ch_v:.1f}" height="7" rx="3.5" fill="url(#bar-plum)"/>')
    S.append(f'<text x="1047" y="215" fill="{P["plum"]}" font-size="7.5" font-weight="800">{ch_v:.3f}</text>')
    S.append(el_pill(1100, 196.5, 162, 18, "Chest Effort Dominates (+0.253 AUROC)", "#FFFFFF", P["plum"], P["plum"], 0.8, fs=7.3, rx=5))
    S.append(f'<text x="1410" y="209" text-anchor="end" fill="{P["muted"]}" font-size="7.0" font-style="italic">Opposite to cross-site screening</text>')

    # =========================================================================
    # PANEL C (Bottom-Left, x=8..714, y=238..458): ISRUC Shift Distribution + 100-Fold LOSO
    # =========================================================================
    S.append(el_card(8, 238, 706, 220, rx=9))
    S.append(el_panel_header(20, 248, "C", "Domain-Shift Regime Reversal: ISRUC-Sleep (n = 100) 100-Fold LOSO", "Left: zero-shot subject IQR & p10 floor under −13.6 pt EEG drop · Right: paired 100-fold LOSO Δ Acc", P["coral"]))

    # Left Sub-panel C1: Subject-level IQR & p10 floor across all 6 ISRUC arms
    zs = isruc["zero_shot_arms"]
    zs_order = [
        ("CAF (Gate)",       "CAF Gate",  P["slate"]),
        ("EEG + Resp",       "EEG+Resp",  P["teal"]),
        ("EEG (C4)",         "EEG (C4)",  P["navy"]),
        ("EEG + ECG + Resp", "Tri-Modal", P["coral_soft"]),
        ("Phase-Shuf.",      "Phase-Shuf",P["plum"]),
        ("EEG + ECG",        "EEG+ECG",   P["coral"]),
    ]
    pbc1 = PlotBox(84, 286, 224, 134, (42, 81), (-1.05, 5.55))
    S.append(draw_axes_grid(
        pbc1,
        xticks=[45, 55, 65, 75],
        yticks=list(range(6)),
        ytick_labels=[z[1] for z in zs_order],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="ISRUC Zero-Shot Subject Acc (%)",
        xlabel_dy=23,
        tick_fs=7.6,
        label_fs=8.0,
    ))
    # Reference CinC EEG(C4) line (77.6%) + red shift arrow in dedicated top headroom
    S.append(f'<line x1="{pbc1.sx(77.62):.1f}" y1="{pbc1.y0:.1f}" x2="{pbc1.sx(77.62):.1f}" y2="{pbc1.y1:.1f}" stroke="{P["coral"]}" stroke-width="1.2" stroke-dasharray="3,2"/>')
    S.append(f'<text x="{pbc1.sx(77.62) - 4:.1f}" y="{pbc1.y0 + 10.5:.1f}" text-anchor="end" fill="{P["coral"]}" font-size="6.9" font-weight="800">CinC 77.6% (−13.6 pt drop)</text>')
    S.append(f'<text x="328" y="{pbc1.y0 + 10.5:.1f}" text-anchor="middle" fill="{P["muted"]}" font-size="6.9" font-weight="800">Mean</text>')

    for i, (key, _, col) in enumerate(zs_order):
        d = zs[key]
        py = pbc1.sy_inv(i)
        p10 = d["subj_p10_floor"]
        q25, q75 = d["subj_iqr"]
        mu = d["acc_mean"]
        # p10 whisker tail
        S.append(f'<line x1="{pbc1.sx(p10):.1f}" y1="{py:.1f}" x2="{pbc1.sx(q25):.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="1.2" stroke-dasharray="2,1.5"/>')
        S.append(f'<line x1="{pbc1.sx(p10):.1f}" y1="{py - 3.5:.1f}" x2="{pbc1.sx(p10):.1f}" y2="{py + 3.5:.1f}" stroke="{col}" stroke-width="1.2"/>')
        # IQR box
        S.append(f'<rect x="{pbc1.sx(q25):.1f}" y="{py - 5.2:.1f}" width="{pbc1.sx(q75) - pbc1.sx(q25):.1f}" height="10.4" rx="3" fill="{col}" fill-opacity="0.22" stroke="{col}" stroke-width="1.05"/>')
        # Mean dot
        S.append(f'<circle cx="{pbc1.sx(mu):.1f}" cy="{py:.1f}" r="3.6" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
        # Clean aligned Mean column right of plot box (zero collision with CinC 77.6% line!)
        S.append(f'<text x="313" y="{py + 2.7:.1f}" fill="{col}" font-size="7.1" font-weight="800">{mu:.1f}%</text>')
    S.append(f'<text x="196" y="282" text-anchor="middle" fill="{P["muted"]}" font-size="6.9">Bar = IQR [p25–p75] · Tail = p10 floor · Dot = Mean</text>')

    # Right Sub-panel C2: Paired 100-Fold Exact LOSO Forest
    pairs_c = [
        ("Resp vs EEG",  "Resp_vs_EEG",      P["teal"],  "***"),
        ("CAF vs Base",  "CAF_vs_Baseline",  P["slate"], "BF₀₁ 8.2"),
        ("Tri vs EEG",   "Tri_vs_EEG",       P["coral_soft"], "**"),
        ("ECG vs EEG",   "ECG_vs_EEG",       P["coral"], "***"),
        ("Shuf vs Base", "Shuf_vs_Baseline", P["plum"],  "***"),
    ]
    pbc2 = PlotBox(434, 286, 266, 134, (-5.8, 3.8), (-0.95, 4.55))
    S.append(draw_axes_grid(
        pbc2,
        xticks=[-4, -2, 0, 2],
        yticks=list(range(5)),
        ytick_labels=[p[0] for p in pairs_c],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="Paired Δ Acc (pts; 90% CI + 100-LOSO)",
        xlabel_dy=23,
        tick_fs=7.6,
        label_fs=8.0,
    ))
    # ±0.5 SESOI equivalence band with clean white pill backdrop behind label
    S.append(f'<rect x="{pbc2.sx(-0.5):.1f}" y="{pbc2.y0:.1f}" width="{pbc2.sx(0.5) - pbc2.sx(-0.5):.1f}" height="{pbc2.h:.1f}" fill="{P["tint_slate"]}" stroke="{P["border"]}" stroke-width="0.6"/>')
    S.append(f'<line x1="{pbc2.sx(0):.1f}" y1="{pbc2.y0 + 14:.1f}" x2="{pbc2.sx(0):.1f}" y2="{pbc2.y1:.1f}" stroke="{P["ink"]}" stroke-width="0.95" stroke-dasharray="3,2"/>')
    S.append(el_pill(pbc2.sx(0) - 24, pbc2.y0 + 2, 48, 12.5, "±0.5 SESOI", "#FFFFFF", P["muted"], P["border"], 0.5, fs=6.5, rx=3.5))

    for i, (_, key, col, tag) in enumerate(pairs_c):
        d = isruc["paired_and_loso"][key]
        py = pbc2.sy_inv(i)
        mu = d["mean"]
        lo90, hi90 = d["ci90"]
        lmin, lmax = d["loso_delta"]["loso_min"], d["loso_delta"]["loso_max"]
        S.append(f'<line x1="{pbc2.sx(lo90):.1f}" y1="{py:.1f}" x2="{pbc2.sx(hi90):.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="1.8" opacity="0.45"/>')
        S.append(f'<line x1="{pbc2.sx(lmin):.1f}" y1="{py:.1f}" x2="{pbc2.sx(lmax):.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="5.2" stroke-linecap="round"/>')
        S.append(f'<circle cx="{pbc2.sx(mu):.1f}" cy="{py:.1f}" r="3.9" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>')
        mu_s = f"{mu:+.2f}".replace("-", "−")
        if mu >= 0:
            sp = " " if tag.startswith("BF") else ""
            S.append(f'<text x="{pbc2.sx(hi90) + 5:.1f}" y="{py + 2.8:.1f}" text-anchor="start" fill="{col}" font-size="7.3" font-weight="800">{mu_s}{sp}{tag}</text>')
        else:
            S.append(f'<text x="{pbc2.sx(lo90) - 4.5:.1f}" y="{py + 2.8:.1f}" text-anchor="end" fill="{col}" font-size="7.3" font-weight="800">{mu_s}{tag}</text>')

    # =========================================================================
    # PANEL D (Bottom-Right, x=724..1432, y=238..458): UCDDB 25-Fold LOSO + AHI Heatmap
    # =========================================================================
    S.append(el_card(724, 238, 708, 220, rx=9))
    S.append(el_panel_header(736, 248, "D", "UCDDB (n = 25) Exact 25-Fold LOSO & Clinical AHI Cutoffs", "Jackknife [min, max] stability across all 25 folds + clinical severity AUROC tiles (≥5 / ≥15 / ≥30)", P["plum"]))

    cut = ucd["e3_ahi_cutoff_sensitivity"]
    forest_d = [
        ("1 Hz Uni+DFA",    ucd["e2_1hz_loso"]["uni_dfa_rho"],             P["navy"],  "25/25 ✓", True,  None),
        ("128 Hz EEG+Resp", ucd["e3_128hz_loso"]["ev_eeg-resp"]["ahi_rho"],P["teal"],  "25/25 ✓", True,  "ev_eeg-resp"),
        ("128 Hz EEG+ECG",  ucd["e3_128hz_loso"]["ev_eeg-ecg"]["ahi_rho"], P["teal"],  "25/25 ✓", True,  "ev_eeg-ecg"),
        ("128 Hz EEG (C4)", ucd["e3_128hz_loso"]["ev_eeg_c4"]["ahi_rho"],  P["blue"],  "25/25 ✓", True,  "ev_eeg_c4"),
        ("1 Hz Cpl Only",   ucd["e2_1hz_loso"]["coupling_real_only_rho"],  P["plum"],  "25/25 ✓", True,  None),
        ("128 Hz Chest",    ucd["e3_128hz_loso"]["ev_chest"]["ahi_rho"],   P["coral"], "6/25 ✗",  False, "ev_chest"),
        ("1 Hz ΔCpl",       ucd["e2_1hz_loso"]["delta_cpl_over_uni"],      P["coral"], "25/25<0", False, None),
    ]
    pbd = PlotBox(838, 286, 314, 134, (-0.12, 1.06), (-0.5, 6.5))
    S.append(draw_axes_grid(
        pbd,
        xticks=[0.0, 0.25, 0.50, 0.75, 1.00],
        yticks=list(range(7)),
        ytick_labels=[f[0] for f in forest_d],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="25-Fold LOSO Spearman ρ [Min, Max]",
        xlabel_dy=23,
        tick_fs=7.6,
        label_fs=8.0,
    ))
    S.append(f'<line x1="{pbd.sx(0):.1f}" y1="{pbd.y0:.1f}" x2="{pbd.sx(0):.1f}" y2="{pbd.y1:.1f}" stroke="{P["ink"]}" stroke-width="0.95" stroke-dasharray="3,2"/>')

    # Column headers for fold badge + clinical cutoff heatmap
    S.append(f'<text x="1200" y="280" text-anchor="middle" fill="{P["muted"]}" font-size="7.3" font-weight="800">LOSO Folds</text>')
    S.append(f'<text x="1334" y="271" text-anchor="middle" fill="{P["navy"]}" font-size="7.6" font-weight="800">Clinical AHI Cutoff AUROC</text>')
    for ci, clbl in enumerate(["AHI ≥ 5", "AHI ≥ 15", "AHI ≥ 30"]):
        S.append(f'<text x="{1274 + ci * 56:.1f}" y="282" text-anchor="middle" fill="{P["muted"]}" font-size="7.1" font-weight="700">{clbl}</text>')

    for i, (_, d, col, badge, is_good, cut_key) in enumerate(forest_d):
        py = pbd.sy_inv(i)
        est, lo, hi = d["full_est"], d["loso_min"], d["loso_max"]
        S.append(f'<line x1="{pbd.sx(lo):.1f}" y1="{py:.1f}" x2="{pbd.sx(hi):.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="5.0" stroke-linecap="round"/>')
        S.append(f'<circle cx="{pbd.sx(est):.1f}" cy="{py:.1f}" r="3.8" fill="{col}" stroke="#FFFFFF" stroke-width="1.0"/>')
        est_s = f"{est:+.2f}".replace("-", "−")
        lbl_x = max(pbd.sx(hi) + 5.5, pbd.sx(0) + 5.5) if est < 0 else pbd.sx(hi) + 5.5
        S.append(f'<text x="{lbl_x:.1f}" y="{py + 2.8:.1f}" text-anchor="start" fill="{col}" font-size="7.3" font-weight="800">{est_s}</text>')
        # Fold ratio badge
        bbg = P["tint_teal"] if is_good else P["tint_coral"]
        btc = P["teal"] if is_good else P["coral"]
        S.append(el_pill(1171, py - 7.0, 58, 14.0, badge, bbg, btc, btc, 0.55, fs=6.9, rx=4.5))
        # Clinical cutoff heatmap cells
        if cut_key is not None:
            vals_cut = [cut[cut_key]["auroc_ge5"], cut[cut_key]["auroc_ge15"], cut[cut_key]["auroc_ge30"]]
            for ci, vc in enumerate(vals_cut):
                norm = np.clip((vc - 0.48) / 0.52, 0.0, 1.0)
                fc = cmap_hex("YlGnBu", 0.14 + 0.74 * norm)
                tc = "#FFFFFF" if norm > 0.58 else P["ink"]
                S.append(el_pill(1250 + ci * 56, py - 7.5, 48, 15.0, f"{vc:.3f}", fc, tc, P["border"], 0.45, fs=7.2, rx=3.5))
        else:
            S.append(f'<line x1="1256" y1="{py:.1f}" x2="1408" y2="{py:.1f}" stroke="{P["light_border"]}" stroke-width="0.9" stroke-dasharray="2,3"/>')

    # Bottom verification footer inside Panel D right side (Event-Locked 25/25 LOSO!)
    S.append(f'<rect x="1248" y="426" width="172" height="21" rx="5" fill="{P["tint_teal"]}" stroke="{P["teal"]}" stroke-width="0.65"/>')
    S.append(f'<text x="1334" y="439.5" text-anchor="middle" fill="{P["teal"]}" font-size="6.9" font-weight="800">Event-Locked LOSO: α<tspan dy="1.8" font-size="5.3">pre</tspan><tspan dy="-1.8"> &amp; Lag 25/25 ✓</tspan></text>')

    export_vector_figure("\n".join(S), 14.4, 4.65, OUT, "fig3_routing_and_loso")


# =============================================================================
# FIGURE 4: 2x3 NEUROPHYSIOLOGY STUDIO MASTERPIECE WITH SCALP TOPOMAPS (1440 x 595)
# =============================================================================
def build_fig4() -> None:
    wp5 = _load("fw_event_locked_strict_audit.json")
    tr = _load("fw_event_trial_ordering.json")
    cinc = wp5["cinc"]
    ucd = wp5["ucddb"]
    c10 = tr["cinc"]["delta_10_40"]
    u10 = tr["ucddb"]["delta_10_40"]

    S: list[str] = []

    # =========================================================================
    # PANEL A (Top-Left, x=8..476, y=8..294): Empirical C4 Curves + Artifact Reduction Inset
    # =========================================================================
    S.append(el_card(8, 8, 468, 286, rx=9))
    S.append(el_panel_header(20, 18, "A", "Empirical C4 Peri-Termination Envelopes (N = 189)", "Raw vs. OLS+Clean50% slow-wave (δ) and α dynamics + Clean50% artifact reduction", P["navy"]))

    cp = cinc["curves_plot"]
    t_all = np.asarray(cp["times_s"])
    mk = (t_all >= -24) & (t_all <= 24)
    tt = t_all[mk]
    yd_raw = np.asarray(cp["raw_all_delta_mean"])[mk]
    yd_cln = np.asarray(cp["ols_clean50_delta_mean"])[mk]
    ya_raw = np.asarray(cp["raw_all_alpha_mean"])[mk]
    ya_cln = np.asarray(cp["ols_clean50_alpha_mean"])[mk]

    pba = PlotBox(58, 60, 402, 194, (-24, 24), (-1.10, 2.75))
    S.append(draw_axes_grid(
        pba,
        xticks=[-20, -10, 0, 10, 20],
        yticks=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        grid_x=True,
        grid_y=True,
        xlabel="Time Relative to Event Offset (s)",
        ylabel="Band Power vs. Baseline (dB)",
        xlabel_dy=24,
        ylabel_dx=35,
        tick_fs=7.8,
        label_fs=8.3,
    ))
    # Pre-offset alpha suppression shaded corridor
    S.append(f'<rect x="{pba.sx(-20):.1f}" y="{pba.y0:.1f}" width="{pba.sx(-4) - pba.sx(-20):.1f}" height="{pba.h:.1f}" fill="{P["tint_coral"]}" fill-opacity="0.45"/>')
    S.append(f'<line x1="{pba.x0:.1f}" y1="{pba.sy(0):.1f}" x2="{pba.x1:.1f}" y2="{pba.sy(0):.1f}" stroke="{P["muted"]}" stroke-width="0.85" stroke-dasharray="2.5,2"/>')
    S.append(f'<line x1="{pba.sx(0):.1f}" y1="{pba.y0:.1f}" x2="{pba.sx(0):.1f}" y2="{pba.y1:.1f}" stroke="{P["ink"]}" stroke-width="1.15" stroke-dasharray="3.5,2.5"/>')

    xs_a = [pba.sx(v) for v in tt]
    # Translucent area fills under OLS+Clean50% curves
    S.append(f'<path d="{area_under_path(xs_a, [pba.sy(v) for v in yd_cln], pba.sy(0), smooth=False)}" fill="url(#area-navy)"/>')
    S.append(f'<path d="{area_under_path(xs_a, [pba.sy(v) for v in ya_cln], pba.sy(0), smooth=False)}" fill="url(#area-coral)"/>')
    # Raw dashed curves
    S.append(f'<path d="{polyline_path(xs_a, [pba.sy(v) for v in yd_raw])}" fill="none" stroke="{P["navy"]}" stroke-width="1.25" stroke-opacity="0.52" stroke-dasharray="3.5,2.5"/>')
    S.append(f'<path d="{polyline_path(xs_a, [pba.sy(v) for v in ya_raw])}" fill="none" stroke="{P["coral"]}" stroke-width="1.25" stroke-opacity="0.52" stroke-dasharray="3.5,2.5"/>')
    # OLS+Clean50% solid hero curves
    S.append(f'<path d="{polyline_path(xs_a, [pba.sy(v) for v in yd_cln])}" fill="none" stroke="{P["navy"]}" stroke-width="2.25"/>')
    S.append(f'<path d="{polyline_path(xs_a, [pba.sy(v) for v in ya_cln])}" fill="none" stroke="{P["coral"]}" stroke-width="2.25"/>')

    # Peak markers & lag caliper
    id_p = int(np.argmax(yd_cln))
    ia_p = int(np.argmax(ya_cln))
    S.append(f'<circle cx="{xs_a[id_p]:.1f}" cy="{pba.sy(yd_cln[id_p]):.1f}" r="4.2" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="1.1"/>')
    S.append(f'<rect x="{xs_a[ia_p] - 3.6:.1f}" y="{pba.sy(ya_cln[ia_p]) - 3.6:.1f}" width="7.2" height="7.2" transform="rotate(45 {xs_a[ia_p]:.1f} {pba.sy(ya_cln[ia_p]):.1f})" fill="{P["coral"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
    c_ap = cinc["c4_controls"]["ols_all"]["alpha_pre_db"]
    c_lg = cinc["c4_controls"]["ols_clean50"]["lag_s"]["mean"]
    S.append(el_pill(64, 118, 138, 21, f"Pre-offset α: {c_ap['mean']:+.2f} dB (p < 10⁻¹⁰)".replace("-", "−"), "#FFFFFF", P["coral"], P["coral"], 0.75, fs=6.9, rx=5))
    S.append(el_bezier_arrow(133, 140, pba.sx(-9.5), pba.sy(-0.42), P["coral"], "arr-coral", sw=1.15))
    # Horizontal peak-to-peak lag caliper between δ peak and α peak
    y_cal = pba.sy(max(yd_cln[id_p], ya_cln[ia_p])) - 10
    S.append(f'<path d="M {xs_a[id_p]:.1f} {y_cal + 5:.1f} L {xs_a[id_p]:.1f} {y_cal:.1f} L {xs_a[ia_p]:.1f} {y_cal:.1f} L {xs_a[ia_p]:.1f} {y_cal + 5:.1f}" fill="none" stroke="{P["navy"]}" stroke-width="1.15"/>')
    S.append(el_pill(310, 162, 140, 22, f"OLS+Clean50 lag: {c_lg:+.2f} s", P["tint_navy"], P["navy"], P["navy"], 0.75, fs=7.4, rx=5))
    S.append(el_bezier_arrow(308, 173, xs_a[id_p] + 10, pba.sy(yd_cln[id_p]) + 8, P["navy"], "arr-navy", sw=1.1))

    # Compact Legend top-left inside Panel A
    S.append(f'<line x1="66" y1="70" x2="82" y2="70" stroke="{P["navy"]}" stroke-width="2.1"/>')
    S.append(f'<text x="86" y="73" fill="{P["navy"]}" font-size="7.2" font-weight="700">δ OLS+Clean50</text>')
    S.append(f'<line x1="66" y1="83" x2="82" y2="83" stroke="{P["coral"]}" stroke-width="2.1"/>')
    S.append(f'<text x="86" y="86" fill="{P["coral"]}" font-size="7.2" font-weight="700">α OLS+Clean50</text>')
    S.append(f'<line x1="66" y1="96" x2="82" y2="96" stroke="{P["slate"]}" stroke-width="1.3" stroke-dasharray="3,2"/>')
    S.append(f'<text x="86" y="99" fill="{P["muted"]}" font-size="7.0" font-weight="600">Dashed: Raw All</text>')

    # Embedded Top-Right Mini-Inset: Clean50% Artifact Power Reduction (dB)
    ar = cinc["artifact_reduction_db"]
    S.append(f'<rect x="304" y="64" width="152" height="84" rx="6" fill="#FFFFFF" fill-opacity="0.95" stroke="{P["border"]}" stroke-width="0.8" filter="url(#shadow-sm)"/>')
    S.append(f'<text x="380" y="76.5" text-anchor="middle" fill="{P["ink"]}" font-size="7.3" font-weight="800">Clean50% Artifact Drop (dB)</text>')
    art_rows = [
        ("EOG δ",  ar["eog_delta_all"]["mean"], ar["eog_delta_clean50"]["mean"], P["plum"]),
        ("EMG HF", ar["emg_hf_all"]["mean"],    ar["emg_hf_clean50"]["mean"],    P["amber"]),
        ("Sub-δ",  ar["subdelta_all"]["mean"],  ar["subdelta_clean50"]["mean"],  P["coral"]),
    ]
    for ai, (albl, v_all, v_cln, acol) in enumerate(art_rows):
        ay = 92 + ai * 18
        S.append(f'<text x="310" y="{ay + 2}" fill="{P["ink_soft"]}" font-size="6.9" font-weight="700">{albl}</text>')
        w_sc = 56.0 / 2.7
        S.append(f'<rect x="348" y="{ay - 6}" width="{v_all * w_sc:.1f}" height="4.8" rx="2" fill="{acol}" fill-opacity="0.35"/>')
        S.append(f'<rect x="348" y="{ay - 0.5}" width="{v_cln * w_sc:.1f}" height="4.8" rx="2" fill="{acol}"/>')
        S.append(f'<text x="451" y="{ay + 2}" text-anchor="end" fill="{acol}" font-size="6.7" font-weight="800">{v_all:.1f}→{v_cln:.1f}</text>')

    # =========================================================================
    # PANEL B (Top-Mid, x=486..954, y=8..294): 6-Stage Cutoff & Rejection Ladder
    # =========================================================================
    S.append(el_card(486, 8, 468, 286, rx=9))
    S.append(el_panel_header(498, 18, "B", "Artifact Rejection & Low-Frequency Cutoff Sweep", "Sub-δ drift (NS) vs. true slow waves across CinC (N=189) and UCDDB (N=25)", P["teal"]))

    specs_b = [
        ("0.1–0.45\nDrift",   cinc["lowfreq_sweep"]["sub_01_045"]["lag_s"],  ucd["lowfreq_sweep"]["sub_01_045"]["lag_s"]),
        ("0.5–4.0\nRaw All",  cinc["c4_controls"]["raw_all"]["lag_s"],       ucd["c4_controls"]["raw_all"]["lag_s"]),
        ("0.5–4.0\nOLS All",  cinc["c4_controls"]["ols_all"]["lag_s"],       ucd["c4_controls"]["ols_all"]["lag_s"]),
        ("0.5–4.0\nClean50",  cinc["c4_controls"]["ols_clean50"]["lag_s"],   ucd["c4_controls"]["ols_clean50"]["lag_s"]),
        ("1.0–4.0\n>Resp",    cinc["lowfreq_sweep"]["delta_10_40"]["lag_s"], ucd["lowfreq_sweep"]["delta_10_40"]["lag_s"]),
        ("1.5–4.0\nCore SW",  cinc["lowfreq_sweep"]["delta_15_40"]["lag_s"], ucd["lowfreq_sweep"]["delta_15_40"]["lag_s"]),
    ]
    pbb = PlotBox(538, 60, 404, 190, (-0.55, 5.55), (-5.5, 9.2))
    S.append(draw_axes_grid(
        pbb,
        xticks=list(range(6)),
        xtick_labels=[s[0] for s in specs_b],
        yticks=[-4, -2, 0, 2, 4, 6, 8],
        grid_x=False,
        grid_y=True,
        ylabel="Peak Lag tα − tband (s, 95% CI)",
        ylabel_dx=34,
        tick_fs=7.5,
        label_fs=8.2,
    ))
    # Shaded drift null zone
    S.append(f'<rect x="{pbb.sx(-0.48):.1f}" y="{pbb.y0:.1f}" width="{pbb.sx(0.48) - pbb.sx(-0.48):.1f}" height="{pbb.h:.1f}" fill="{P["tint_coral"]}" fill-opacity="0.42"/>')
    S.append(f'<text x="{pbb.sx(0):.1f}" y="{pbb.sy(4.6):.1f}" text-anchor="middle" fill="{P["coral"]}" font-size="7.1" font-weight="800">Drift Null</text>')
    S.append(f'<text x="{pbb.sx(0):.1f}" y="{pbb.sy(3.7):.1f}" text-anchor="middle" fill="{P["coral"]}" font-size="6.9" font-weight="700">(NS)</text>')
    S.append(f'<line x1="{pbb.x0:.1f}" y1="{pbb.sy(0):.1f}" x2="{pbb.x1:.1f}" y2="{pbb.sy(0):.1f}" stroke="{P["ink"]}" stroke-width="0.95" stroke-dasharray="3,2"/>')

    # Legend top-left
    S.append(f'<circle cx="552" cy="70" r="3.8" fill="{P["navy"]}"/>')
    S.append(f'<text x="560" y="73" fill="{P["navy"]}" font-size="7.5" font-weight="800">CinC (N = 189)</text>')
    S.append(f'<rect x="642" y="66.5" width="7" height="7" rx="1.2" fill="{P["teal"]}"/>')
    S.append(f'<text x="653" y="73" fill="{P["teal"]}" font-size="7.5" font-weight="800">UCDDB (N = 25)</text>')

    # Smooth progression trend curves (connecting idx 1..5 true slow-wave progression)
    c_xs = [pbb.sx(i - 0.14) for i in range(6)]
    c_ys = [pbb.sy(specs_b[i][1]["mean"]) for i in range(6)]
    u_xs = [pbb.sx(i + 0.14) for i in range(6)]
    u_ys = [pbb.sy(specs_b[i][2]["mean"]) for i in range(6)]
    S.append(f'<path d="{polyline_path(c_xs[1:], c_ys[1:])}" fill="none" stroke="{P["navy"]}" stroke-width="1.6" stroke-opacity="0.45"/>')
    S.append(f'<path d="{polyline_path(u_xs[1:], u_ys[1:])}" fill="none" stroke="{P["teal"]}" stroke-width="1.6" stroke-opacity="0.45"/>')

    for i, (_, cd, ud) in enumerate(specs_b):
        cm, clo, chi = cd["mean"], cd["ci95"][0], cd["ci95"][1]
        um, ulo, uhi = ud["mean"], ud["ci95"][0], ud["ci95"][1]
        xc, xu = pbb.sx(i - 0.14), pbb.sx(i + 0.14)
        # Whiskers
        S.append(f'<line x1="{xc:.1f}" y1="{pbb.sy(chi):.1f}" x2="{xc:.1f}" y2="{pbb.sy(clo):.1f}" stroke="{P["navy"]}" stroke-width="1.5"/>')
        S.append(f'<line x1="{xc - 3:.1f}" y1="{pbb.sy(chi):.1f}" x2="{xc + 3:.1f}" y2="{pbb.sy(chi):.1f}" stroke="{P["navy"]}" stroke-width="1.2"/>')
        S.append(f'<line x1="{xc - 3:.1f}" y1="{pbb.sy(clo):.1f}" x2="{xc + 3:.1f}" y2="{pbb.sy(clo):.1f}" stroke="{P["navy"]}" stroke-width="1.2"/>')
        S.append(f'<circle cx="{xc:.1f}" cy="{pbb.sy(cm):.1f}" r="4.3" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="1.0"/>')

        S.append(f'<line x1="{xu:.1f}" y1="{pbb.sy(uhi):.1f}" x2="{xu:.1f}" y2="{pbb.sy(ulo):.1f}" stroke="{P["teal"]}" stroke-width="1.5"/>')
        S.append(f'<line x1="{xu - 3:.1f}" y1="{pbb.sy(uhi):.1f}" x2="{xu + 3:.1f}" y2="{pbb.sy(uhi):.1f}" stroke="{P["teal"]}" stroke-width="1.2"/>')
        S.append(f'<line x1="{xu - 3:.1f}" y1="{pbb.sy(ulo):.1f}" x2="{xu + 3:.1f}" y2="{pbb.sy(ulo):.1f}" stroke="{P["teal"]}" stroke-width="1.2"/>')
        S.append(f'<rect x="{xu - 3.8:.1f}" y="{pbb.sy(um) - 3.8:.1f}" width="7.6" height="7.6" rx="1.2" fill="{P["teal"]}" stroke="#FFFFFF" stroke-width="0.9"/>')

        # Crisp non-colliding value tags (CinC below lower CI for idx 1..5 so UCDDB trend never crosses it!)
        c_lbl = f"{cm:+.1f}".replace("-", "−") + (" NS" if i == 0 else "")
        u_lbl = f"{um:+.1f}".replace("-", "−") + (" NS" if i == 0 else "")
        if i == 0:
            S.append(f'<text x="{xc:.1f}" y="{pbb.sy(chi) - 5.5:.1f}" text-anchor="middle" fill="{P["navy"]}" font-size="6.9" font-weight="800">{c_lbl}</text>')
            S.append(f'<text x="{xu + 8:.1f}" y="{pbb.sy(um) + 2.6:.1f}" text-anchor="start" fill="{P["teal"]}" font-size="6.9" font-weight="800">{u_lbl}</text>')
        else:
            S.append(f'<text x="{xc:.1f}" y="{pbb.sy(clo) + 10.5:.1f}" text-anchor="middle" fill="{P["navy"]}" font-size="6.9" font-weight="800">{c_lbl}</text>')
            S.append(f'<text x="{xu:.1f}" y="{pbb.sy(uhi) - 5.5:.1f}" text-anchor="middle" fill="{P["teal"]}" font-size="6.9" font-weight="800">{u_lbl}</text>')

    # =========================================================================
    # PANEL C (Top-Right, x=964..1432, y=8..294): DUAL 600-DPI SCALP TOPOMAPS + 6-Region Strip
    # =========================================================================
    S.append(el_card(964, 8, 468, 286, rx=9))
    S.append(el_panel_header(976, 18, "C", "Six-Region OLS Cortical Topography (10–20 Montage)", "Thin-plate spherical-spline scalp maps of δ surge (dB) and δ → α lead (s), N = 189", P["blue"]))

    chs = ["F3", "F4", "C3", "C4", "O1", "O2"]
    delta_map = {c: cinc["topo_ols"][c]["delta_surge_db"]["mean"] for c in chs}
    lag_map = {c: cinc["topo_ols"][c]["lag_s"]["mean"] for c in chs}
    ap_map = {c: cinc["topo_ols"][c]["alpha_pre_db"]["mean"] for c in chs}

    # Left Topomap: Frontal-dominant δ surge (YlGnBu, unclipped cortical contours)
    S.append(render_scalp_topomap_svg(
        cx=1058, cy=130, radius=48, values=delta_map, cmap_name="YlGnBu",
        vmin=1.00, vmax=1.60, title="Slow-Wave δ Surge (dB)", unit="dB",
        clip_id="topo-delta", fmt="{:.2f}", show_values_on_head=False,
    ))
    # Right Topomap: Whole-scalp δ->α Lag (YlOrRd)
    S.append(render_scalp_topomap_svg(
        cx=1286, cy=130, radius=48, values=lag_map, cmap_name="YlOrRd",
        vmin=1.40, vmax=3.10, title="δ → α Peak Lead (s)", unit="s",
        clip_id="topo-lag", fmt="{:.2f}", show_values_on_head=False,
    ))

    # Statistical gradient banner pill (unified ×10⁻¹² scientific notation)
    fo = cinc["ap_and_hemisphere_tests"]["delta_surge_db"]["frontal_minus_occipital"]
    S.append(el_pill(
        984, 192, 428, 19,
        f"Frontal − Occipital δ = {fo['mean']:+.2f} dB (p = 3.4×10⁻¹²)  ·  All 6 derivations lag p ≤ 5.1×10⁻¹¹",
        P["tint_navy"], P["navy"], P["navy"], 0.65, fs=7.3, rx=5,
    ))

    # Bottom 6-Channel Quantitative Mini-Strip (y=219..283)
    S.append(f'<rect x="980" y="219" width="436" height="65" rx="6.5" fill="#F8FAFC" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<text x="989" y="236" fill="{P["muted"]}" font-size="7.1" font-weight="800">Channel</text>')
    S.append(f'<text x="989" y="252" fill="{P["navy"]}" font-size="7.1" font-weight="800">δ Surge</text>')
    S.append(f'<text x="989" y="266" fill="{P["coral"]}" font-size="7.1" font-weight="800">δ→α Lag</text>')
    S.append(f'<text x="989" y="279" fill="{P["teal"]}" font-size="6.9" font-weight="700">α Pre (dB)</text>')
    for ci, ch in enumerate(chs):
        cx_t = 1068 + ci * 61
        reg_bg = P["tint_navy"] if ch[0] == "F" else (P["tint_slate"] if ch[0] == "C" else P["tint_teal"])
        S.append(f'<rect x="{cx_t - 24}" y="224" width="48" height="15" rx="3.5" fill="{reg_bg}"/>')
        S.append(f'<text x="{cx_t}" y="234.5" text-anchor="middle" fill="{P["ink"]}" font-size="7.6" font-weight="800">{ch}</text>')
        S.append(f'<text x="{cx_t}" y="252" text-anchor="middle" fill="{P["navy"]}" font-size="7.4" font-weight="800">{delta_map[ch]:.2f} dB</text>')
        S.append(f'<text x="{cx_t}" y="266" text-anchor="middle" fill="{P["coral"]}" font-size="7.4" font-weight="800">+{lag_map[ch]:.2f} s</text>')
        S.append(f'<text x="{cx_t}" y="279" text-anchor="middle" fill="{P["teal"]}" font-size="7.0" font-weight="600">{ap_map[ch]:+.2f}</text>')

    # =========================================================================
    # PANEL D (Bottom-Left, x=8..476, y=304..590): Constant Shifts + 5-Level Jitter Inset
    # =========================================================================
    S.append(el_card(8, 304, 468, 286, rx=9))
    S.append(el_panel_header(20, 314, "D", "Offset-Shift Linearity & Multi-Level Jitter Stress Test", "Anchor shifts Δt ∈ [−5, +5] s leave lag invariant; inset tracks 5-level jitter σ = 0–5 s", P["amber"]))

    dts = [-5, -3, -2, -1, 0, 1, 2, 3, 5]
    td_s = [cinc["const_shifts"][f"{dt:+d}s"]["t_delta_s"]["mean"] for dt in dts]
    ta_s = [cinc["const_shifts"][f"{dt:+d}s"]["t_alpha_s"]["mean"] for dt in dts]
    lg_s = [cinc["const_shifts"][f"{dt:+d}s"]["lag_s"]["mean"] for dt in dts]
    u_dts = [-5, -2, 0, 2, 5]
    u_lgs = [ucd["const_shifts"][f"{dt:+d}s"]["lag_s"]["mean"] for dt in u_dts]
    cs = cinc["const_shifts_summary"]

    pbd = PlotBox(56, 356, 404, 194, (-5.5, 5.5), (-6.2, 9.6))
    S.append(draw_axes_grid(
        pbd,
        xticks=[-5, -3, -1, 0, 1, 3, 5],
        yticks=[-6, -4, -2, 0, 2, 4, 6, 8],
        grid_x=True,
        grid_y=True,
        xlabel="Applied Constant Event-Offset Shift Δt (s)",
        ylabel="Peak Latency / Lag (s)",
        xlabel_dy=24,
        ylabel_dx=34,
        tick_fs=7.7,
        label_fs=8.2,
    ))
    # Flat invariant lag band
    S.append(f'<rect x="{pbd.x0:.1f}" y="{pbd.sy(cs["lag_range_s"][1]):.1f}" width="{pbd.w:.1f}" height="{pbd.sy(cs["lag_range_s"][0]) - pbd.sy(cs["lag_range_s"][1]):.1f}" fill="{P["tint_teal"]}" fill-opacity="0.85"/>')
    S.append(f'<line x1="{pbd.x0:.1f}" y1="{pbd.sy(0):.1f}" x2="{pbd.x1:.1f}" y2="{pbd.sy(0):.1f}" stroke="{P["border"]}" stroke-width="0.9"/>')
    S.append(f'<line x1="{pbd.sx(0):.1f}" y1="{pbd.y0:.1f}" x2="{pbd.sx(0):.1f}" y2="{pbd.y1:.1f}" stroke="{P["border"]}" stroke-width="0.9"/>')

    # Curves
    S.append(f'<path d="{polyline_path([pbd.sx(x) for x in dts], [pbd.sy(y) for y in td_s])}" fill="none" stroke="{P["navy"]}" stroke-width="2.0"/>')
    S.append(f'<path d="{polyline_path([pbd.sx(x) for x in dts], [pbd.sy(y) for y in ta_s])}" fill="none" stroke="{P["coral"]}" stroke-width="2.0"/>')
    S.append(f'<path d="{polyline_path([pbd.sx(x) for x in dts], [pbd.sy(y) for y in lg_s])}" fill="none" stroke="{P["teal"]}" stroke-width="2.1" stroke-dasharray="4,2"/>')
    S.append(f'<path d="{polyline_path([pbd.sx(x) for x in u_dts], [pbd.sy(y) for y in u_lgs])}" fill="none" stroke="{P["plum"]}" stroke-width="1.6" stroke-dasharray="2.5,2"/>')
    for dt, yd, ya, yl in zip(dts, td_s, ta_s, lg_s):
        S.append(f'<circle cx="{pbd.sx(dt):.1f}" cy="{pbd.sy(yd):.1f}" r="3.4" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="0.8"/>')
        S.append(f'<rect x="{pbd.sx(dt) - 3.0:.1f}" y="{pbd.sy(ya) - 3.0:.1f}" width="6" height="6" fill="{P["coral"]}" stroke="#FFFFFF" stroke-width="0.7"/>')
        S.append(f'<polygon points="{pbd.sx(dt):.1f},{pbd.sy(yl) - 3.8:.1f} {pbd.sx(dt) - 3.5:.1f},{pbd.sy(yl) + 3.0:.1f} {pbd.sx(dt) + 3.5:.1f},{pbd.sy(yl) + 3.0:.1f}" fill="{P["teal"]}"/>')
    for dt, yl in zip(u_dts, u_lgs):
        S.append(f'<circle cx="{pbd.sx(dt):.1f}" cy="{pbd.sy(yl):.1f}" r="2.8" fill="{P["plum"]}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Legend top-right inside Panel D
    S.append(f'<rect x="278" y="362" width="176" height="60" rx="5.5" fill="#FFFFFF" fill-opacity="0.93" stroke="{P["light_border"]}" stroke-width="0.7"/>')
    leg_d = [
        (374, P["navy"],  f"tδ: slope −0.988 (R²={cs['t_delta_r2']:.3f})"),
        (387, P["coral"], "tα(Δt) linear tracking"),
        (400, P["teal"],  f"CinC Lag ∈ [{cs['lag_range_s'][0]:.2f}, {cs['lag_range_s'][1]:.2f}] s"),
        (413, P["plum"],  "UCDDB Lag ∈ [3.72, 4.16] s"),
    ]
    for ly, lcol, ltxt in leg_d:
        S.append(f'<line x1="286" y1="{ly - 2.5}" x2="298" y2="{ly - 2.5}" stroke="{lcol}" stroke-width="2.0"/>')
        S.append(f'<text x="303" y="{ly}" fill="{lcol}" font-size="6.9" font-weight="700">{esc(ltxt)}</text>')

    # Embedded Bottom-Left Real-Data Mini-Chart: 5-Level Gaussian Jitter Curve (cleanly clear of t_delta!)
    S.append(f'<rect x="64" y="470" width="174" height="75" rx="6" fill="#FFFFFF" fill-opacity="0.96" stroke="{P["amber"]}" stroke-width="0.9" filter="url(#shadow-sm)"/>')
    S.append(f'<text x="151" y="481" text-anchor="middle" fill="{P["amber"]}" font-size="7.0" font-weight="800">Gaussian Jitter Stress (σ = 0–5 s)</text>')
    pbj = PlotBox(86, 488, 144, 41, (-0.3, 5.4), (1.0, 6.4))
    S.append(draw_axes_grid(pbj, xticks=[0, 1, 2, 3, 4, 5], yticks=[2, 4, 6], grid_x=False, grid_y=True, tick_fs=6.3, label_fs=6.4))
    c_j_s = [0, 1, 2, 3, 5]
    c_j_m = [cinc["jitter"][f"{s}s"]["lag_s"]["mean"] for s in c_j_s]
    c_j_lo = [cinc["jitter"][f"{s}s"]["lag_s"]["ci95"][0] for s in c_j_s]
    c_j_hi = [cinc["jitter"][f"{s}s"]["lag_s"]["ci95"][1] for s in c_j_s]
    u_j_s = [0, 2, 5]
    u_j_m = [ucd["jitter"][f"{s}s"]["lag_s"]["mean"] for s in u_j_s]
    # Shaded CinC CI ribbon
    rib_top = [(pbj.sx(x), pbj.sy(y)) for x, y in zip(c_j_s, c_j_hi)]
    rib_bot = [(pbj.sx(x), pbj.sy(y)) for x, y in zip(c_j_s[::-1], c_j_lo[::-1])]
    S.append(f'<path d="M ' + " L ".join(f"{x:.1f} {y:.1f}" for x, y in rib_top + rib_bot) + f' Z" fill="{P["navy"]}" fill-opacity="0.16"/>')
    S.append(f'<path d="{polyline_path([pbj.sx(x) for x in c_j_s], [pbj.sy(y) for y in c_j_m])}" fill="none" stroke="{P["navy"]}" stroke-width="1.6"/>')
    S.append(f'<path d="{polyline_path([pbj.sx(x) for x in u_j_s], [pbj.sy(y) for y in u_j_m])}" fill="none" stroke="{P["teal"]}" stroke-width="1.6"/>')
    for x, y in zip(c_j_s, c_j_m):
        S.append(f'<circle cx="{pbj.sx(x):.1f}" cy="{pbj.sy(y):.1f}" r="2.3" fill="{P["navy"]}"/>')
    for x, y in zip(u_j_s, u_j_m):
        S.append(f'<rect x="{pbj.sx(x) - 2.1:.1f}" y="{pbj.sy(y) - 2.1:.1f}" width="4.2" height="4.2" fill="{P["teal"]}"/>')
    S.append(f'<text x="226" y="496" text-anchor="end" fill="{P["teal"]}" font-size="6.1" font-weight="800">UCDDB 4.5 s (p&lt;5×10⁻⁵)</text>')
    S.append(f'<text x="226" y="525" text-anchor="end" fill="{P["navy"]}" font-size="6.1" font-weight="800">CinC 3.2 s (p=3×10⁻¹⁸)</text>')

    # =========================================================================
    # PANEL E (Bottom-Mid, x=486..954, y=304..590): Single-Event P + Shuffled Null + Partial r
    # =========================================================================
    S.append(el_card(486, 304, 468, 286, rx=9))
    S.append(el_panel_header(498, 314, "E", "Single-Event Within-Trial Ordering (1.0–4.0 Hz)", "Top: P(tδ < tα) vs. within-night shuffled null (◆) · Bottom: duration-controlled partial r", P["plum"]))

    subs = ["all_events", "dual_responders", "dual_responders_clean50"]
    slbls = ["All Events", "Dual-Responders", "Clean50 Dual"]

    # Upper Plot: P(t_delta < t_alpha) bars + 95% CI + Shuffled-null diamond
    pbe1 = PlotBox(538, 356, 404, 122, (-0.58, 2.52), (42, 92))
    S.append(draw_axes_grid(
        pbe1,
        xticks=[0, 1, 2],
        xtick_labels=slbls,
        yticks=[50, 60, 70, 80, 90],
        grid_x=False,
        grid_y=True,
        ylabel="P(tδ < tα) (%)",
        ylabel_dx=34,
        tick_fs=7.7,
        label_fs=8.0,
    ))
    S.append(f'<line x1="{pbe1.x0:.1f}" y1="{pbe1.sy(50):.1f}" x2="{pbe1.x1:.1f}" y2="{pbe1.sy(50):.1f}" stroke="{P["ink"]}" stroke-width="0.95" stroke-dasharray="3,2"/>')
    S.append(el_pill(pbe1.sx(0.5) - 24, pbe1.sy(50) - 6.5, 48, 12.5, "50% chance", "#FFFFFF", P["muted"], P["border"], 0.55, fs=6.4, rx=3.5))

    # Legend top-left
    S.append(f'<rect x="546" y="362" width="9" height="8" rx="2" fill="url(#bar-navy)"/>')
    S.append(f'<text x="559" y="369" fill="{P["navy"]}" font-size="7.2" font-weight="800">CinC</text>')
    S.append(f'<rect x="594" y="362" width="9" height="8" rx="2" fill="url(#bar-teal)"/>')
    S.append(f'<text x="607" y="369" fill="{P["teal"]}" font-size="7.2" font-weight="800">UCDDB</text>')
    S.append(f'<rect x="652" y="363" width="6" height="6" transform="rotate(45 655 366)" fill="#FFFFFF" stroke="{P["coral"]}" stroke-width="1.3"/>')
    S.append(f'<text x="663" y="369" fill="{P["coral"]}" font-size="7.2" font-weight="700">Within-Night Shuffled Null</text>')

    bw_e = 36.0
    for i, s in enumerate(subs):
        cx = pbe1.sx(i)
        for off, obj, fill_g, col in [(-bw_e / 2 - 3, c10[s], "url(#bar-navy)", P["navy"]), (bw_e / 2 + 3, u10[s], "url(#bar-teal)", P["teal"])]:
            val = obj["frac_delta_lt_alpha_notie"]["mean"] * 100.0
            lo = obj["frac_delta_lt_alpha_notie"]["ci95"][0] * 100.0
            hi = obj["frac_delta_lt_alpha_notie"]["ci95"][1] * 100.0
            shuf = (obj["frac_delta_lt_alpha_notie"]["mean"] - obj["frac_notie_minus_shuffled"]["mean"]) * 100.0
            bx = cx + off - bw_e / 2
            by = pbe1.sy(val)
            S.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_e}" height="{pbe1.y1 - by:.1f}" rx="4" fill="{fill_g}"/>')
            # CI whisker
            mx = cx + off
            S.append(f'<line x1="{mx:.1f}" y1="{pbe1.sy(hi):.1f}" x2="{mx:.1f}" y2="{pbe1.sy(lo):.1f}" stroke="{P["ink"]}" stroke-width="1.2"/>')
            S.append(f'<line x1="{mx - 3:.1f}" y1="{pbe1.sy(hi):.1f}" x2="{mx + 3:.1f}" y2="{pbe1.sy(hi):.1f}" stroke="{P["ink"]}" stroke-width="1.1"/>')
            S.append(f'<line x1="{mx - 3:.1f}" y1="{pbe1.sy(lo):.1f}" x2="{mx + 3:.1f}" y2="{pbe1.sy(lo):.1f}" stroke="{P["ink"]}" stroke-width="1.1"/>')
            # Shuffled-null diamond overlaid on bar!
            sy_sh = pbe1.sy(shuf)
            S.append(f'<rect x="{mx - 3.6:.1f}" y="{sy_sh - 3.6:.1f}" width="7.2" height="7.2" transform="rotate(45 {mx:.1f} {sy_sh:.1f})" fill="#FFFFFF" stroke="{P["coral"]}" stroke-width="1.35"/>')
            S.append(f'<text x="{mx:.1f}" y="{pbe1.sy(hi) - 4.5:.1f}" text-anchor="middle" fill="{col}" font-size="7.3" font-weight="800">{val:.1f}%</text>')

    # Lower Strip inside Panel E: Duration-Controlled Partial Spearman r(t_delta, t_alpha | dur)
    S.append(f'<text x="538" y="505" fill="{P["ink"]}" font-size="7.9" font-weight="800">Duration-Controlled Partial Spearman r(tδ, tα | dur) [95% CI]</text>')
    pbe2 = PlotBox(606, 513, 336, 56, (0.0, 0.56), (-0.50, 2.70))
    S.append(draw_axes_grid(
        pbe2,
        xticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        yticks=[0, 1, 2],
        ytick_labels=["All Events", "Dual-Resp.", "Clean50 Dual"],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        tick_fs=7.1,
        label_fs=7.3,
    ))
    for i, s in enumerate(subs):
        py = pbe2.sy_inv(i)
        for dy_o, obj, col in [(-3.6, c10[s], P["navy"]), (3.6, u10[s], P["teal"])]:
            pr = obj["partial_r_td_ta_given_dur"]
            m, lo, hi = pr["mean"], pr["ci95"][0], pr["ci95"][1]
            S.append(f'<line x1="{pbe2.sx(max(0, lo)):.1f}" y1="{py + dy_o:.1f}" x2="{pbe2.sx(min(0.40, hi)):.1f}" y2="{py + dy_o:.1f}" stroke="{col}" stroke-width="1.7"/>')
            S.append(f'<circle cx="{pbe2.sx(m):.1f}" cy="{py + dy_o:.1f}" r="3.1" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')
        c_m = c10[s]["partial_r_td_ta_given_dur"]["mean"]
        u_m = u10[s]["partial_r_td_ta_given_dur"]["mean"]
        S.append(f'<text x="{pbe2.x1 - 3:.1f}" y="{py + 2.6:.1f}" text-anchor="end" fill="{P["ink_soft"]}" font-size="6.8" font-weight="700">CinC {c_m:+.2f} · UCD {u_m:+.2f}</text>')

    # =========================================================================
    # PANEL F (Bottom-Right, x=964..1432, y=304..590): Airflow-Anchored 3-Stage Cascade
    # =========================================================================
    S.append(el_card(964, 304, 468, 286, rx=9))
    S.append(el_panel_header(976, 314, "F", "Objective Airflow-Recovery 3-Stage Cascade", "Re-anchored to airflow recovery (0 s) + paired lag SD tightening vs. shuffled null", P["teal"]))

    y_rows = [
        ("CinC All\n(N=189)",  c10["all_events"],      P["navy"]),
        ("CinC Dual\n(N=167)", c10["dual_responders"], P["blue"]),
        ("UCDDB All\n(N=25)",  u10["all_events"],      P["teal"]),
        ("UCDDB Dual\n(N=22)", u10["dual_responders"], P["mint"]),
    ]
    pbf = PlotBox(1042, 368, 270, 160, (-0.42, 4.65), (-0.55, 3.55))
    S.append(draw_axes_grid(
        pbf,
        xticks=[0, 1, 2, 3, 4],
        yticks=list(range(4)),
        ytick_labels=[r[0] for r in y_rows],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="Time After Airflow Recovery (s, 95% CI)",
        xlabel_dy=23,
        tick_fs=7.6,
        label_fs=8.0,
    ))
    # Shaded temporal cascade stage zones
    S.append(f'<rect x="{pbf.sx(0.65):.1f}" y="{pbf.y0:.1f}" width="{pbf.sx(1.15) - pbf.sx(0.65):.1f}" height="{pbf.h:.1f}" fill="{P["tint_navy"]}" fill-opacity="0.72"/>')
    S.append(f'<rect x="{pbf.sx(2.95):.1f}" y="{pbf.y0:.1f}" width="{pbf.sx(3.60) - pbf.sx(2.95):.1f}" height="{pbf.h:.1f}" fill="{P["tint_coral"]}" fill-opacity="0.62"/>')
    S.append(f'<line x1="{pbf.sx(0):.1f}" y1="{pbf.y0:.1f}" x2="{pbf.sx(0):.1f}" y2="{pbf.y1:.1f}" stroke="{P["teal"]}" stroke-width="1.8" stroke-dasharray="3.5,2"/>')

    # Stage headers right above Panel F timeline (cleanly separated!)
    S.append(el_pill(pbf.sx(0) - 34, 349, 46, 15, "Flow 0 s", P["tint_teal"], P["teal"], P["teal"], 0.65, fs=6.8, rx=4))
    S.append(el_pill(pbf.sx(0.95) - 24, 349, 58, 15, "1–4 Hz δ", P["tint_navy"], P["navy"], P["navy"], 0.65, fs=6.8, rx=4))
    S.append(el_pill(pbf.sx(3.28) - 32, 349, 64, 15, "8–13 Hz α", P["tint_coral"], P["coral"], P["coral"], 0.65, fs=6.8, rx=4))

    # Right-side integrated SD Reduction lollipop column (x=1324..1422)
    S.append(f'<text x="1372" y="358" text-anchor="middle" fill="{P["plum"]}" font-size="7.5" font-weight="800">Lag SD Tightening</text>')
    S.append(f'<rect x="1322" y="368" width="100" height="160" rx="5" fill="#F8FAFC" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<line x1="1330" y1="376" x2="1330" y2="520" stroke="{P["border"]}" stroke-width="0.9"/>')
    S.append(f'<text x="1372" y="544" text-anchor="middle" fill="{P["muted"]}" font-size="7.0" font-weight="700">Δ SD (Shuf − Paired)</text>')

    for i, (_, o, col) in enumerate(y_rows):
        py = pbf.sy_inv(i)
        td = o["median_td_minus_tflow_s"]["mean"]
        td_lo, td_hi = o["median_td_minus_tflow_s"]["ci95"]
        ta = o["median_ta_minus_tflow_s"]["mean"]
        ta_lo, ta_hi = o["median_ta_minus_tflow_s"]["ci95"]
        sd_r = o["sd_reduction_shuf_minus_paired_s"]["mean"]
        # Connecting track 0 -> td -> ta
        S.append(f'<line x1="{pbf.sx(0):.1f}" y1="{py:.1f}" x2="{pbf.sx(td):.1f}" y2="{py:.1f}" stroke="{P["border"]}" stroke-width="1.8" stroke-dasharray="2.5,2"/>')
        S.append(f'<line x1="{pbf.sx(td):.1f}" y1="{py:.1f}" x2="{pbf.sx(ta):.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="4.2" stroke-opacity="0.75" stroke-linecap="round"/>')
        # Whiskers + nodes
        S.append(f'<line x1="{pbf.sx(td_lo):.1f}" y1="{py:.1f}" x2="{pbf.sx(td_hi):.1f}" y2="{py:.1f}" stroke="{P["navy"]}" stroke-width="1.4"/>')
        S.append(f'<circle cx="{pbf.sx(td):.1f}" cy="{py:.1f}" r="4.6" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="1.1"/>')
        S.append(f'<text x="{pbf.sx(td):.1f}" y="{py - 8.5:.1f}" text-anchor="middle" fill="{P["navy"]}" font-size="7.4" font-weight="800">+{td:.2f}s</text>')

        S.append(f'<line x1="{pbf.sx(ta_lo):.1f}" y1="{py:.1f}" x2="{pbf.sx(ta_hi):.1f}" y2="{py:.1f}" stroke="{P["coral"]}" stroke-width="1.4"/>')
        S.append(f'<rect x="{pbf.sx(ta) - 4.0:.1f}" y="{py - 4.0:.1f}" width="8.0" height="8.0" transform="rotate(45 {pbf.sx(ta):.1f} {py:.1f})" fill="{P["coral"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
        S.append(f'<text x="{pbf.sx(ta):.1f}" y="{py - 8.5:.1f}" text-anchor="middle" fill="{P["coral"]}" font-size="7.4" font-weight="800">+{ta:.2f}s</text>')

        # Right SD reduction lollipop bar (max ~1.3 s)
        bar_w = np.clip(sd_r / 1.35, 0.1, 1.0) * 58.0
        S.append(f'<line x1="1330" y1="{py:.1f}" x2="{1330 + bar_w:.1f}" y2="{py:.1f}" stroke="{P["plum"]}" stroke-width="4.4" stroke-linecap="round"/>')
        S.append(f'<circle cx="{1330 + bar_w:.1f}" cy="{py:.1f}" r="3.6" fill="{P["plum"]}" stroke="#FFFFFF" stroke-width="0.9"/>')
        S.append(f'<text x="1417" y="{py + 2.8:.1f}" text-anchor="end" fill="{P["plum"]}" font-size="7.3" font-weight="800">−{sd_r:.2f}s</text>')

    # Bottom footer insight chip showing airflow-tracking hierarchy (clean subscripts!)
    r_df = c10["dual_responders"]["r_td_tflow"]["mean"]
    r_af = c10["dual_responders"]["r_ta_tflow"]["mean"]
    S.append(f'<rect x="984" y="560" width="434" height="20" rx="5" fill="{P["tint_teal"]}" stroke="{P["teal"]}" stroke-width="0.65"/>')
    S.append(
        f'<text x="1201" y="573" text-anchor="middle" fill="{P["teal"]}" font-size="7.2" font-weight="800">'
        f'Airflow tracks δ closer than α: r(t<tspan dy="1.7" font-size="5.5">δ</tspan><tspan dy="-1.7">, t</tspan><tspan dy="1.7" font-size="5.3">flow</tspan>'
        f'<tspan dy="-1.7">) = +{r_df:.3f} (p=4×10⁻⁸) &gt; r(t</tspan><tspan dy="1.7" font-size="5.5">α</tspan><tspan dy="-1.7">, t</tspan><tspan dy="1.7" font-size="5.3">flow</tspan>'
        f'<tspan dy="-1.7">) = +{r_af:.3f}</tspan></text>'
    )

    export_vector_figure("\n".join(S), 14.4, 5.95, OUT, "fig4_event_locked_cascade")


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    print("Studio Part 2 (Fig 3 & Fig 4) complete.")
