#!/usr/bin/env python3
"""Vector figure renderer (Part 1):
  - fig1_overall_framework (14.4 x 5.25 in): overall framework architecture
    with 10-20 scalp montage, Bezier Sankey flows, empirical CinC curves,
    CCA canonical spectrum, W1 shift KDE, MMI-PID Venn + bars, 20-shift null,
    matched-retrain glyphs, SESOI diamond, TOST/LOSO, and policy matrix.
  - fig2_representation_and_redundancy (14.4 x 4.55 in): 5-panel grid
    (A: CCA k=8..32 + Top-5 Canonical Spectrum, B: W1/RMS-z Shift + PR Trajectory,
     C: 20-Shift Null KDE vs Real vs Uni+DFA, D: Full 6-Pair MMI-PID + 95% CI,
     E: 128 Hz Matched-Retrain Confound Controls across 4 metrics).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from plot_svg_engine import (
    PALETTE as P,
    PlotBox,
    area_under_path,
    draw_anatomical_brain_montage,
    draw_axes_grid,
    el_bezier_arrow,
    el_bezier_ribbon,
    el_card,
    el_panel_header,
    el_pill,
    esc,
    export_vector_figure,
    polyline_path,
    smooth_catmull_path,
)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"


def _load(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


# =============================================================================
# FIGURE 1: STUDIO OVERALL FRAMEWORK ARCHITECTURE (1440 x 525)
# =============================================================================
def build_fig1() -> None:
    wp1 = _load("fw_representation_audit.json")
    wp2 = _load("fw_association_vs_redundancy.json")
    wp5 = _load("fw_event_locked_strict_audit.json")

    S: list[str] = []

    # Subtle full-canvas editorial backdrop
    S.append('<rect x="4" y="4" width="1432" height="517" rx="12" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.9"/>')

    # --- Top 4-Stage Progression Ribbon Banner ---
    stages = [
        (14, 354, "url(#grad-navy)",  "1", "Multi-Cohort PSG & Multi-Scale Slicing"),
        (396, 474, "url(#grad-plum)", "2", "Diagnostic Audits & Controlled Information Tests"),
        (898, 186, "url(#grad-amber)", "3", "Equivalence Router"),
        (1112, 314, "url(#grad-teal)", "4", "Task × Regime Policy Matrix"),
    ]
    for x, w, grad, num, title in stages:
        S.append(f'<rect x="{x}" y="12" width="{w}" height="30" rx="8" fill="{grad}" filter="url(#shadow-sm)"/>')
        S.append(f'<circle cx="{x + 17}" cy="27" r="9.5" fill="#FFFFFF" fill-opacity="0.22"/>')
        S.append(f'<text x="{x + 17}" y="30.8" text-anchor="middle" fill="#FFFFFF" font-size="10.2" font-weight="800">{num}</text>')
        S.append(f'<text x="{x + 33}" y="31.0" text-anchor="start" fill="#FFFFFF" font-size="10.3" font-weight="700" letter-spacing="0.15">{esc(title)}</text>')

    # Chevron connectors between top stage banners
    for cx in (378, 880, 1094):
        S.append(f'<path d="M {cx} 20 L {cx + 8} 27 L {cx} 34" fill="none" stroke="{P["slate"]}" stroke-width="2.0" stroke-linecap="round" stroke-linejoin="round"/>')

    # --- Translucent Cubic Bezier Sankey Ribbons (background flow layer) ---
    # Stage 1 -> Stage 2A/2B/2C
    S.append(el_bezier_ribbon(368, 92, 168, 396, 86, 156, "url(#flow-navy)", 0.85))
    S.append(el_bezier_ribbon(368, 250, 326, 396, 240, 316, "url(#flow-plum)", 0.85))
    S.append(el_bezier_ribbon(368, 412, 482, 396, 404, 478, "url(#flow-teal)", 0.85))
    # Stage 2 -> Stage 3 Router
    S.append(el_bezier_ribbon(870, 96, 152, 898, 90, 134, "url(#flow-navy)", 0.78))
    S.append(el_bezier_ribbon(870, 248, 308, 898, 212, 268, "url(#flow-plum)", 0.78))
    S.append(el_bezier_ribbon(870, 412, 468, 898, 406, 462, "url(#flow-teal)", 0.78))
    # Stage 3 -> Stage 4 Policy Rows
    S.append(el_bezier_ribbon(1084, 106, 150, 1112, 96, 158, "url(#flow-navy)", 0.75))
    S.append(el_bezier_ribbon(1084, 214, 256, 1112, 206, 266, "url(#flow-amber)", 0.75))
    S.append(el_bezier_ribbon(1084, 300, 342, 1112, 316, 376, "url(#flow-plum)", 0.75))
    S.append(el_bezier_ribbon(1084, 422, 466, 1112, 428, 486, "url(#flow-teal)", 0.75))

    # =========================================================================
    # STAGE 1: MULTI-COHORT PSG, WAVEFORMS & MULTI-SCALE SLICING (x=14..368)
    # =========================================================================
    # 1A: Anatomical 10-20 Brain + 3 Cohort Cards
    S.append(el_card(14, 52, 354, 158, rx=9))
    S.append(draw_anatomical_brain_montage(78, 124, 43))
    S.append(f'<text x="78" y="183" text-anchor="middle" fill="{P["navy"]}" font-size="8.6" font-weight="800">6-ch Spatial EEG</text>')
    S.append(el_pill(34, 189, 88, 15.5, "Total N = 1,119", P["tint_navy"], P["navy"], P["navy"], 0.6, fs=7.6))

    cohorts = [
        ("CinC 2018",     "n = 994 · 795 / 99 / 100 split", "88.8%", 0.90, 62,  P["tint_navy"],  P["navy"]),
        ("ISRUC-Sleep I", "n = 100 · Cross-site staging",   "8.9%",  0.22, 110, P["tint_teal"],  P["teal"]),
        ("UCDDB",         "n = 25 · 3,299 AASM events",     "2.2%",  0.09, 158, P["tint_coral"], P["coral"]),
    ]
    for name, sub, pct, bar_f, y, bg, col in cohorts:
        S.append(f'<rect x="142" y="{y}" width="216" height="42" rx="6.5" fill="{bg}" stroke="{col}" stroke-opacity="0.24" stroke-width="0.8"/>')
        S.append(f'<rect x="142" y="{y + 5}" width="4.2" height="32" rx="2" fill="{col}"/>')
        S.append(f'<text x="153" y="{y + 15.5}" fill="{col}" font-size="9.0" font-weight="800">{esc(name)}</text>')
        S.append(f'<text x="350" y="{y + 15.0}" text-anchor="end" fill="{col}" font-size="7.6" font-weight="700">{pct}</text>')
        S.append(f'<text x="153" y="{y + 27.5}" fill="{P["ink_soft"]}" font-size="7.6" font-weight="500">{esc(sub)}</text>')
        # Mini proportional sample bar
        S.append(f'<rect x="153" y="{y + 33}" width="196" height="3.6" rx="1.8" fill="#FFFFFF" fill-opacity="0.85"/>')
        S.append(f'<rect x="153" y="{y + 33}" width="{196 * bar_f:.1f}" height="3.6" rx="1.8" fill="{col}"/>')

    # 1B: Synchronized Apnea-to-Arousal PSG Strip (128 Hz)
    S.append(el_card(14, 219, 354, 146, rx=9))
    S.append(f'<text x="26" y="236" fill="{P["ink"]}" font-size="9.2" font-weight="800">Synchronized Multi-Channel PSG (128 Hz)</text>')
    S.append(el_pill(275, 225, 83, 15.5, "Subject = stat. unit", P["tint_slate"], P["muted"], P["border"], 0.6, fs=7.1, fw="600"))

    # Waveform box
    wx0, wx1 = 26.0, 260.0
    tt = np.linspace(0.0, 1.0, 260)
    xw = wx0 + tt * (wx1 - wx0)
    x_ap0 = wx0 + 0.20 * (wx1 - wx0)
    x_t0 = wx0 + 0.62 * (wx1 - wx0)
    S.append(f'<rect x="{wx0}" y="244" width="{wx1 - wx0}" height="112" rx="5" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.7"/>')
    S.append(f'<rect x="{x_ap0:.1f}" y="244.5" width="{x_t0 - x_ap0:.1f}" height="111" fill="{P["tint_coral"]}" fill-opacity="0.62"/>')
    S.append(f'<text x="{(x_ap0 + x_t0) / 2:.1f}" y="254.5" text-anchor="middle" fill="{P["coral"]}" font-size="6.9" font-weight="700">Apnea / Hypopnea</text>')
    S.append(f'<line x1="{x_t0:.1f}" y1="244.5" x2="{x_t0:.1f}" y2="355.5" stroke="{P["coral"]}" stroke-width="1.15" stroke-dasharray="3,2"/>')
    S.append(f'<text x="{x_t0 + 4:.1f}" y="254.5" fill="{P["coral"]}" font-size="7.1" font-weight="800">offset (0 s)</text>')

    # 4 crisp channels
    sw = 8.8 * np.sin(2 * np.pi * 4.2 * (tt - 0.62)) * np.exp(-((tt - 0.68) / 0.085) ** 2)
    al = 6.2 * np.sin(2 * np.pi * 24 * tt) * np.exp(-((tt - 0.84) / 0.085) ** 2)
    bg = 2.4 * np.sin(2 * np.pi * 8.5 * tt + 0.4)
    y_eeg = 271.0 - (bg + sw + al)
    S.append(f'<path d="{polyline_path(xw, y_eeg)}" fill="none" stroke="{P["navy"]}" stroke-width="1.15"/>')

    env_flow = 1.0 - 0.86 * np.exp(-((tt - 0.41) / 0.14) ** 2) + 0.48 * np.exp(-((tt - 0.72) / 0.075) ** 2)
    y_flow = 299.0 - 9.0 * env_flow * np.sin(2 * np.pi * 4.4 * tt)
    S.append(f'<path d="{polyline_path(xw, y_flow)}" fill="none" stroke="{P["teal"]}" stroke-width="1.25"/>')

    qrs_pos = [0.06, 0.17, 0.29, 0.43, 0.58, 0.69, 0.78, 0.86, 0.94]
    y_ecg = np.full_like(tt, 326.0)
    for pk in qrs_pos:
        y_ecg -= 12.0 * np.exp(-((tt - pk) / 0.0085) ** 2) - 3.6 * np.exp(-((tt - pk - 0.013) / 0.010) ** 2)
    S.append(f'<path d="{polyline_path(xw, y_ecg)}" fill="none" stroke="{P["coral"]}" stroke-width="1.10"/>')

    y_eog = 346.5 - (1.8 * np.sin(2 * np.pi * 6 * tt) + 5.8 * np.exp(-((tt - 0.79) / 0.055) ** 2) * np.sin(2 * np.pi * 32 * tt))
    S.append(f'<path d="{polyline_path(xw, y_eog)}" fill="none" stroke="{P["slate"]}" stroke-width="0.95"/>')

    # Right channel labels with colored dots
    ch_meta = [
        (271, P["navy"],  "EEG (C4 / 6-ch)", "δ / α waves"),
        (299, P["teal"],  "Flow / Belt",     "Airflow & Effort"),
        (325, P["coral"], "ECG (RR / EDR)",  "CVHR & Morph."),
        (347, P["slate"], "EOG / Chin EMG",  "OLS Regressors"),
    ]
    for cy_c, col, nm, sub in ch_meta:
        S.append(f'<circle cx="269" cy="{cy_c - 3}" r="2.8" fill="{col}"/>')
        S.append(f'<text x="276" y="{cy_c - 0.5}" fill="{col}" font-size="8.0" font-weight="800">{esc(nm)}</text>')
        S.append(f'<text x="276" y="{cy_c + 8.5}" fill="{P["muted"]}" font-size="6.8" font-weight="500">{esc(sub)}</text>')

    # 1C: Three Canonical Temporal Resolutions
    S.append(el_card(14, 374, 354, 138, rx=9))
    S.append(f'<text x="26" y="391" fill="{P["ink"]}" font-size="9.2" font-weight="800">Three Canonical Temporal Resolutions</text>')
    gt = np.linspace(0, 1, 56)
    res_rows = [
        (402, "1 Hz",  P["tint_amber"], P["amber"], "Macro · Overnight AHI", "63 Uni+DFA vs. 60 Cpl (Ridge/RF/HGB)", "wave"),
        (438, "30 s",  P["tint_navy"],  P["navy"],  "Meso · Staging & Events", "256-d A1 · StageNet · 128 Hz EventNet", "blocks"),
        (474, "1 s",   P["tint_teal"],  P["teal"],  "Micro · Event-Locked",   "Continuous 128 Hz Hilbert (1 s bins)",  "pulse"),
    ]
    for y, tag, bg, col, main_t, sub_t, glyph in res_rows:
        S.append(f'<rect x="24" y="{y}" width="334" height="30" rx="6" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.7"/>')
        S.append(el_pill(29, y + 4.5, 42, 21, tag, bg, col, col, 0.85, fs=8.3, rx=5.0))
        # Mini scale glyph (x=78..122)
        if glyph == "wave":
            gx = 79 + gt * 42
            gy = (y + 15) - 6.5 * np.sin(2 * np.pi * 1.4 * gt)
            S.append(f'<path d="{polyline_path(gx, gy)}" fill="none" stroke="{col}" stroke-width="1.5"/>')
        elif glyph == "blocks":
            for bi in range(3):
                S.append(f'<rect x="{79 + bi * 14.5:.1f}" y="{y + 7.5}" width="11.5" height="15" rx="2.5" fill="{bg}" stroke="{col}" stroke-width="0.9"/>')
        else:
            gx = 79 + gt * 42
            gy = (y + 22) - 14.0 * np.exp(-((gt - 0.48) / 0.14) ** 2)
            S.append(f'<path d="{area_under_path(gx, gy, y + 23, smooth=False)}" fill="url(#area-teal)"/>')
            S.append(f'<path d="{polyline_path(gx, gy)}" fill="none" stroke="{col}" stroke-width="1.5"/>')
        S.append(f'<text x="129" y="{y + 12.8}" fill="{P["ink"]}" font-size="8.3" font-weight="700">{esc(main_t)}</text>')
        S.append(f'<text x="129" y="{y + 24.0}" fill="{P["muted"]}" font-size="7.3" font-weight="500">{esc(sub_t)}</text>')

    # =========================================================================
    # STAGE 2: DIAGNOSTIC AUDITS & INFORMATION CONTROLS (x=396..870)
    # =========================================================================
    # --- 2A: Representation Double Dissociation & Cross-Cohort Shift ---
    S.append(el_card(396, 52, 474, 146, rx=9, stroke=P["navy"], sw=1.05))
    S.append(f'<rect x="396" y="52" width="474" height="4.5" rx="2" fill="url(#grad-navy)"/>')
    S.append(f'<text x="408" y="71" fill="{P["navy"]}" font-size="9.5" font-weight="800">A. Representation Double Dissociation &amp; Cross-Cohort Shift</text>')

    # Left Inset 2A: Orthogonal CCA Venn + Canonical Correlation Mini-Bars
    S.append(f'<rect x="408" y="79" width="224" height="110" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<ellipse cx="476" cy="116" rx="52" ry="27" fill="{P["tint_navy"]}" fill-opacity="0.88" stroke="{P["navy"]}" stroke-width="1.25"/>')
    S.append(f'<ellipse cx="564" cy="116" rx="52" ry="27" fill="{P["tint_teal"]}" fill-opacity="0.75" stroke="{P["teal"]}" stroke-width="1.25"/>')
    S.append(f'<text x="458" y="113" text-anchor="middle" fill="{P["navy"]}" font-size="8.1" font-weight="800">EEG Priv.</text>')
    S.append(f'<text x="458" y="124" text-anchor="middle" fill="{P["navy"]}" font-size="7.4" font-weight="600">Stage 65.2%</text>')
    S.append(f'<text x="582" y="113" text-anchor="middle" fill="{P["teal"]}" font-size="8.1" font-weight="800">Resp Priv.</text>')
    S.append(f'<text x="582" y="124" text-anchor="middle" fill="{P["teal"]}" font-size="7.4" font-weight="600">Evt AUC 0.74</text>')
    S.append(el_pill(498, 105, 44, 22, "Shared ⊥", "#FFFFFF", P["coral"], P["coral"], 0.85, fs=7.0, rx=5))
    # Mini canonical correlation spectrum bar at bottom of 2A-left
    cca_c = wp1["cca_double_dissociation"]["k_16"]["cca_top5_corrs"]
    S.append(f'<text x="416" y="156" fill="{P["muted"]}" font-size="7.0" font-weight="700">CCA r₁ (k=8,16,32):</text>')
    bar_specs = [
        ("EEG–ECG", cca_c["eeg-ecg"][0], 416, P["coral"]),
        ("ECG–Resp", cca_c["ecg-resp"][0], 488, P["plum"]),
        ("EEG–Resp", cca_c["eeg-resp"][0], 560, P["teal"]),
    ]
    for bl, rv, bx, bc in bar_specs:
        S.append(f'<text x="{bx}" y="168" fill="{P["ink_soft"]}" font-size="6.8" font-weight="600">{bl} {rv:.2f}</text>')
        S.append(f'<rect x="{bx}" y="172" width="62" height="5.5" rx="2.7" fill="#E2E8F0"/>')
        S.append(f'<rect x="{bx}" y="172" width="{62 * rv:.1f}" height="5.5" rx="2.7" fill="{bc}"/>')

    # Right Inset 2A: W1 Cross-Cohort Shift KDE Curves
    S.append(f'<rect x="642" y="79" width="218" height="110" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    gx = np.linspace(0, 1, 90)
    # Row 1: EEG C4 low shift
    g1 = np.exp(-((gx - 0.34) / 0.11) ** 2)
    g2 = np.exp(-((gx - 0.45) / 0.11) ** 2)
    x_k = 652 + gx * 124
    S.append(f'<path d="{area_under_path(x_k, 121 - 29 * g1, 121, smooth=False)}" fill="url(#area-navy)"/>')
    S.append(f'<path d="{polyline_path(x_k, 121 - 29 * g1)}" fill="none" stroke="{P["navy"]}" stroke-width="1.35"/>')
    S.append(f'<path d="{polyline_path(x_k, 121 - 29 * g2)}" fill="none" stroke="{P["navy"]}" stroke-width="1.25" stroke-dasharray="3,2"/>')
    S.append(f'<text x="782" y="102" fill="{P["navy"]}" font-size="8.0" font-weight="800">EEG (C4)</text>')
    S.append(f'<text x="782" y="114" fill="{P["teal"]}" font-size="7.5" font-weight="700">W₁ = 0.22 ✓</text>')
    # Row 2: Chest Belt 2.2x shift
    g3 = np.exp(-((gx - 0.22) / 0.11) ** 2)
    g4 = np.exp(-((gx - 0.75) / 0.13) ** 2)
    S.append(f'<path d="{area_under_path(x_k, 166 - 29 * g3, 166, smooth=False)}" fill="url(#area-coral)"/>')
    S.append(f'<path d="{polyline_path(x_k, 166 - 29 * g3)}" fill="none" stroke="{P["coral"]}" stroke-width="1.35"/>')
    S.append(f'<path d="{polyline_path(x_k, 166 - 29 * g4)}" fill="none" stroke="{P["coral"]}" stroke-width="1.25" stroke-dasharray="3,2"/>')
    S.append(el_bezier_arrow(684, 146, 738, 146, P["coral"], "arr-coral", sw=1.3))
    S.append(f'<text x="782" y="148" fill="{P["coral"]}" font-size="8.0" font-weight="800">Chest Belt</text>')
    S.append(f'<text x="782" y="160" fill="{P["coral"]}" font-size="7.5" font-weight="700">W₁ = 0.47 (2.2×)</text>')
    S.append(f'<text x="751" y="182" text-anchor="middle" fill="{P["muted"]}" font-size="7.1" font-weight="600">CinC (—) → UCDDB (- -) Penultimate Shift</text>')

    # --- 2B: Association vs Unique Information (MMI-PID & Controls) ---
    S.append(el_card(396, 207, 474, 147, rx=9, stroke=P["plum"], sw=1.05))
    S.append(f'<rect x="396" y="207" width="474" height="4.5" rx="2" fill="url(#grad-plum)"/>')
    S.append(f'<text x="408" y="226" fill="{P["plum"]}" font-size="9.5" font-weight="800">B. Association vs. Unique Information (MMI-PID &amp; Controls)</text>')

    # Left Inset 2B: Luminous MMI-PID Venn + Regime Contrast Micro-Bars
    S.append(f'<rect x="408" y="234" width="224" height="111" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<ellipse cx="504" cy="272" rx="84" ry="30" fill="{P["tint_plum"]}" fill-opacity="0.72" stroke="{P["plum"]}" stroke-width="1.1" stroke-dasharray="3,2"/>')
    S.append(f'<circle cx="472" cy="272" r="23" fill="{P["tint_navy"]}" fill-opacity="0.88" stroke="{P["navy"]}" stroke-width="1.2"/>')
    S.append(f'<circle cx="514" cy="272" r="23" fill="{P["tint_teal"]}" fill-opacity="0.76" stroke="{P["teal"]}" stroke-width="1.2"/>')
    S.append(f'<text x="460" y="275" text-anchor="middle" fill="{P["navy"]}" font-size="8.2" font-weight="800">U₁</text>')
    S.append(el_pill(481, 264.5, 24, 14, "Red", "#FFFFFF", P["coral"], "none", 0.0, fs=7.2, rx=4))
    S.append(f'<text x="526" y="275" text-anchor="middle" fill="{P["teal"]}" font-size="8.2" font-weight="800">U₂</text>')
    S.append(f'<text x="562" y="275" text-anchor="middle" fill="{P["plum"]}" font-size="8.0" font-weight="800">Syn</text>')
    # Two mini regime bars below Venn
    S.append(f'<text x="416" y="317" fill="{P["ink_soft"]}" font-size="7.1" font-weight="700">State / 1 Hz:</text>')
    S.append(f'<rect x="476" y="310" width="96" height="8" rx="4" fill="{P["coral"]}" fill-opacity="0.85"/>')
    S.append(f'<text x="577" y="317" fill="{P["coral"]}" font-size="7.1" font-weight="800">100% Red.</text>')
    S.append(f'<text x="416" y="334" fill="{P["ink_soft"]}" font-size="7.1" font-weight="700">Evt 30 s:</text>')
    S.append(f'<rect x="476" y="327" width="45" height="8" rx="3" fill="{P["coral"]}" fill-opacity="0.55"/>')
    S.append(f'<rect x="522" y="327" width="34" height="8" rx="3" fill="{P["teal"]}"/>')
    S.append(f'<rect x="557" y="327" width="15" height="8" rx="3" fill="{P["plum"]}"/>')
    S.append(f'<text x="577" y="334" fill="{P["teal"]}" font-size="7.1" font-weight="800">U₂+Syn &gt; 0</text>')

    # Right Inset 2B: 20-Shift Null Bell + Matched-Retrain Filter Chips
    S.append(f'<rect x="642" y="234" width="218" height="111" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    ms = wp2["multishift_20_ucddb"]
    nx = np.linspace(-0.4, 0.72, 90)
    ny = np.exp(-0.5 * ((nx - ms["null_mean"]) / ms["null_sd"]) ** 2)
    px_n = 652 + (nx + 0.4) / 1.12 * 104
    py_n = 282 - 33 * ny
    S.append(f'<path d="{area_under_path(px_n, py_n, 282, smooth=False)}" fill="url(#area-slate)"/>')
    S.append(f'<path d="{polyline_path(px_n, py_n)}" fill="none" stroke="{P["slate"]}" stroke-width="1.2"/>')
    x_real = 652 + (ms["rho_real"] + 0.4) / 1.12 * 104
    S.append(f'<line x1="{x_real:.1f}" y1="246" x2="{x_real:.1f}" y2="282" stroke="{P["plum"]}" stroke-width="1.8"/>')
    S.append(f'<circle cx="{x_real:.1f}" cy="248" r="3.4" fill="{P["plum"]}"/>')
    S.append(f'<text x="762" y="253" fill="{P["ink"]}" font-size="7.9" font-weight="800">20× Circular Null</text>')
    S.append(f'<text x="762" y="265" fill="{P["plum"]}" font-size="7.3" font-weight="700">ρ=0.502 (20/20)</text>')
    S.append(f'<text x="762" y="276" fill="{P["muted"]}" font-size="6.8">Genuine yet Red.</text>')
    # Matched-Retrain Chips with inline filter icons
    S.append(f'<line x1="650" y1="291" x2="852" y2="291" stroke="{P["light_border"]}" stroke-width="0.8"/>')
    S.append(f'<rect x="650" y="298" width="98" height="26" rx="5.5" fill="{P["tint_navy"]}" stroke="{P["navy"]}" stroke-width="0.75"/>')
    S.append(f'<path d="M 656 316 L 664 316 L 668 304 L 676 304" fill="none" stroke="{P["navy"]}" stroke-width="1.4"/>')
    S.append(f'<text x="681" y="309" fill="{P["navy"]}" font-size="7.5" font-weight="800">EEG &gt;1 Hz</text>')
    S.append(f'<text x="681" y="319" fill="{P["teal"]}" font-size="6.9" font-weight="700">AUC 0.844 ✓</text>')

    S.append(f'<rect x="754" y="298" width="98" height="26" rx="5.5" fill="{P["tint_coral"]}" stroke="{P["coral"]}" stroke-width="0.75"/>')
    for rpx in (760, 766, 772):
        S.append(f'<line x1="{rpx}" y1="305" x2="{rpx}" y2="316" stroke="{P["coral"]}" stroke-width="1.35"/>')
    S.append(f'<text x="778" y="309" fill="{P["coral"]}" font-size="7.5" font-weight="800">Pure-RR</text>')
    S.append(f'<text x="778" y="319" fill="{P["coral"]}" font-size="6.9" font-weight="700">ρ 0.44→0.22</text>')
    S.append(f'<text x="751" y="338" text-anchor="middle" fill="{P["muted"]}" font-size="7.1" font-weight="600">Hyperparameter-Matched Retrain Controls</text>')

    # --- 2C: Strict Event-Locked EEG Controls & REAL Empirical Cascade ---
    S.append(el_card(396, 363, 474, 149, rx=9, stroke=P["teal"], sw=1.05))
    S.append(f'<rect x="396" y="363" width="474" height="4.5" rx="2" fill="url(#grad-teal)"/>')
    S.append(f'<text x="408" y="382" fill="{P["teal"]}" font-size="9.5" font-weight="800">C. Strict Event-Locked EEG Controls &amp; Single-Event Cascade</text>')

    # Left Inset 2C: 3-Stage Artifact Control Funnel with micro-bars
    S.append(f'<rect x="408" y="390" width="194" height="112" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    funnel = [
        (396, P["tint_navy"],  P["navy"],  "1. OLS −(EOG, EMG)",   "Residual |r| < 4×10⁻¹²"),
        (431, P["tint_teal"],  P["teal"],  "2. Clean 50% + Cutoff", "0.1–0.45 NS vs 1–4 Hz"),
        (466, P["tint_amber"], P["amber"], "3. 6-Reg · ±5s · σ=5s", "Topography & shift proof"),
    ]
    for fy, fbg, fcol, ft, fs_sub in funnel:
        S.append(f'<rect x="415" y="{fy}" width="180" height="29" rx="5.5" fill="{fbg}" stroke="{fcol}" stroke-opacity="0.45" stroke-width="0.75"/>')
        S.append(f'<text x="422" y="{fy + 12.2}" fill="{fcol}" font-size="7.8" font-weight="800">{esc(ft)}</text>')
        S.append(f'<text x="422" y="{fy + 23.2}" fill="{P["ink_soft"]}" font-size="6.9" font-weight="500">{esc(fs_sub)}</text>')

    # Right Inset 2C: REAL Empirical CinC C4 Curve from fw_event_locked_strict_audit.json!
    S.append(f'<rect x="612" y="390" width="248" height="112" rx="7" fill="#FFFFFF" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    cp = wp5["cinc"]["curves_plot"]
    tc_raw = np.asarray(cp["times_s"])
    mk = (tc_raw >= -18) & (tc_raw <= 18)
    tc = tc_raw[mk]
    yd_emp = np.asarray(cp["ols_clean50_delta_mean"])[mk]
    ya_emp = np.asarray(cp["ols_clean50_alpha_mean"])[mk]
    pb_c = PlotBox(622, 404, 228, 76, (-18, 18), (-0.95, 2.55))
    # Shaded pre-offset alpha suppression band
    S.append(f'<rect x="{pb_c.sx(-16):.1f}" y="{pb_c.y0:.1f}" width="{pb_c.sx(-4) - pb_c.sx(-16):.1f}" height="{pb_c.h:.1f}" fill="{P["tint_coral"]}" fill-opacity="0.48"/>')
    S.append(f'<line x1="{pb_c.x0:.1f}" y1="{pb_c.sy(0):.1f}" x2="{pb_c.x1:.1f}" y2="{pb_c.sy(0):.1f}" stroke="{P["border"]}" stroke-width="0.75" stroke-dasharray="2,2"/>')
    S.append(f'<line x1="{pb_c.sx(0):.1f}" y1="{pb_c.y0:.1f}" x2="{pb_c.sx(0):.1f}" y2="{pb_c.y1:.1f}" stroke="{P["ink"]}" stroke-width="1.0" stroke-dasharray="3,2"/>')
    xs_c = [pb_c.sx(v) for v in tc]
    ys_d = [pb_c.sy(v) for v in yd_emp]
    ys_a = [pb_c.sy(v) for v in ya_emp]
    S.append(f'<path d="{area_under_path(xs_c, ys_d, pb_c.sy(0), smooth=False)}" fill="url(#area-navy)"/>')
    S.append(f'<path d="{area_under_path(xs_c, ys_a, pb_c.sy(0), smooth=False)}" fill="url(#area-coral)"/>')
    S.append(f'<path d="{polyline_path(xs_c, ys_d)}" fill="none" stroke="{P["navy"]}" stroke-width="1.8"/>')
    S.append(f'<path d="{polyline_path(xs_c, ys_a)}" fill="none" stroke="{P["coral"]}" stroke-width="1.8"/>')
    # Peak markers
    id_pk = int(np.argmax(yd_emp))
    ia_pk = int(np.argmax(ya_emp))
    S.append(f'<circle cx="{xs_c[id_pk]:.1f}" cy="{ys_d[id_pk]:.1f}" r="3.4" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
    S.append(f'<rect x="{xs_c[ia_pk] - 3.2:.1f}" y="{ys_a[ia_pk] - 3.2:.1f}" width="6.4" height="6.4" transform="rotate(45 {xs_c[ia_pk]:.1f} {ys_a[ia_pk]:.1f})" fill="{P["coral"]}" stroke="#FFFFFF" stroke-width="0.9"/>')
    S.append(f'<text x="{pb_c.sx(-11):.1f}" y="479" text-anchor="middle" fill="{P["coral"]}" font-size="6.9" font-style="italic" font-weight="700">α suppr.</text>')
    S.append(f'<text x="{pb_c.sx(0) - 4:.1f}" y="412" text-anchor="end" fill="{P["teal"]}" font-size="7.1" font-weight="800">Flow 0 s</text>')
    S.append(f'<text x="{xs_c[id_pk] + 5:.1f}" y="{ys_d[id_pk] - 7:.1f}" fill="{P["navy"]}" font-size="7.2" font-weight="800">δ +0.9s</text>')
    S.append(f'<text x="{xs_c[ia_pk] + 6:.1f}" y="{ys_a[ia_pk] + 2:.1f}" fill="{P["coral"]}" font-size="7.2" font-weight="800">α +3.3s</text>')
    S.append(el_pill(624, 483, 224, 15, "Empirical CinC OLS+Clean50 · 73–77% single-event", P["tint_teal"], P["teal"], P["teal"], 0.5, fs=6.9))

    # =========================================================================
    # STAGE 3: VALIDATION-ONLY EQUIVALENCE ROUTER (x=898..1084)
    # =========================================================================
    S.append(el_card(898, 52, 186, 460, rx=9, fill="#F8FAFC", stroke=P["border"], sw=0.95))

    # Frozen Val Split Shield Card
    S.append(el_card(910, 64, 162, 68, rx=7.5, fill="#FFFFFF", stroke=P["navy"], sw=0.95, shadow=""))
    # Lock icon SVG
    S.append(f'<rect x="920" y="84" width="14" height="11" rx="2.2" fill="{P["tint_navy"]}" stroke="{P["navy"]}" stroke-width="1.2"/>')
    S.append(f'<path d="M 923 84 L 923 79 A 4 4 0 0 1 931 79 L 931 84" fill="none" stroke="{P["navy"]}" stroke-width="1.2"/>')
    S.append(f'<text x="942" y="82" fill="{P["navy"]}" font-size="8.9" font-weight="800">Frozen Val Split</text>')
    S.append(f'<text x="942" y="96" fill="{P["ink"]}" font-size="8.4" font-weight="700">CinC n = 99</text>')
    S.append(f'<text x="991" y="118" text-anchor="middle" fill="{P["muted"]}" font-size="7.3" font-style="italic">Zero test / external leakage</text>')

    S.append(el_bezier_arrow(991, 134, 991, 166, P["amber"], "arr-amber", sw=1.8))

    # Geometric Decision Diamond
    dcx, dcy = 991.0, 232.0
    S.append(
        f'<polygon points="{dcx},{dcy - 62} {dcx + 78},{dcy} {dcx},{dcy + 62} {dcx - 78},{dcy}" '
        f'fill="{P["tint_amber"]}" stroke="{P["amber"]}" stroke-width="1.6" filter="url(#shadow-sm)"/>'
    )
    S.append(f'<text x="{dcx}" y="{dcy - 7}" text-anchor="middle" fill="{P["amber"]}" font-size="9.6" font-weight="800">Δ<tspan dy="2.2" font-size="6.8">val</tspan><tspan dy="-2.2"> ≥ δ</tspan><tspan dy="2.2" font-size="6.4">SESOI</tspan><tspan dy="-2.2">?</tspan></text>')
    S.append(f'<text x="{dcx}" y="{dcy + 10}" text-anchor="middle" fill="{P["ink"]}" font-size="8.0" font-weight="700">0.50 pt  |  0.02 ρ</text>')
    S.append(f'<text x="{dcx}" y="{dcy + 23}" text-anchor="middle" fill="{P["muted"]}" font-size="6.9">Eq. (2) Minimal Subset</text>')

    # Retain vs Prune Branches
    S.append(el_bezier_arrow(956, 274, 946, 316, P["teal"], "arr-teal", sw=1.55))
    S.append(el_bezier_arrow(1026, 274, 1036, 316, P["coral"], "arr-coral", sw=1.55))
    S.append(el_pill(908, 320, 78, 25, "✓ Retain", P["tint_teal"], P["teal"], P["teal"], 0.95, fs=8.2, rx=6))
    S.append(el_pill(996, 320, 78, 25, "✗ Prune",  P["tint_coral"], P["coral"], P["coral"], 0.95, fs=8.2, rx=6))

    # Formal Verification Card (TOST Interval + LOSO)
    S.append(el_card(910, 362, 162, 138, rx=7.5, fill="#FFFFFF", stroke=P["border"], sw=0.9, shadow=""))
    S.append(f'<text x="991" y="380" text-anchor="middle" fill="{P["ink"]}" font-size="8.8" font-weight="800">Formal Verification</text>')
    # TOST Interval visual
    S.append(f'<rect x="954" y="392" width="74" height="24" rx="3" fill="{P["tint_teal"]}" stroke="{P["teal"]}" stroke-opacity="0.4" stroke-width="0.7"/>')
    S.append(f'<line x1="924" y1="404" x2="1058" y2="404" stroke="{P["border"]}" stroke-width="1.0"/>')
    S.append(f'<line x1="954" y1="391" x2="954" y2="417" stroke="{P["teal"]}" stroke-width="1.2"/>')
    S.append(f'<line x1="1028" y1="391" x2="1028" y2="417" stroke="{P["teal"]}" stroke-width="1.2"/>')
    S.append(f'<line x1="972" y1="404" x2="1010" y2="404" stroke="{P["navy"]}" stroke-width="3.2" stroke-linecap="round"/>')
    S.append(f'<circle cx="991" cy="404" r="3.8" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
    S.append(f'<text x="954" y="427" text-anchor="middle" fill="{P["muted"]}" font-size="6.7">−δ</text>')
    S.append(f'<text x="991" y="427" text-anchor="middle" fill="{P["teal"]}" font-size="7.4" font-weight="800">TOST · BF₀₁ 8.3</text>')
    S.append(f'<text x="1028" y="427" text-anchor="middle" fill="{P["muted"]}" font-size="6.7">+δ</text>')
    S.append(f'<line x1="922" y1="438" x2="1060" y2="438" stroke="{P["light_border"]}" stroke-width="0.8"/>')
    S.append(f'<text x="991" y="454" text-anchor="middle" fill="{P["ink"]}" font-size="8.0" font-weight="700">Exact LOSO Jackknife</text>')
    S.append(el_pill(920, 462, 142, 15.5, "100-fold ISRUC · 25-fold UCDDB", P["tint_navy"], P["navy"], P["navy"], 0.4, fs=6.9))
    S.append(f'<text x="991" y="491" text-anchor="middle" fill="{P["teal"]}" font-size="7.3" font-weight="700">25/25 UCDDB core folds ✓</text>')

    # =========================================================================
    # STAGE 4: TASK x REGIME OPTIMAL POLICY MATRIX (x=1112..1426)
    # =========================================================================
    S.append(el_card(1112, 52, 314, 460, rx=9, stroke=P["teal"], sw=1.05))
    # Column Headers
    S.append(f'<text x="1194" y="72" text-anchor="middle" fill="{P["navy"]}" font-size="8.9" font-weight="800">In-Domain (Calibrated)</text>')
    S.append(f'<text x="1348" y="72" text-anchor="middle" fill="{P["coral"]}" font-size="8.9" font-weight="800">Shift / Constrained</text>')
    S.append(f'<line x1="1122" y1="81" x2="1416" y2="81" stroke="{P["light_border"]}" stroke-width="1.0"/>')
    S.append(f'<line x1="1271" y1="62" x2="1271" y2="412" stroke="{P["light_border"]}" stroke-width="0.9" stroke-dasharray="3,2"/>')

    # Row 1: State Axis
    S.append(f'<rect x="1121" y="88" width="296" height="98" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<text x="1130" y="103" fill="{P["navy"]}" font-size="8.5" font-weight="800">State Axis · 30 s Sleep Staging</text>')
    S.append(el_pill(1129, 111, 134, 29, "✓ 6-ch EEG (81.0%)", P["tint_navy"], P["navy"], P["navy"], 0.8, fs=7.8, rx=5.5))
    S.append(el_pill(1129, 146, 134, 28, "✗ Prune Resp (BF₀₁ 8.3)", P["tint_coral"], P["coral"], P["coral"], 0.6, fs=7.3, fw="600", rx=5.5))
    S.append(el_pill(1279, 111, 130, 29, "✓ +Resp Buffer (+1.41)", P["tint_teal"], P["teal"], P["teal"], 0.8, fs=7.6, rx=5.5))
    S.append(el_pill(1279, 146, 130, 28, "✗ Drop ECG (−1.78)", P["tint_coral"], P["coral"], P["coral"], 0.6, fs=7.4, fw="600", rx=5.5))

    # Row 2: Event Burden
    S.append(f'<rect x="1121" y="194" width="296" height="98" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<text x="1130" y="209" fill="{P["amber"]}" font-size="8.5" font-weight="800">Event Burden · 1 Hz Full-Night AHI</text>')
    S.append(el_pill(1129, 217, 134, 29, "✓ Uni+DFA (ρ = 0.90)", P["tint_navy"], P["navy"], P["navy"], 0.8, fs=7.8, rx=5.5))
    S.append(el_pill(1129, 252, 134, 28, "✗ Prune 60 Cpl (−48.8%)", P["tint_coral"], P["coral"], P["coral"], 0.6, fs=7.2, fw="600", rx=5.5))
    S.append(el_pill(1279, 217, 130, 29, "✓ Keep Cpl (No-Flow)", P["tint_teal"], P["teal"], P["teal"], 0.8, fs=7.6, rx=5.5))
    S.append(f'<text x="1344" y="264" text-anchor="middle" fill="{P["ink_soft"]}" font-size="7.5" font-weight="700">Adaptive val Δ = +0.032</text>')
    S.append(f'<text x="1344" y="276" text-anchor="middle" fill="{P["muted"]}" font-size="6.9">Retained when airflow absent</text>')

    # Row 3: Event Detection & Subtype
    S.append(f'<rect x="1121" y="300" width="296" height="98" rx="7" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.75"/>')
    S.append(f'<text x="1130" y="315" fill="{P["plum"]}" font-size="8.5" font-weight="800">Event Detection &amp; Subtype · 128 Hz</text>')
    S.append(el_pill(1129, 323, 134, 29, "✓ >1 Hz EEG (AUC .85)", P["tint_navy"], P["navy"], P["navy"], 0.8, fs=7.6, rx=5.5))
    S.append(el_pill(1129, 358, 134, 28, "✓ EEG+Resp (Full PSG)", P["tint_teal"], P["teal"], P["teal"], 0.65, fs=7.3, fw="600", rx=5.5))
    S.append(el_pill(1279, 323, 130, 29, "✗ Belt-Only (W₁ 2.2×)", P["tint_coral"], P["coral"], P["coral"], 0.65, fs=7.4, fw="600", rx=5.5))
    S.append(el_pill(1279, 358, 130, 28, "✓ Chest → Obs/Cent .84", P["tint_plum"], P["plum"], P["plum"], 0.8, fs=7.3, rx=5.5))

    # Row 4: Micro-Cascade 3-Stage Synthesis Card
    S.append(f'<rect x="1121" y="408" width="296" height="93" rx="7.5" fill="{P["tint_teal"]}" stroke="{P["teal"]}" stroke-width="1.0"/>')
    S.append(f'<text x="1131" y="425" fill="{P["teal"]}" font-size="8.6" font-weight="800">Micro-Scale · 1 s Single-Event Cascade (73–77%)</text>')
    # 3 connected timeline cards
    nodes = [
        (1129, 76, "Airflow",    "0.0 s",       P["teal"]),
        (1224, 88, "Frontal δ",  "+0.7–1.1 s",  P["navy"]),
        (1331, 78, "Cortical α", "+3.0–3.5 s",  P["coral"]),
    ]
    for nx_n, nw, nt, nsub, ncol in nodes:
        S.append(f'<rect x="{nx_n}" y="438" width="{nw}" height="48" rx="6.5" fill="#FFFFFF" stroke="{ncol}" stroke-width="1.05" filter="url(#shadow-sm)"/>')
        S.append(f'<text x="{nx_n + nw / 2}" y="457" text-anchor="middle" fill="{ncol}" font-size="8.0" font-weight="800">{esc(nt)}</text>')
        S.append(f'<text x="{nx_n + nw / 2}" y="473" text-anchor="middle" fill="{P["ink"]}" font-size="7.8" font-weight="700">{esc(nsub)}</text>')
    S.append(el_bezier_arrow(1206, 462, 1222, 462, P["teal"], "arr-teal", sw=1.6))
    S.append(el_bezier_arrow(1313, 462, 1329, 462, P["coral"], "arr-coral", sw=1.6))

    # Crisp foreground directional arrows across stage gaps
    for y_a, col, mk in [(125, P["navy"], "arr-navy"), (280, P["plum"], "arr-plum"), (438, P["teal"], "arr-teal")]:
        S.append(el_bezier_arrow(370, y_a, 394, y_a, col, mk, sw=1.55))
    for y_a, y_b, col, mk in [(112, 112, P["navy"], "arr-navy"), (278, 240, P["plum"], "arr-plum"), (438, 438, P["teal"], "arr-teal")]:
        S.append(el_bezier_arrow(872, y_a, 896, y_b, col, mk, sw=1.55))
    for y_a, col, mk in [(136, P["navy"], "arr-navy"), (242, P["amber"], "arr-amber"), (348, P["plum"], "arr-plum"), (454, P["teal"], "arr-teal")]:
        S.append(el_bezier_arrow(1086, y_a, 1110, y_a, col, mk, sw=1.55))

    export_vector_figure("\n".join(S), 14.4, 5.25, OUT, "fig1_overall_framework")


# =============================================================================
# FIGURE 2: HIGH-DENSITY 5-PANEL REPRESENTATION & REDUNDANCY STUDIO GRID
# Canvas: 1440 x 455 (14.4 x 4.55 in)
# =============================================================================
def build_fig2() -> None:
    wp1 = _load("fw_representation_audit.json")
    wp2 = _load("fw_association_vs_redundancy.json")
    wp4 = _load("fw_cross_dataset_loso.json")
    ret = _load("fw_e3_matched_retrain.json")
    ucd_loso = wp4["ucddb_event_axis_stability"]

    S: list[str] = []

    # =========================================================================
    # PANEL A (Top-Left, x=8..506, y=8..224): CCA Double Dissociation + Top-5 Spectrum
    # =========================================================================
    S.append(el_card(8, 8, 498, 216, rx=9))
    S.append(el_panel_header(20, 18, "A", "Orthogonal CCA Subspace Double Dissociation", "Linear probes across k ∈ {8, 16, 32} + canonical r₁–r₅ spectrum", P["navy"]))

    cca16 = wp1["cca_double_dissociation"]["k_16"]["modalities"]
    cca8 = wp1["cca_double_dissociation"]["k_8"]["modalities"]
    cca32 = wp1["cca_double_dissociation"]["k_32"]["modalities"]
    rows_a = [
        ("EEG → Stage Acc",  "eeg",  "state_staging",     "acc",         1.0),
        ("EEG → Evt AUC",    "eeg",  "event_epoch",       "epoch_auroc", 100.0),
        ("Resp → Evt AUC",   "resp", "event_epoch",       "epoch_auroc", 100.0),
        ("Resp → AHI ρ",     "resp", "event_subject_ahi", "ahi_rho",     100.0),
        ("ECG → Evt AUC",    "ecg",  "event_epoch",       "epoch_auroc", 100.0),
    ]
    pba = PlotBox(114, 58, 240, 130, (34, 96), (-0.55, 4.55))
    S.append(draw_axes_grid(
        pba,
        xticks=[40, 50, 60, 70, 80, 90],
        yticks=list(range(5)),
        ytick_labels=[r[0] for r in rows_a],
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="Probe Score (×100; % Full Retained)",
        xlabel_dy=23,
        tick_fs=7.8,
        label_fs=8.3,
    ))
    # Compact legend inside Panel A top
    S.append(f'<polygon points="122,52 126,45 130,52" fill="{P["coral"]}"/>')
    S.append(f'<text x="134" y="51.5" fill="{P["ink_soft"]}" font-size="7.3" font-weight="600">Shared (k=16, band 8–32)</text>')
    S.append(f'<circle cx="242" cy="48.5" r="3.4" fill="{P["navy"]}"/>')
    S.append(f'<text x="249" y="51.5" fill="{P["ink_soft"]}" font-size="7.3" font-weight="600">Private</text>')
    S.append(f'<rect x="288" y="45.5" width="6" height="6" fill="{P["slate"]}"/>')
    S.append(f'<text x="298" y="51.5" fill="{P["ink_soft"]}" font-size="7.3" font-weight="600">Full 256-d</text>')

    for i, (_, mod, task, met, sc) in enumerate(rows_a):
        py = pba.sy_inv(i)
        fv = cca16[mod]["full"][task][met] * sc
        pv = cca16[mod]["private"][task][met] * sc
        sv = cca16[mod]["shared"][task][met] * sc
        sv8 = cca8[mod]["shared"][task][met] * sc
        sv32 = cca32[mod]["shared"][task][met] * sc
        ret_pct = min(100.0, (pv / fv) * 100.0)
        # Sensitivity band k=8..32
        S.append(f'<line x1="{pba.sx(min(sv8, sv32)):.1f}" y1="{py:.1f}" x2="{pba.sx(max(sv8, sv32)):.1f}" y2="{py:.1f}" stroke="{P["coral"]}" stroke-opacity="0.28" stroke-width="8.5" stroke-linecap="round"/>')
        # Connecting bar shared -> private
        S.append(f'<line x1="{pba.sx(sv):.1f}" y1="{py:.1f}" x2="{pba.sx(pv):.1f}" y2="{py:.1f}" stroke="{P["border"]}" stroke-width="3.2" stroke-linecap="round"/>')
        # Markers
        S.append(f'<rect x="{pba.sx(fv) - 3:.1f}" y="{py - 3:.1f}" width="6" height="6" fill="{P["slate"]}" opacity="0.85"/>')
        S.append(f'<polygon points="{pba.sx(sv):.1f},{py - 4.3:.1f} {pba.sx(sv) - 4.0:.1f},{py + 3.4:.1f} {pba.sx(sv) + 4.0:.1f},{py + 3.4:.1f}" fill="{P["coral"]}" stroke="#FFFFFF" stroke-width="0.7"/>')
        S.append(f'<circle cx="{pba.sx(pv):.1f}" cy="{py:.1f}" r="4.3" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
        S.append(f'<text x="{pba.sx(sv) - 6:.1f}" y="{py + 2.8:.1f}" text-anchor="end" fill="{P["coral"]}" font-size="7.5" font-weight="800">{sv:.1f}</text>')
        S.append(f'<text x="{pba.sx(max(pv, fv)) + 6:.1f}" y="{py + 2.8:.1f}" text-anchor="start" fill="{P["navy"]}" font-size="7.5" font-weight="800">{pv:.1f} ({ret_pct:.0f}%)</text>')

    # Right Inset inside Panel A: Top-5 Canonical Correlation Spectrum!
    S.append(f'<rect x="366" y="54" width="130" height="156" rx="6.5" fill="#F8FAFC" stroke="{P["light_border"]}" stroke-width="0.8"/>')
    S.append(f'<text x="431" y="68" text-anchor="middle" fill="{P["ink"]}" font-size="8.0" font-weight="800">Canonical Spectrum (r₁–r₅)</text>')
    cca_top5 = wp1["cca_double_dissociation"]["k_16"]["cca_top5_corrs"]
    pbi = PlotBox(394, 78, 92, 92, (1, 5), (0.48, 1.00))
    S.append(draw_axes_grid(pbi, xticks=[1, 2, 3, 4, 5], yticks=[0.5, 0.7, 0.9], grid_x=False, grid_y=True, xlabel="Canonical Mode", xlabel_dy=19, tick_fs=7.0, label_fs=7.3))
    for pair_k, col, lbl, lx_i, dy_l in [
        ("eeg-ecg",  P["coral"], "EEG–ECG 0.90", 484, -8),
        ("ecg-resp", P["plum"],  "ECG–Resp 0.89", 484, 10),
        ("eeg-resp", P["teal"],  "EEG–Resp 0.66", 484, 11),
    ]:
        vals = cca_top5[pair_k]
        xs_i = [pbi.sx(k) for k in range(1, 6)]
        ys_i = [pbi.sy(v) for v in vals]
        S.append(f'<path d="{polyline_path(xs_i, ys_i)}" fill="none" stroke="{col}" stroke-width="1.65"/>')
        for vx, vy in zip(xs_i, ys_i):
            S.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="2.5" fill="{col}" stroke="#FFFFFF" stroke-width="0.6"/>')
        S.append(f'<text x="{lx_i}" y="{ys_i[-1] + dy_l:.1f}" text-anchor="end" fill="{col}" font-size="6.8" font-weight="800">{lbl}</text>')
    S.append(f'<text x="431" y="204" text-anchor="middle" fill="{P["muted"]}" font-size="6.9" font-style="italic">High r ≠ useful shared space</text>')

    # =========================================================================
    # PANEL B (Top-Mid, x=516..976, y=8..224): Cross-Cohort W1 Shift + RMS-z + PR
    # =========================================================================
    S.append(el_card(516, 8, 460, 216, rx=9))
    S.append(el_panel_header(528, 18, "B", "Cross-Cohort Penultimate Shift & Geometry", "CinC → UCDDB W₁ (Med/Mean/P90), RMS-z, and Participation Ratio (PR)", P["blue"]))

    sh = wp1["e3_128hz_cross_cohort_shift"]
    arms_b = ["ev_eeg_c4", "ev_eeg-resp", "ev_ecg", "ev_eeg-ecg", "ev_chest"]
    lbls_b = ["EEG (C4)", "EEG+Resp", "ECG", "EEG+ECG", "Chest Belt"]
    pbb = PlotBox(592, 68, 224, 118, (0.0, 1.02), (-0.55, 4.55))
    S.append(draw_axes_grid(
        pbb,
        xticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=list(range(5)),
        ytick_labels=lbls_b,
        invert_y=True,
        grid_x=True,
        grid_y=False,
        xlabel="Wasserstein-1 (W₁) & RMS-z Shift",
        xlabel_dy=23,
        tick_fs=7.8,
        label_fs=8.2,
    ))
    # Low shift corridor
    S.append(f'<rect x="{pbb.sx(0):.1f}" y="{pbb.y0:.1f}" width="{pbb.sx(0.30) - pbb.sx(0):.1f}" height="{pbb.h:.1f}" fill="{P["tint_teal"]}" fill-opacity="0.55"/>')
    S.append(f'<text x="{pbb.sx(0.15):.1f}" y="{pbb.y1 - 6:.1f}" text-anchor="middle" fill="{P["teal"]}" font-size="7.0" font-weight="800">Low shift</text>')

    # Legend inside top-right
    S.append(f'<circle cx="644" cy="57.5" r="3.4" fill="{P["navy"]}"/>')
    S.append(f'<text x="650" y="60.2" fill="{P["ink_soft"]}" font-size="7.1" font-weight="600">Mean W₁</text>')
    S.append(f'<rect x="692" y="54.5" width="5.8" height="5.8" transform="rotate(45 694.9 57.4)" fill="{P["coral"]}"/>')
    S.append(f'<text x="702" y="60.2" fill="{P["ink_soft"]}" font-size="7.1" font-weight="600">P90 W₁</text>')
    S.append(f'<circle cx="740" cy="57.5" r="3.2" fill="#FFFFFF" stroke="{P["plum"]}" stroke-width="1.3"/>')
    S.append(f'<text x="747" y="60.2" fill="{P["ink_soft"]}" font-size="7.1" font-weight="600">RMS-z</text>')

    for i, a in enumerate(arms_b):
        py = pbb.sy_inv(i)
        wm = sh[a]["wasserstein_mean"]
        wmed = sh[a]["wasserstein_median"]
        wp90 = sh[a]["wasserstein_p90"]
        rmsz = sh[a]["mean_shift_rms_z"]
        col_bar = P["coral"] if i == 4 else P["sky"]
        # Range capsule median -> p90
        S.append(f'<line x1="{pbb.sx(wmed):.1f}" y1="{py:.1f}" x2="{pbb.sx(wp90):.1f}" y2="{py:.1f}" stroke="{col_bar}" stroke-width="5.2" stroke-opacity="0.55" stroke-linecap="round"/>')
        S.append(f'<circle cx="{pbb.sx(rmsz):.1f}" cy="{py:.1f}" r="3.5" fill="#FFFFFF" stroke="{P["plum"]}" stroke-width="1.35"/>')
        S.append(f'<circle cx="{pbb.sx(wm):.1f}" cy="{py:.1f}" r="4.2" fill="{P["navy"]}" stroke="#FFFFFF" stroke-width="0.95"/>')
        S.append(f'<rect x="{pbb.sx(wp90) - 3.3:.1f}" y="{py - 3.3:.1f}" width="6.6" height="6.6" transform="rotate(45 {pbb.sx(wp90):.1f} {py:.1f})" fill="{P["coral"]}" stroke="#FFFFFF" stroke-width="0.8"/>')
        S.append(f'<text x="{pbb.sx(wmed) - 5.5:.1f}" y="{py + 2.8:.1f}" text-anchor="end" fill="{P["navy"]}" font-size="7.3" font-weight="800">{wm:.2f}</text>')
        S.append(f'<text x="{pbb.sx(wp90) + 6.0:.1f}" y="{py + 2.8:.1f}" text-anchor="start" fill="{P["coral"]}" font-size="7.3" font-weight="700">{wp90:.2f}</text>')
    S.append(el_pill(716, 155.5, 76, 14.0, "2.2× belt shift", P["tint_coral"], P["coral"], P["coral"], 0.65, fs=6.9))

    # Right Integrated PR Column inside Panel B (CinC vs UCDDB PR)
    S.append(f'<rect x="830" y="50" width="136" height="162" rx="6.5" fill="#F8FAFC" stroke="{P["light_border"]}" stroke-width="0.8"/>')
    S.append(f'<text x="898" y="62.5" text-anchor="middle" fill="{P["ink"]}" font-size="7.6" font-weight="800">Eff. Dim. PR</text>')
    S.append(f'<rect x="854" y="66.5" width="7" height="4.5" rx="1.5" fill="{P["navy"]}"/>')
    S.append(f'<text x="864" y="71.2" fill="{P["navy"]}" font-size="6.4" font-weight="700">CinC</text>')
    S.append(f'<rect x="896" y="66.5" width="7" height="4.5" rx="1.5" fill="{P["teal"]}"/>')
    S.append(f'<text x="906" y="71.2" fill="{P["teal"]}" font-size="6.4" font-weight="700">UCDDB</text>')
    for i, a in enumerate(arms_b):
        py = pbb.sy_inv(i)
        pr_c = sh[a]["cinc_geom"]["participation_ratio"]
        pr_u = sh[a]["ucddb_geom"]["participation_ratio"]
        w_max = 76.0
        S.append(f'<rect x="840" y="{py - 5.8:.1f}" width="{pr_c / 9.0 * w_max:.1f}" height="4.8" rx="2.2" fill="{P["navy"]}"/>')
        S.append(f'<rect x="840" y="{py + 0.4:.1f}" width="{pr_u / 9.0 * w_max:.1f}" height="4.8" rx="2.2" fill="{P["teal"]}" fill-opacity="0.82"/>')
        S.append(f'<text x="921" y="{py + 2.4:.1f}" fill="{P["ink_soft"]}" font-size="7.0" font-weight="700">{pr_c:.1f}/{pr_u:.1f}</text>')
    # Footer geometry summary across timescales
    g1 = wp1["geometry"]["e2_1hz"]
    ga1 = wp1["geometry"]["a1_30s"]
    S.append(f'<line x1="838" y1="184" x2="958" y2="184" stroke="{P["light_border"]}" stroke-width="0.7"/>')
    S.append(f'<text x="898" y="195" text-anchor="middle" fill="{P["muted"]}" font-size="6.7" font-weight="700">1 Hz: Uni {g1["uni_63"]["participation_ratio"]:.1f} · Cpl {g1["coupling_60"]["participation_ratio"]:.1f}</text>')
    S.append(f'<text x="898" y="205" text-anchor="middle" fill="{P["muted"]}" font-size="6.7">30 s A1: R {ga1["resp"]["participation_ratio"]:.0f} · E {ga1["eeg"]["participation_ratio"]:.0f} · C {ga1["ecg"]["participation_ratio"]:.0f}</text>')

    # =========================================================================
    # PANEL C (Top-Right, x=986..1432, y=8..224): 20-Shift Null KDE & Redundancy
    # =========================================================================
    S.append(el_card(986, 8, 446, 216, rx=9))
    S.append(el_panel_header(998, 18, "C", "Association ≠ Unique Value (UCDDB 1 Hz)", "20-shift circular surrogate null vs. real coupling & Uni+DFA", P["plum"]))

    ms = wp2["multishift_20_ucddb"]
    e2u = ucd_loso["e2_1hz_loso"]
    u_rho = e2u["uni_dfa_rho"]["full_est"]
    ur_rho = e2u["uni_plus_real_rho"]["full_est"]
    d_cpl = e2u["delta_cpl_over_uni"]["full_est"]

    pbc = PlotBox(1038, 56, 378, 130, (-0.52, 3.62), (-0.36, 1.32))
    S.append(draw_axes_grid(
        pbc,
        xticks=[0, 1, 2, 3],
        xtick_labels=["20-Shift\nNull KDE", "Real Cpl\nOnly", "Uni+DFA\n(63-d)", "Uni+DFA\n+Cpl (123-d)"],
        yticks=[-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        grid_x=False,
        grid_y=True,
        ylabel="UCDDB AHI Spearman ρ",
        ylabel_dx=34,
        tick_fs=7.7,
        label_fs=8.2,
    ))
    S.append(f'<line x1="{pbc.x0:.1f}" y1="{pbc.sy(0):.1f}" x2="{pbc.x1:.1f}" y2="{pbc.sy(0):.1f}" stroke="{P["ink"]}" stroke-width="0.9"/>')

    # Column 0: Smooth vertical violin/KDE of 20-shift circular null!
    yv = np.linspace(ms["null_min"] - 0.04, ms["null_max"] + 0.04, 80)
    dens = np.exp(-0.5 * ((yv - ms["null_mean"]) / ms["null_sd"]) ** 2)
    dens = dens / dens.max() * 0.34
    x0_c = pbc.sx(0.0)
    right_pts = [(pbc.sx(float(d)), pbc.sy(float(y))) for y, d in zip(yv, dens)]
    left_pts = [(pbc.sx(-float(d)), pbc.sy(float(y))) for y, d in zip(yv[::-1], dens[::-1])]
    v_path = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in right_pts + left_pts) + " Z"
    S.append(f'<path d="{v_path}" fill="url(#area-slate)" stroke="{P["slate"]}" stroke-width="1.15"/>')
    # Min/Max ticks and Mean±SD bar
    S.append(f'<line x1="{x0_c - 12:.1f}" y1="{pbc.sy(ms["null_max"]):.1f}" x2="{x0_c + 12:.1f}" y2="{pbc.sy(ms["null_max"]):.1f}" stroke="{P["ink_soft"]}" stroke-width="1.1" stroke-dasharray="2.5,2"/>')
    S.append(f'<line x1="{x0_c - 12:.1f}" y1="{pbc.sy(ms["null_min"]):.1f}" x2="{x0_c + 12:.1f}" y2="{pbc.sy(ms["null_min"]):.1f}" stroke="{P["ink_soft"]}" stroke-width="1.1" stroke-dasharray="2.5,2"/>')
    S.append(f'<line x1="{x0_c:.1f}" y1="{pbc.sy(ms["null_mean"] - ms["null_sd"]):.1f}" x2="{x0_c:.1f}" y2="{pbc.sy(ms["null_mean"] + ms["null_sd"]):.1f}" stroke="{P["ink"]}" stroke-width="2.4"/>')
    S.append(f'<circle cx="{x0_c:.1f}" cy="{pbc.sy(ms["null_mean"]):.1f}" r="3.6" fill="{P["ink"]}" stroke="#FFFFFF" stroke-width="1.0"/>')
    S.append(f'<text x="{x0_c:.1f}" y="{pbc.sy(ms["null_max"]) - 5:.1f}" text-anchor="middle" fill="{P["muted"]}" font-size="7.1" font-weight="700">max {ms["null_max"]:.2f}</text>')

    # Columns 1, 2, 3: Sleek gradient rounded bars
    bars_c = [
        (1, ms["rho_real"], "url(#bar-plum)", P["plum"], f"{ms['rho_real']:.3f}"),
        (2, u_rho,          "url(#bar-navy)", P["navy"], f"{u_rho:.3f}"),
        (3, ur_rho,         "url(#bar-coral)", P["coral"], f"{ur_rho:.3f}"),
    ]
    bw_c = 44.0
    for idx, val, fill_g, col, txt in bars_c:
        bx = pbc.sx(idx) - bw_c / 2
        by = pbc.sy(val)
        bh = pbc.sy(0) - by
        S.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_c}" height="{bh:.1f}" rx="4.5" fill="{fill_g}" filter="url(#shadow-sm)"/>')
        S.append(f'<text x="{pbc.sx(idx):.1f}" y="{by - 4.5:.1f}" text-anchor="middle" fill="{col}" font-size="8.1" font-weight="800">{txt}</text>')

    # Callout badges inside Panel C (zero overlap with bar labels!)
    S.append(f'<rect x="1082" y="64" width="122" height="20" rx="5" fill="{P["tint_plum"]}" stroke="{P["plum"]}" stroke-width="0.7"/>')
    S.append(f'<text x="1143" y="77" text-anchor="middle" fill="{P["plum"]}" font-size="7.2" font-weight="800">p<tspan dy="1.8" font-size="5.6">emp</tspan><tspan dy="-1.8"> = {ms["p_empirical"]:.3f} (beats 20/20)</tspan></text>')
    S.append(el_bezier_arrow(1156, 85, pbc.sx(1), pbc.sy(ms["rho_real"]) - 16, P["plum"], "arr-plum", sw=1.15))

    # Drop bracket clearly ABOVE 0.898 and 0.869 labels
    y_brk = pbc.sy(1.09)
    S.append(f'<path d="M {pbc.sx(2):.1f} {y_brk + 7:.1f} L {pbc.sx(2):.1f} {y_brk:.1f} L {pbc.sx(3):.1f} {y_brk:.1f} L {pbc.sx(3):.1f} {y_brk + 7:.1f}" fill="none" stroke="{P["coral"]}" stroke-width="1.2"/>')
    S.append(el_pill((pbc.sx(2) + pbc.sx(3)) / 2 - 56, y_brk - 18, 112, 15.5, f"Δ = {d_cpl:+.3f} (25/25 < 0)", P["tint_coral"], P["coral"], P["coral"], 0.7, fs=7.0, rx=4.5))

    # =========================================================================
    # PANEL D (Bottom-Left, x=8..792, y=234..448): ALL 6 MMI-PID Pairs + 100% Proportional Bar
    # =========================================================================
    S.append(el_card(8, 234, 784, 214, rx=9))
    S.append(el_panel_header(20, 244, "D", "Cross-Validated MMI-PID Across All Six Task × Timescale Regimes", "Added Unique(M₂) & Synergy bits (95% subject bootstrap CI) with top proportional redundancy breakdown", P["teal"]))

    pid = wp2["mmi_pid"]
    pid_items = [
        ("State 30 s\n+Resp",      pid["state_30s_staging_A1"]["EEG_vs_Resp"],           False),
        ("State 30 s\n+ECG",       pid["state_30s_staging_A1"]["EEG_vs_ECG"],            False),
        ("Evt 30 s\n+Resp ★",      pid["event_30s_detection_A1"]["EEG_vs_Resp"],         True),
        ("Evt 128 Hz\n+ECG",       pid["event_30s_128hz_E3_cinc"]["EEG_vs_ECG"],         False),
        ("1 Hz CinC\n+Cpl",        pid["event_burden_1hz_cinc"]["UniDFA_vs_Coupling"],   False),
        ("1 Hz UCDDB\n+Cpl",       pid["event_burden_1hz_ucddb_zs"]["UniDFA_vs_Coupling"], False),
    ]
    pbd = PlotBox(72, 309, 700, 101, (-0.52, 5.52), (-0.095, 0.068))
    S.append(draw_axes_grid(
        pbd,
        xticks=list(range(6)),
        xtick_labels=[it[0] for it in pid_items],
        yticks=[-0.08, -0.04, 0.00, 0.04],
        grid_x=False,
        grid_y=True,
        ylabel="Added Info (bits, 95% CI)",
        ylabel_dx=42,
        tick_fs=7.7,
        label_fs=8.2,
    ))
    # Highlight Evt 30s +Resp column
    S.append(f'<rect x="{pbd.sx(1.52):.1f}" y="{pbd.y0:.1f}" width="{pbd.sx(2.48) - pbd.sx(1.52):.1f}" height="{pbd.h:.1f}" fill="{P["tint_teal"]}" fill-opacity="0.65"/>')
    S.append(f'<line x1="{pbd.x0:.1f}" y1="{pbd.sy(0):.1f}" x2="{pbd.x1:.1f}" y2="{pbd.sy(0):.1f}" stroke="{P["ink"]}" stroke-width="0.95"/>')

    # Legend top-right of Panel D
    S.append(f'<rect x="524" y="248" width="9" height="9" rx="2" fill="url(#bar-teal)"/>')
    S.append(f'<text x="537" y="256" fill="{P["ink_soft"]}" font-size="7.6" font-weight="700">Unique(M₂)</text>')
    S.append(f'<rect x="598" y="248" width="9" height="9" rx="2" fill="url(#bar-plum)"/>')
    S.append(f'<text x="611" y="256" fill="{P["ink_soft"]}" font-size="7.6" font-weight="700">Synergy</text>')
    S.append(f'<rect x="658" y="248" width="9" height="9" rx="2" fill="{P["coral"]}" fill-opacity="0.72"/>')
    S.append(f'<text x="671" y="256" fill="{P["ink_soft"]}" font-size="7.6" font-weight="700">Redundant % of M₂</text>')

    y0_px = pbd.sy(0.0)
    bw_d = 26.0
    for i, (_, d, is_pos) in enumerate(pid_items):
        cx = pbd.sx(i)
        u2 = d["unique_M2_bits"]
        u2_lo, u2_hi = d["unique_M2_ci95"]
        syn = d["synergy_bits"]
        syn_lo, syn_hi = d["synergy_ci95"]
        rf = d["M2_redundant_frac"] * 100.0
        im1 = d["I_M1_bits"]

        # Top proportional redundancy ribbon bar (cleanly spaced below subtitle)
        bar_w_top = 86.0
        bx_top = cx - bar_w_top / 2
        red_w = bar_w_top * (rf / 100.0)
        S.append(f'<rect x="{bx_top:.1f}" y="289" width="{bar_w_top}" height="9.5" rx="4" fill="{P["tint_teal"]}" stroke="{P["border"]}" stroke-width="0.6"/>')
        if red_w > 0.5:
            S.append(f'<rect x="{bx_top:.1f}" y="289" width="{red_w:.1f}" height="9.5" rx="4" fill="{P["coral"]}" fill-opacity="0.78"/>')
        if bar_w_top - red_w > 1.0:
            S.append(f'<rect x="{bx_top + red_w:.1f}" y="289" width="{bar_w_top - red_w:.1f}" height="9.5" rx="3" fill="{P["teal"]}"/>')
        badge_c = P["teal"] if is_pos else P["coral"]
        S.append(f'<text x="{cx:.1f}" y="285" text-anchor="middle" fill="{badge_c}" font-size="7.3" font-weight="800">Red {rf:.1f}% · I(M₁)={im1:.2f}</text>')

        # Unique(M2) bar + CI whisker (label cleanly ABOVE upper CI cap so whisker never crosses text!)
        yu = pbd.sy(u2)
        wlo = pbd.sy(max(-0.092, u2_lo))
        whi = pbd.sy(min(0.064, u2_hi))
        if abs(u2) > 1e-4:
            S.append(f'<rect x="{cx - bw_d - 2:.1f}" y="{min(yu, y0_px):.1f}" width="{bw_d}" height="{abs(y0_px - yu):.1f}" rx="3.5" fill="url(#bar-teal)"/>')
            S.append(f'<text x="{cx - bw_d / 2 - 2:.1f}" y="{min(yu, y0_px, whi) - 4.5:.1f}" text-anchor="middle" fill="{P["teal"]}" font-size="7.2" font-weight="800">{u2:+.3f}</text>')
        if abs(whi - wlo) > 1.5:
            ux = cx - bw_d / 2 - 2
            S.append(f'<line x1="{ux:.1f}" y1="{whi:.1f}" x2="{ux:.1f}" y2="{wlo:.1f}" stroke="{P["ink"]}" stroke-width="1.05"/>')
            S.append(f'<line x1="{ux - 3:.1f}" y1="{whi:.1f}" x2="{ux + 3:.1f}" y2="{whi:.1f}" stroke="{P["ink"]}" stroke-width="1.05"/>')
            S.append(f'<line x1="{ux - 3:.1f}" y1="{wlo:.1f}" x2="{ux + 3:.1f}" y2="{wlo:.1f}" stroke="{P["ink"]}" stroke-width="1.05"/>')

        # Synergy bar
        ys = pbd.sy(max(-0.090, syn))
        if abs(syn) > 1e-4:
            S.append(f'<rect x="{cx + 2:.1f}" y="{min(ys, y0_px):.1f}" width="{bw_d}" height="{abs(y0_px - ys):.1f}" rx="3.5" fill="url(#bar-plum)"/>')
        slo = pbd.sy(max(-0.092, syn_lo))
        shi = pbd.sy(min(0.064, syn_hi))
        sx_w = cx + 2 + bw_d / 2
        S.append(f'<line x1="{sx_w:.1f}" y1="{shi:.1f}" x2="{sx_w:.1f}" y2="{slo:.1f}" stroke="{P["ink"]}" stroke-width="1.05"/>')
        S.append(f'<line x1="{sx_w - 3:.1f}" y1="{shi:.1f}" x2="{sx_w + 3:.1f}" y2="{shi:.1f}" stroke="{P["ink"]}" stroke-width="1.05"/>')
        S.append(f'<line x1="{sx_w - 3:.1f}" y1="{slo:.1f}" x2="{sx_w + 3:.1f}" y2="{slo:.1f}" stroke="{P["ink"]}" stroke-width="1.05"/>')
        if is_pos:
            S.append(f'<text x="{sx_w:.1f}" y="{shi - 4:.1f}" text-anchor="middle" fill="{P["plum"]}" font-size="7.2" font-weight="800">{syn:+.3f}</text>')

    # =========================================================================
    # PANEL E (Bottom-Right, x=802..1432, y=234..448): 128 Hz Matched-Retrain Controls
    # =========================================================================
    S.append(el_card(802, 234, 630, 214, rx=9))
    S.append(el_panel_header(814, 244, "E", "128 Hz Hyperparameter-Matched Retrain Confound Controls", "Raw 3-seed baseline vs. >1 Hz HP EEG & zero-EDR pure-RR ECG across 4 clinical metrics", P["coral"]))

    # Load exact raw 3-seed UCDDB means directly from osa_e4_ucddb.json & fw_cross_dataset_loso.json
    e4_u = _load("osa_e4_ucddb.json")["part_a_e3_zero_shot"]

    def _u3_mean(prefix: str, field: str) -> float:
        vals = []
        for sd in (0, 1, 2):
            k = f"{prefix}_seed{sd}"
            if k in e4_u:
                if field == "auroc":
                    vals.append(e4_u[k]["epoch_ge15s"]["auroc"])
                elif field == "rho":
                    vals.append(e4_u[k]["bottom_up_ahi"]["full"]["spearman_ahi_tst"])
                elif field == "au15":
                    vals.append(e4_u[k]["bottom_up_ahi"]["full"]["auroc_tst_ge15"])
        return float(np.mean(vals))

    arms_e = ret["arms"]
    e3_raw_ucd = ucd_loso["e3_128hz_loso"]
    e3_cut = ucd_loso["e3_ahi_cutoff_sensitivity"]
    # Exact matched pairs: (Label, Raw [CinC AUC, UCD AUC, UCD rho, UCD AU15], Clean [CinC AUC, UCD AUC, UCD rho, UCD AU15], tag, col)
    pairs_e = [
        (
            "EEG (C4) → >1 Hz HP",
            [0.857, _u3_mean("ev_eeg_c4", "auroc"), e3_raw_ucd["ev_eeg_c4"]["ahi_rho"]["full_est"], e3_cut["ev_eeg_c4"]["auroc_ge15"]],
            [arms_e["ev_eeg_c4_hp1_seed0"]["cinc_test"]["epoch_auroc"], arms_e["ev_eeg_c4_hp1_seed0"]["ucddb_zero_shot"]["epoch_auroc"],
             arms_e["ev_eeg_c4_hp1_seed0"]["ucddb_zero_shot"]["full_ahi_rho"], arms_e["ev_eeg_c4_hp1_seed0"]["ucddb_zero_shot"]["full_au15"]],
            "Intact (no <1 Hz leak)",
            P["teal"],
        ),
        (
            "ECG → Pure-RR (No EDR)",
            [0.750, _u3_mean("ev_ecg", "auroc"), _u3_mean("ev_ecg", "rho"), _u3_mean("ev_ecg", "au15")],
            [arms_e["ev_ecg_noedr_seed0"]["cinc_test"]["epoch_auroc"], arms_e["ev_ecg_noedr_seed0"]["ucddb_zero_shot"]["epoch_auroc"],
             arms_e["ev_ecg_noedr_seed0"]["ucddb_zero_shot"]["full_ahi_rho"], arms_e["ev_ecg_noedr_seed0"]["ucddb_zero_shot"]["full_au15"]],
            "−51% UCD ρ (EDR role)",
            P["coral"],
        ),
        (
            "EEG+ECG → Clean Both",
            [0.852, _u3_mean("ev_eeg-ecg", "auroc"), e3_raw_ucd["ev_eeg-ecg"]["ahi_rho"]["full_est"], e3_cut["ev_eeg-ecg"]["auroc_ge15"]],
            [arms_e["ev_eeg-ecg_hp1_noedr_seed0"]["cinc_test"]["epoch_auroc"], arms_e["ev_eeg-ecg_hp1_noedr_seed0"]["ucddb_zero_shot"]["epoch_auroc"],
             arms_e["ev_eeg-ecg_hp1_noedr_seed0"]["ucddb_zero_shot"]["full_ahi_rho"], arms_e["ev_eeg-ecg_hp1_noedr_seed0"]["ucddb_zero_shot"]["full_au15"]],
            f"Desat ρ = {arms_e['ev_eeg-ecg_hp1_noedr_seed0']['ucddb_zero_shot']['full_desat_rho']:.3f} ✓",
            P["navy"],
        ),
    ]
    metric_names = ["CinC AUC", "UCD AUC", "UCD AHI ρ", "UCD AUROC₁₅"]

    # Render as 3 crisp horizontal multi-metric slope-dumbbell strips (high density, zero overlap!)
    # Legend top-right
    S.append(f'<circle cx="1220" cy="254" r="3.6" fill="#FFFFFF" stroke="{P["slate"]}" stroke-width="1.5"/>')
    S.append(f'<text x="1228" y="257" fill="{P["ink_soft"]}" font-size="7.4" font-weight="700">Raw 3-seed</text>')
    S.append(f'<circle cx="1294" cy="254" r="3.8" fill="{P["teal"]}"/>')
    S.append(f'<text x="1302" y="257" fill="{P["ink_soft"]}" font-size="7.4" font-weight="700">Clean Matched-Retrain</text>')

    # 4 sub-columns across x = 948..1416 (each width ~108 px, scale 0.15..0.95)
    col_xs = [954, 1070, 1186, 1302]
    col_w = 104.0
    for ci, mname in enumerate(metric_names):
        cx0 = col_xs[ci]
        S.append(f'<text x="{cx0 + col_w / 2:.1f}" y="280" text-anchor="middle" fill="{P["ink"]}" font-size="8.0" font-weight="800">{esc(mname)}</text>')
        S.append(f'<rect x="{cx0}" y="286" width="{col_w}" height="128" rx="4" fill="#FAFBFD" stroke="{P["light_border"]}" stroke-width="0.7"/>')
        # Tick guides at 0.3, 0.6, 0.9
        for tk in (0.3, 0.6, 0.9):
            tx = cx0 + (tk - 0.15) / 0.80 * col_w
            S.append(f'<line x1="{tx:.1f}" y1="286" x2="{tx:.1f}" y2="414" stroke="{P["grid"]}" stroke-width="0.7" stroke-dasharray="2,2"/>')
            S.append(f'<text x="{tx:.1f}" y="425" text-anchor="middle" fill="{P["muted"]}" font-size="7.1">{tk:.1f}</text>')

    row_ys = [308, 350, 392]
    for ri, (rlbl, raw_vals, cln_vals, note, rcol) in enumerate(pairs_e):
        ry = row_ys[ri]
        S.append(f'<text x="944" y="{ry - 2}" text-anchor="end" fill="{rcol}" font-size="8.0" font-weight="800">{esc(rlbl)}</text>')
        S.append(f'<text x="944" y="{ry + 10}" text-anchor="end" fill="{P["muted"]}" font-size="6.9" font-weight="600">{esc(note)}</text>')
        for ci, (rv, cv) in enumerate(zip(raw_vals, cln_vals)):
            cx0 = col_xs[ci]
            x_r = cx0 + (rv - 0.15) / 0.80 * col_w
            x_c = cx0 + (cv - 0.15) / 0.80 * col_w
            delta = cv - rv
            dcol = P["coral"] if delta < -0.05 else P["teal"]
            # Connecting arrow/bar
            S.append(f'<line x1="{x_r:.1f}" y1="{ry:.1f}" x2="{x_c:.1f}" y2="{ry:.1f}" stroke="{dcol}" stroke-width="2.6" stroke-linecap="round"/>')
            S.append(f'<circle cx="{x_r:.1f}" cy="{ry:.1f}" r="3.6" fill="#FFFFFF" stroke="{P["slate"]}" stroke-width="1.4"/>')
            S.append(f'<circle cx="{x_c:.1f}" cy="{ry:.1f}" r="4.0" fill="{rcol}" stroke="#FFFFFF" stroke-width="0.9"/>')
            # Clean numeric label above
            S.append(f'<text x="{(x_r + x_c) / 2:.1f}" y="{ry - 7.5:.1f}" text-anchor="middle" fill="{rcol}" font-size="7.1" font-weight="800">{cv:.3f}</text>')
            if abs(delta) >= 0.035:
                d_str = f"({delta:+.2f})".replace("-", "−")
                S.append(f'<text x="{(x_r + x_c) / 2:.1f}" y="{ry + 13.5:.1f}" text-anchor="middle" fill="{dcol}" font-size="6.7" font-weight="700">{d_str}</text>')

    S.append(f'<text x="1182" y="440" text-anchor="middle" fill="{P["muted"]}" font-size="7.4" font-weight="600">Score Scale (0.15 – 0.95) · Strictly Matched AdamW Recipe (reload Δ &lt; 10⁻⁴)</text>')

    export_vector_figure("\n".join(S), 14.4, 4.55, OUT, "fig2_representation_and_redundancy")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    print("Studio Part 1 (Fig 1 & Fig 2) complete.")
