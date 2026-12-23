#!/usr/bin/env python3
"""Publication-grade HTML5/SVG2 + Headless Chrome Vector-PDF Studio Engine.

Combines:
  - Deterministic Python scientific compute (NumPy/SciPy splines, KDEs,
    600-DPI thin-plate spherical-spline cortical scalp topomaps)
  - Precision SVG2 vector primitives (multi-stop linear/radial gradients,
    ambient feDropShadow depth, cubic Bezier Sankey ribbons, tabular typography)
  - Headless Google Chrome/Edge exact-canvas PDF export (100% crisp vector text
    & paths, zero raster blur on axes/curves/labels) + 300-DPI PNG export.
"""
from __future__ import annotations

import base64
import html
import io
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from scipy.interpolate import Rbf

# ---------------------------------------------------------------------------
# Unified Nature Biomedical Engineering / NeurIPS Editorial Palette
# ---------------------------------------------------------------------------
PALETTE = {
    "navy": "#143656",
    "navy_mid": "#1F4E79",
    "blue": "#2B6CB0",
    "sky": "#4FA3D1",
    "teal": "#0F766E",
    "teal_bright": "#14B8A6",
    "mint": "#2CA58D",
    "coral": "#C84B31",
    "coral_soft": "#E06D53",
    "plum": "#6B3FA0",
    "plum_soft": "#8B5CF6",
    "amber": "#B7791F",
    "amber_bright": "#D97706",
    "slate": "#64748B",
    "ink": "#0F172A",
    "ink_soft": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "light_border": "#E2E8F0",
    "grid": "#E6ECF2",
    "card_bg": "#FFFFFF",
    "canvas_tint": "#F8FAFC",
    "tint_navy": "#EAF2FA",
    "tint_teal": "#E6F6F4",
    "tint_coral": "#FCECE8",
    "tint_plum": "#F2ECFA",
    "tint_amber": "#FEF5E4",
    "tint_slate": "#F1F5F9",
}

FONT_STACK = "'Segoe UI', 'Arial', 'Helvetica Neue', sans-serif"
MONO_STACK = "'Cascadia Mono', 'Consolas', monospace"


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    for name in ("chrome", "chromium", "msedge", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("No Chromium/Chrome/Edge executable found for vector PDF export.")


def svg_base_defs() -> str:
    """Shared SVG gradients, drop shadows, arrowheads, and subtle hatch patterns."""
    return """
  <defs>
    <!-- Soft editorial card drop shadows -->
    <filter id="shadow-sm" x="-8%" y="-8%" width="120%" height="124%">
      <feDropShadow dx="0" dy="1.8" stdDeviation="2.4" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <filter id="shadow-md" x="-10%" y="-10%" width="124%" height="128%">
      <feDropShadow dx="0" dy="3.0" stdDeviation="4.2" flood-color="#0F172A" flood-opacity="0.10"/>
    </filter>
    <filter id="glow-teal" x="-25%" y="-25%" width="150%" height="150%">
      <feDropShadow dx="0" dy="0" stdDeviation="2.5" flood-color="#0F766E" flood-opacity="0.32"/>
    </filter>
    <filter id="glow-navy" x="-25%" y="-25%" width="150%" height="150%">
      <feDropShadow dx="0" dy="0" stdDeviation="2.5" flood-color="#143656" flood-opacity="0.28"/>
    </filter>

    <!-- Stage Header Gradients -->
    <linearGradient id="grad-navy" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0F2942"/>
      <stop offset="100%" stop-color="#215382"/>
    </linearGradient>
    <linearGradient id="grad-plum" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#552D85"/>
      <stop offset="100%" stop-color="#7E4FB8"/>
    </linearGradient>
    <linearGradient id="grad-amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#9A5B13"/>
      <stop offset="100%" stop-color="#C98223"/>
    </linearGradient>
    <linearGradient id="grad-teal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0B5D56"/>
      <stop offset="100%" stop-color="#148F84"/>
    </linearGradient>
    <linearGradient id="grad-coral" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#A63822"/>
      <stop offset="100%" stop-color="#D95B42"/>
    </linearGradient>

    <!-- Vertical Area Fills for Data Curves -->
    <linearGradient id="area-navy" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#143656" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="#143656" stop-opacity="0.01"/>
    </linearGradient>
    <linearGradient id="area-teal" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0F766E" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="#0F766E" stop-opacity="0.01"/>
    </linearGradient>
    <linearGradient id="area-coral" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#C84B31" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#C84B31" stop-opacity="0.01"/>
    </linearGradient>
    <linearGradient id="area-plum" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#6B3FA0" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#6B3FA0" stop-opacity="0.01"/>
    </linearGradient>
    <linearGradient id="area-slate" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#64748B" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#64748B" stop-opacity="0.03"/>
    </linearGradient>

    <!-- Translucent Horizontal Sankey Ribbon Gradients -->
    <linearGradient id="flow-navy" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#143656" stop-opacity="0.20"/>
      <stop offset="50%" stop-color="#2B6CB0" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#143656" stop-opacity="0.28"/>
    </linearGradient>
    <linearGradient id="flow-plum" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#6B3FA0" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#6B3FA0" stop-opacity="0.28"/>
    </linearGradient>
    <linearGradient id="flow-teal" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0F766E" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#0F766E" stop-opacity="0.28"/>
    </linearGradient>
    <linearGradient id="flow-amber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#B7791F" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#B7791F" stop-opacity="0.28"/>
    </linearGradient>

    <!-- Subtle Vertical Bar Gradients -->
    <linearGradient id="bar-navy" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1E4E7A"/>
      <stop offset="100%" stop-color="#112E4A"/>
    </linearGradient>
    <linearGradient id="bar-teal" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#15998E"/>
      <stop offset="100%" stop-color="#0B615A"/>
    </linearGradient>
    <linearGradient id="bar-coral" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#DC5E44"/>
      <stop offset="100%" stop-color="#B03A22"/>
    </linearGradient>
    <linearGradient id="bar-plum" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#8352BD"/>
      <stop offset="100%" stop-color="#5B318D"/>
    </linearGradient>
    <linearGradient id="bar-sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#60B2DE"/>
      <stop offset="100%" stop-color="#3586B5"/>
    </linearGradient>
    <linearGradient id="bar-slate" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#94A3B8"/>
      <stop offset="100%" stop-color="#64748B"/>
    </linearGradient>

    <!-- Brain Dipole Radial Gradient -->
    <radialGradient id="brain-frontal-glow" cx="50%" cy="28%" r="52%">
      <stop offset="0%" stop-color="#2B6CB0" stop-opacity="0.34"/>
      <stop offset="55%" stop-color="#4FA3D1" stop-opacity="0.12"/>
      <stop offset="100%" stop-color="#EAF2FA" stop-opacity="0.02"/>
    </radialGradient>

    <!-- Crisp Panel Surface Gradient -->
    <linearGradient id="card-subtle" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="#FAFBFD"/>
    </linearGradient>

    <!-- Subtle Diagonal Hatch Pattern -->
    <pattern id="hatch-slate" width="6" height="6" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="6" stroke="#94A3B8" stroke-width="1.2" stroke-opacity="0.28"/>
    </pattern>

    <!-- Arrowhead Markers -->
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#143656"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#0F766E"/>
    </marker>
    <marker id="arr-coral" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#C84B31"/>
    </marker>
    <marker id="arr-plum" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#6B3FA0"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#B7791F"/>
    </marker>
    <marker id="arr-muted" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#64748B"/>
    </marker>
  </defs>
"""


def build_html_document(svg_body: str, width_in: float, height_in: float, vb_w: float, vb_h: float) -> str:
    """Wrap an SVG body in a zero-margin exact-page HTML5 document for Chrome PDF export."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: {width_in}in {height_in}in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: {width_in}in;
    height: {height_in}in;
    overflow: hidden;
    background: #FFFFFF;
    font-family: {FONT_STACK};
    -webkit-font-smoothing: antialiased;
  }}
  svg {{
    display: block;
    width: {width_in}in;
    height: {height_in}in;
    font-family: {FONT_STACK};
  }}
  text {{
    font-family: {FONT_STACK};
    font-variant-numeric: tabular-nums;
  }}
  .mono {{
    font-family: {MONO_STACK};
  }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{vb_w}" height="{vb_h}" viewBox="0 0 {vb_w} {vb_h}">
{svg_base_defs()}
  <rect x="0" y="0" width="{vb_w}" height="{vb_h}" fill="#FFFFFF"/>
{svg_body}
</svg>
</body>
</html>
"""


def export_vector_figure(
    svg_body: str,
    width_in: float,
    height_in: float,
    out_dir: Path,
    stem: str,
    dpi: int = 300,
    scale_px_per_in: float = 100.0,
) -> tuple[Path, Path]:
    """Compile HTML5/SVG2 into exact 1-page Vector PDF via Chrome + high-DPI PNG via PyMuPDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = out_dir / "html_src"
    src_dir.mkdir(parents=True, exist_ok=True)

    vb_w = round(width_in * scale_px_per_in, 2)
    vb_h = round(height_in * scale_px_per_in, 2)
    html_str = build_html_document(svg_body, width_in, height_in, vb_w, vb_h)

    html_path = src_dir / f"{stem}.html"
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    tmp_pdf = out_dir / f"{stem}.tmp.pdf"

    html_path.write_text(html_str, encoding="utf-8")

    browser = find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--allow-file-access-from-files",
        f"--print-to-pdf={tmp_pdf}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if res.returncode != 0 or not tmp_pdf.exists():
        raise RuntimeError(f"Headless Chrome PDF export failed for {stem}: rc={res.returncode}\n{res.stderr}")

    # Verify single-page PDF and render crisp inspection PNG
    doc = pymupdf.open(tmp_pdf)
    try:
        if len(doc) != 1:
            # Keep only page 1 cleanly if Chrome appended a 1-px blank overflow page
            out_doc = pymupdf.open()
            out_doc.insert_pdf(doc, from_page=0, to_page=0)
            out_doc.save(pdf_path)
            out_doc.close()
        else:
            doc.close()
            os.replace(tmp_pdf, pdf_path)
            doc = pymupdf.open(pdf_path)
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
        pix.save(png_path)
    finally:
        doc.close()
        if tmp_pdf.exists():
            tmp_pdf.unlink(missing_ok=True)

    print(f"Studio exported {stem}.pdf ({pdf_path.stat().st_size:,} B) + {stem}.png ({dpi} dpi)")
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Precision SVG Drawing Helpers
# ---------------------------------------------------------------------------
def el_card(
    x: float,
    y: float,
    w: float,
    h: float,
    rx: float = 9.0,
    fill: str = "url(#card-subtle)",
    stroke: str = "#DCE4EE",
    sw: float = 0.9,
    shadow: str = "url(#shadow-sm)",
) -> str:
    flt = f' filter="{shadow}"' if shadow else ""
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"{flt}/>'


def el_pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fill: str,
    tc: str,
    stroke: str = "none",
    sw: float = 0.0,
    fs: float = 8.6,
    fw: str = "700",
    rx: float | None = None,
    shadow: str = "",
) -> str:
    r = h / 2.0 if rx is None else rx
    flt = f' filter="{shadow}"' if shadow else ""
    parts = [
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"{flt}/>'
    ]
    if text:
        parts.append(
            f'<text x="{x + w / 2:.2f}" y="{y + h / 2 + fs * 0.34:.2f}" text-anchor="middle" '
            f'fill="{tc}" font-size="{fs:.2f}" font-weight="{fw}">{esc(text)}</text>'
        )
    return "\n".join(parts)


def el_panel_header(
    x: float,
    y: float,
    letter: str,
    title: str,
    subtitle: str = "",
    badge_bg: str = PALETTE["navy"],
    title_fs: float = 11.4,
) -> str:
    """Nature / Cell style panel header with crisp letter badge + bold title + muted subtitle."""
    bw = 18.0
    bh = 17.5
    parts = [
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{bh:.2f}" rx="4.2" fill="{badge_bg}"/>',
        f'<text x="{x + bw / 2:.2f}" y="{y + 12.6:.2f}" text-anchor="middle" fill="#FFFFFF" font-size="10.8" font-weight="800">{esc(letter)}</text>',
        f'<text x="{x + bw + 6.5:.2f}" y="{y + 12.6:.2f}" text-anchor="start" fill="{PALETTE["ink"]}" font-size="{title_fs:.2f}" font-weight="700">{esc(title)}</text>',
    ]
    if subtitle:
        parts.append(
            f'<text x="{x + bw + 6.5:.2f}" y="{y + 24.0:.2f}" text-anchor="start" fill="{PALETTE["muted"]}" font-size="8.4" font-weight="500">{esc(subtitle)}</text>'
        )
    return "\n".join(parts)


def el_bezier_ribbon(
    x0: float,
    y0_top: float,
    y0_bot: float,
    x1: float,
    y1_top: float,
    y1_bot: float,
    fill: str,
    opacity: float = 1.0,
) -> str:
    """Smooth horizontal cubic Bezier Sankey/alluvial ribbon."""
    xm = (x0 + x1) / 2.0
    d = (
        f"M {x0:.2f} {y0_top:.2f} "
        f"C {xm:.2f} {y0_top:.2f}, {xm:.2f} {y1_top:.2f}, {x1:.2f} {y1_top:.2f} "
        f"L {x1:.2f} {y1_bot:.2f} "
        f"C {xm:.2f} {y1_bot:.2f}, {xm:.2f} {y0_bot:.2f}, {x0:.2f} {y0_bot:.2f} Z"
    )
    return f'<path d="{d}" fill="{fill}" fill-opacity="{opacity:.3f}"/>'


def el_bezier_arrow(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    stroke: str,
    marker_id: str,
    sw: float = 1.6,
    dash: str = "",
    curve_bias: float = 0.45,
) -> str:
    cx0 = x0 + (x1 - x0) * curve_bias
    cx1 = x1 - (x1 - x0) * curve_bias
    da = f' stroke-dasharray="{dash}"' if dash else ""
    d = f"M {x0:.2f} {y0:.2f} C {cx0:.2f} {y0:.2f}, {cx1:.2f} {y1:.2f}, {x1:.2f} {y1:.2f}"
    return f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw:.2f}"{da} marker-end="url(#{marker_id})"/>'


def polyline_path(xs: Sequence[float], ys: Sequence[float]) -> str:
    if len(xs) == 0:
        return ""
    cmds = [f"M {xs[0]:.2f} {ys[0]:.2f}"]
    for x, y in zip(xs[1:], ys[1:]):
        cmds.append(f"L {x:.2f} {y:.2f}")
    return " ".join(cmds)


def smooth_catmull_path(xs: Sequence[float], ys: Sequence[float], tension: float = 0.5) -> str:
    """Convert ordered (x, y) coordinates into a smooth cubic Bezier SVG path (Catmull-Rom)."""
    n = len(xs)
    if n < 2:
        return ""
    if n == 2:
        return f"M {xs[0]:.2f} {ys[0]:.2f} L {xs[1]:.2f} {ys[1]:.2f}"
    pts = list(zip(xs, ys))
    cmds = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
    for i in range(n - 1):
        p0 = pts[i - 1] if i > 0 else pts[i]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[i + 2] if i + 2 < n else pts[i + 1]
        c1x = p1[0] + (p2[0] - p0[0]) / 6.0 * tension * 2.0
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0 * tension * 2.0
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0 * tension * 2.0
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0 * tension * 2.0
        cmds.append(f"C {c1x:.2f} {c1y:.2f}, {c2x:.2f} {c2y:.2f}, {p2[0]:.2f} {p2[1]:.2f}")
    return " ".join(cmds)


def area_under_path(xs: Sequence[float], ys: Sequence[float], y_base: float, smooth: bool = True) -> str:
    line = smooth_catmull_path(xs, ys) if smooth else polyline_path(xs, ys)
    return f"{line} L {xs[-1]:.2f} {y_base:.2f} L {xs[0]:.2f} {y_base:.2f} Z"


def cmap_hex(cmap_name: str, val_01: float) -> str:
    rgba = plt.get_cmap(cmap_name)(float(np.clip(val_01, 0.0, 1.0)))
    return mpl.colors.to_hex(rgba)


# ---------------------------------------------------------------------------
# Coordinate Mapper for Precision Vector Plots
# ---------------------------------------------------------------------------
class PlotBox:
    def __init__(self, x0: float, y0: float, w: float, h: float, xlim: tuple[float, float], ylim: tuple[float, float]):
        self.x0 = x0
        self.y0 = y0
        self.w = w
        self.h = h
        self.xmin, self.xmax = xlim
        self.ymin, self.ymax = ylim

    @property
    def x1(self) -> float:
        return self.x0 + self.w

    @property
    def y1(self) -> float:
        return self.y0 + self.h

    def sx(self, v: float) -> float:
        return self.x0 + (v - self.xmin) / (self.xmax - self.xmin) * self.w

    def sy(self, v: float) -> float:
        # Standard math axis: ymin at bottom (y1), ymax at top (y0)
        return self.y1 - (v - self.ymin) / (self.ymax - self.ymin) * self.h

    def sy_inv(self, v: float) -> float:
        # Top-down axis: ymin at top (y0), ymax at bottom (y1)
        return self.y0 + (v - self.ymin) / (self.ymax - self.ymin) * self.h


def draw_axes_grid(
    pb: PlotBox,
    xticks: Sequence[float] | None = None,
    xtick_labels: Sequence[str] | None = None,
    yticks: Sequence[float] | None = None,
    ytick_labels: Sequence[str] | None = None,
    invert_y: bool = False,
    grid_x: bool = True,
    grid_y: bool = True,
    xlabel: str = "",
    ylabel: str = "",
    xlabel_dy: float = 24.0,
    ylabel_dx: float = 34.0,
    tick_fs: float = 8.2,
    label_fs: float = 8.8,
) -> str:
    parts: list[str] = []
    # Subtle plot backdrop
    parts.append(
        f'<rect x="{pb.x0:.2f}" y="{pb.y0:.2f}" width="{pb.w:.2f}" height="{pb.h:.2f}" fill="#FAFBFD" rx="3"/>'
    )
    if xticks is not None:
        lbls = xtick_labels if xtick_labels is not None else [f"{t:g}" for t in xticks]
        for t, lbl in zip(xticks, lbls):
            px = pb.sx(t)
            if grid_x:
                parts.append(
                    f'<line x1="{px:.2f}" y1="{pb.y0:.2f}" x2="{px:.2f}" y2="{pb.y1:.2f}" '
                    f'stroke="{PALETTE["grid"]}" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>'
                )
            parts.append(
                f'<line x1="{px:.2f}" y1="{pb.y1:.2f}" x2="{px:.2f}" y2="{pb.y1 + 3.5:.2f}" stroke="{PALETTE["muted"]}" stroke-width="0.8"/>'
            )
            for li, line in enumerate(str(lbl).split("\n")):
                parts.append(
                    f'<text x="{px:.2f}" y="{pb.y1 + 12.2 + li * 9.5:.2f}" text-anchor="middle" '
                    f'fill="{PALETTE["ink_soft"]}" font-size="{tick_fs:.2f}" font-weight="500">{esc(line)}</text>'
                )
    if yticks is not None:
        lbls = ytick_labels if ytick_labels is not None else [f"{t:g}" for t in yticks]
        for t, lbl in zip(yticks, lbls):
            py = pb.sy_inv(t) if invert_y else pb.sy(t)
            if grid_y:
                parts.append(
                    f'<line x1="{pb.x0:.2f}" y1="{py:.2f}" x2="{pb.x1:.2f}" y2="{py:.2f}" '
                    f'stroke="{PALETTE["grid"]}" stroke-width="0.75" stroke-dasharray="2.5,2.5"/>'
                )
            parts.append(
                f'<line x1="{pb.x0 - 3.5:.2f}" y1="{py:.2f}" x2="{pb.x0:.2f}" y2="{py:.2f}" stroke="{PALETTE["muted"]}" stroke-width="0.8"/>'
            )
            lines = str(lbl).split("\n")
            y_start = py + 3.0 - (len(lines) - 1) * 4.5
            for li, line in enumerate(lines):
                parts.append(
                    f'<text x="{pb.x0 - 6.0:.2f}" y="{y_start + li * 9.4:.2f}" text-anchor="end" '
                    f'fill="{PALETTE["ink_soft"]}" font-size="{tick_fs:.2f}" font-weight="500">{esc(line)}</text>'
                )
    # Crisp L-shaped publication spines
    parts.append(
        f'<path d="M {pb.x0:.2f} {pb.y0:.2f} L {pb.x0:.2f} {pb.y1:.2f} L {pb.x1:.2f} {pb.y1:.2f}" '
        f'fill="none" stroke="{PALETTE["muted"]}" stroke-width="0.95"/>'
    )
    if xlabel:
        parts.append(
            f'<text x="{pb.x0 + pb.w / 2:.2f}" y="{pb.y1 + xlabel_dy:.2f}" text-anchor="middle" '
            f'fill="{PALETTE["ink"]}" font-size="{label_fs:.2f}" font-weight="600">{esc(xlabel)}</text>'
        )
    if ylabel:
        ym = pb.y0 + pb.h / 2
        lx = pb.x0 - ylabel_dx
        parts.append(
            f'<text x="{lx:.2f}" y="{ym:.2f}" text-anchor="middle" fill="{PALETTE["ink"]}" '
            f'font-size="{label_fs:.2f}" font-weight="600" transform="rotate(-90 {lx:.2f} {ym:.2f})">{esc(ylabel)}</text>'
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Scientific 600-DPI 2D Interpolated Cortical Scalp Topomap Generator
# ---------------------------------------------------------------------------
ELECTRODE_2D = {
    "F3": (-0.35, 0.39),
    "F4": (0.35, 0.39),
    "C3": (-0.45, 0.00),
    "C4": (0.45, 0.00),
    "O1": (-0.33, -0.43),
    "O2": (0.33, -0.43),
}


def render_scalp_topomap_svg(
    cx: float,
    cy: float,
    radius: float,
    values: dict[str, float],
    cmap_name: str,
    vmin: float,
    vmax: float,
    title: str,
    unit: str,
    clip_id: str,
    n_levels: int = 9,
    fmt: str = "{:.2f}",
    show_cbar: bool = True,
    show_values_on_head: bool = False,
) -> str:
    """Render a genuine 600-DPI thin-plate-spline cortical scalp topomap embedded cleanly inside vector SVG."""
    # Compute smooth thin-plate RBF field over [-1.05, 1.05]^2
    names = ["F3", "F4", "C3", "C4", "O1", "O2"]
    ex = np.array([ELECTRODE_2D[n][0] for n in names], dtype=float)
    ey = np.array([ELECTRODE_2D[n][1] for n in names], dtype=float)
    ez = np.array([values[n] for n in names], dtype=float)
    rbf = Rbf(ex, ey, ez, function="thin_plate", smooth=0.05)

    grid_n = 280
    gx = np.linspace(-1.02, 1.02, grid_n)
    gy = np.linspace(-1.02, 1.02, grid_n)
    GX, GY = np.meshgrid(gx, gy)
    GZ = np.clip(rbf(GX, GY), vmin, vmax)
    mask = (GX ** 2 + GY ** 2) > 1.005

    # Render crisp RGBA PNG with iso-contour lines directly onto transparent canvas
    fig = plt.figure(figsize=(2.4, 2.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.axis("off")
    GZ_masked = np.ma.array(GZ, mask=mask)
    ax.imshow(
        GZ_masked,
        origin="lower",
        extent=(-1.02, 1.02, -1.02, 1.02),
        cmap=cmap_name,
        vmin=vmin,
        vmax=vmax,
        interpolation="bicubic",
    )
    levels = np.linspace(vmin, vmax, n_levels)
    ax.contour(GX, GY, GZ_masked, levels=levels, colors="#0F172A", linewidths=0.55, alpha=0.32)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, transparent=True)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Assemble crisp vector anatomy (ears, nose, skull outline, electrode halos, labels, colorbar)
    R = radius
    parts: list[str] = []
    # Title
    parts.append(
        f'<text x="{cx:.2f}" y="{cy - R - 13.5:.2f}" text-anchor="middle" fill="{PALETTE["ink"]}" font-size="8.9" font-weight="700">{esc(title)}</text>'
    )
    # Ears
    ear_w = R * 0.13
    ear_h = R * 0.32
    parts.append(
        f'<ellipse cx="{cx - R - ear_w * 0.35:.2f}" cy="{cy:.2f}" rx="{ear_w:.2f}" ry="{ear_h:.2f}" fill="#F1F5F9" stroke="{PALETTE["ink_soft"]}" stroke-width="1.05"/>'
    )
    parts.append(
        f'<ellipse cx="{cx + R + ear_w * 0.35:.2f}" cy="{cy:.2f}" rx="{ear_w:.2f}" ry="{ear_h:.2f}" fill="#F1F5F9" stroke="{PALETTE["ink_soft"]}" stroke-width="1.05"/>'
    )
    # Nose triangle
    parts.append(
        f'<path d="M {cx - R * 0.17:.2f} {cy - R * 0.96:.2f} Q {cx:.2f} {cy - R * 1.23:.2f} {cx + R * 0.17:.2f} {cy - R * 0.96:.2f} Z" '
        f'fill="#F1F5F9" stroke="{PALETTE["ink_soft"]}" stroke-width="1.05" stroke-linejoin="round"/>'
    )
    # Clipped 600-DPI interpolated scalp heatmap
    parts.append(f'<clipPath id="{clip_id}"><circle cx="{cx:.2f}" cy="{cy:.2f}" r="{R:.2f}"/></clipPath>')
    parts.append(
        f'<image x="{cx - R * 1.02:.2f}" y="{cy - R * 1.02:.2f}" width="{R * 2.04:.2f}" height="{R * 2.04:.2f}" '
        f'clip-path="url(#{clip_id})" href="data:image/png;base64,{b64}"/>'
    )
    # Subtle anatomical midline & central sulcus guides
    parts.append(
        f'<line x1="{cx:.2f}" y1="{cy - R * 0.94:.2f}" x2="{cx:.2f}" y2="{cy + R * 0.94:.2f}" '
        f'stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="0.7" stroke-dasharray="2,2"/>'
    )
    parts.append(
        f'<line x1="{cx - R * 0.94:.2f}" y1="{cy:.2f}" x2="{cx + R * 0.94:.2f}" y2="{cy:.2f}" '
        f'stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="0.7" stroke-dasharray="2,2"/>'
    )
    # Outer skull ring
    parts.append(
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{R:.2f}" fill="none" stroke="{PALETTE["ink"]}" stroke-width="1.35"/>'
    )
    # Glowing electrode nodes + ultra-crisp channel badges
    for n in names:
        dx, dy = ELECTRODE_2D[n]
        px = cx + dx * R
        py = cy - dy * R
        val = values[n]
        norm = (val - vmin) / max(1e-9, vmax - vmin)
        txt_col = "#FFFFFF" if norm > 0.56 else PALETTE["ink"]
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4.0" fill="#FFFFFF" fill-opacity="0.94" stroke="{PALETTE["ink"]}" stroke-width="0.95"/>'
        )
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.0" fill="{cmap_hex(cmap_name, norm)}"/>'
        )
        lbl = f"{n} {fmt.format(val)}" if show_values_on_head else n
        ly = py - 6.8 if dy > 0.1 else (py + 11.2 if dy < -0.1 else py - 6.8)
        parts.append(
            f'<text x="{px:.2f}" y="{ly:.2f}" text-anchor="middle" fill="{txt_col}" '
            f'stroke="{PALETTE["ink"] if txt_col == "#FFFFFF" else "#FFFFFF"}" stroke-width="2.3" paint-order="stroke" '
            f'font-size="7.6" font-weight="800">{lbl}</text>'
        )

    # Vertical sleek vector colorbar to the right
    if show_cbar:
        cb_x = cx + R + ear_w + 8.0
        cb_y = cy - R * 0.78
        cb_w = 7.5
        cb_h = R * 1.56
        grad_id = f"cb-{clip_id}"
        stops = []
        for s_i in range(9):
            frac = s_i / 8.0
            c = cmap_hex(cmap_name, 1.0 - frac)
            stops.append(f'<stop offset="{frac * 100:.0f}%" stop-color="{c}"/>')
        parts.append(f'<defs><linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">{"".join(stops)}</linearGradient></defs>')
        parts.append(
            f'<rect x="{cb_x:.2f}" y="{cb_y:.2f}" width="{cb_w:.2f}" height="{cb_h:.2f}" rx="2.5" '
            f'fill="url(#{grad_id})" stroke="{PALETTE["border"]}" stroke-width="0.6"/>'
        )
        parts.append(
            f'<text x="{cb_x + cb_w + 3.2:.2f}" y="{cb_y + 5.5:.2f}" text-anchor="start" fill="{PALETTE["ink_soft"]}" font-size="7.2" font-weight="600">{fmt.format(vmax)}</text>'
        )
        parts.append(
            f'<text x="{cb_x + cb_w + 3.2:.2f}" y="{cb_y + cb_h / 2 + 2.5:.2f}" text-anchor="start" fill="{PALETTE["muted"]}" font-size="7.0">{fmt.format((vmin + vmax) / 2)}</text>'
        )
        parts.append(
            f'<text x="{cb_x + cb_w + 3.2:.2f}" y="{cb_y + cb_h:.2f}" text-anchor="start" fill="{PALETTE["ink_soft"]}" font-size="7.2" font-weight="600">{fmt.format(vmin)}</text>'
        )
        parts.append(
            f'<text x="{cb_x + cb_w / 2:.2f}" y="{cb_y - 4.5:.2f}" text-anchor="middle" fill="{PALETTE["muted"]}" font-size="7.0" font-weight="700">{esc(unit)}</text>'
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Detailed Anatomical Brain + 10-20 Montage Vector Illustration (for Fig. 1)
# ---------------------------------------------------------------------------
def draw_anatomical_brain_montage(cx: float, cy: float, r: float) -> str:
    """Draw a refined top-down cortical brain + 10-20 6-electrode scalp montage."""
    parts: list[str] = []
    # Ears
    parts.append(
        f'<ellipse cx="{cx - r * 1.03:.2f}" cy="{cy:.2f}" rx="{r * 0.13:.2f}" ry="{r * 0.29:.2f}" fill="#F1F5F9" stroke="{PALETTE["slate"]}" stroke-width="1.05"/>'
    )
    parts.append(
        f'<ellipse cx="{cx + r * 1.03:.2f}" cy="{cy:.2f}" rx="{r * 0.13:.2f}" ry="{r * 0.29:.2f}" fill="#F1F5F9" stroke="{PALETTE["slate"]}" stroke-width="1.05"/>'
    )
    # Nose
    parts.append(
        f'<path d="M {cx - r * 0.17:.2f} {cy - r * 0.95:.2f} Q {cx:.2f} {cy - r * 1.24:.2f} {cx + r * 0.17:.2f} {cy - r * 0.95:.2f} Z" '
        f'fill="#F1F5F9" stroke="{PALETTE["slate"]}" stroke-width="1.05"/>'
    )
    # Head base + frontal radial glow
    parts.append(
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="#FFFFFF" stroke="{PALETTE["navy"]}" stroke-width="1.35" filter="url(#shadow-sm)"/>'
    )
    parts.append(
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r * 0.95:.2f}" fill="url(#brain-frontal-glow)"/>'
    )
    # Stylized left and right cortical hemisphere silhouettes + gyri sulci curves
    for sgn in (-1.0, 1.0):
        # Outer hemisphere contour
        hx0 = cx + sgn * r * 0.05
        hx1 = cx + sgn * r * 0.72
        hx2 = cx + sgn * r * 0.78
        hx3 = cx + sgn * r * 0.52
        parts.append(
            f'<path d="M {hx0:.2f} {cy - r * 0.76:.2f} '
            f'C {hx1:.2f} {cy - r * 0.78:.2f}, {hx2:.2f} {cy - r * 0.24:.2f}, {hx2 * 0.999:.2f} {cy + r * 0.08:.2f} '
            f'C {hx2:.2f} {cy + r * 0.48:.2f}, {hx3:.2f} {cy + r * 0.80:.2f}, {hx0:.2f} {cy + r * 0.74:.2f} Z" '
            f'fill="#EAF2FA" fill-opacity="0.58" stroke="#94B4D1" stroke-width="0.85"/>'
        )
        # Subtle cortical sulci waves
        s1 = (
            f"M {cx + sgn * r * 0.16:.2f} {cy - r * 0.56:.2f} "
            f"Q {cx + sgn * r * 0.42:.2f} {cy - r * 0.44:.2f} {cx + sgn * r * 0.28:.2f} {cy - r * 0.24:.2f}"
        )
        s2 = (
            f"M {cx + sgn * r * 0.18:.2f} {cy - r * 0.05:.2f} "
            f"Q {cx + sgn * r * 0.52:.2f} {cy - r * 0.02:.2f} {cx + sgn * r * 0.46:.2f} {cy + r * 0.22:.2f}"
        )
        s3 = (
            f"M {cx + sgn * r * 0.16:.2f} {cy + r * 0.34:.2f} "
            f"Q {cx + sgn * r * 0.42:.2f} {cy + r * 0.46:.2f} {cx + sgn * r * 0.26:.2f} {cy + r * 0.60:.2f}"
        )
        for sp in (s1, s2, s3):
            parts.append(f'<path d="{sp}" fill="none" stroke="#85A7C9" stroke-width="0.7" stroke-linecap="round" opacity="0.7"/>')

    # Longitudinal fissure
    parts.append(
        f'<line x1="{cx:.2f}" y1="{cy - r * 0.76:.2f}" x2="{cx:.2f}" y2="{cy + r * 0.75:.2f}" stroke="#7B9EC2" stroke-width="0.85" stroke-dasharray="2,1.8"/>'
    )

    # 6 glowing 10-20 electrodes
    elecs = [
        ("F3", -0.36,  0.40, PALETTE["navy"], -2.0, -7.5),
        ("F4",  0.36,  0.40, PALETTE["navy"],  2.0, -7.5),
        ("C3", -0.49,  0.00, PALETTE["blue"], -1.5, 11.5),
        ("C4",  0.49,  0.00, PALETTE["blue"],  1.5, 11.5),
        ("O1", -0.34, -0.47, PALETTE["teal"], -1.5, 11.5),
        ("O2",  0.34, -0.47, PALETTE["teal"],  1.5, 11.5),
    ]
    for name, dx, dy, col, ox, oy in elecs:
        px = cx + dx * r
        py = cy - dy * r
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="6.2" fill="{col}" fill-opacity="0.18"/>')
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="1.15"/>')
        parts.append(
            f'<text x="{px + ox:.2f}" y="{py + oy:.2f}" text-anchor="middle" fill="{col}" font-size="7.2" font-weight="800">{name}</text>'
        )
    return "\n".join(parts)
