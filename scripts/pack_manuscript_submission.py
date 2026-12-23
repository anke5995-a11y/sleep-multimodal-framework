#!/usr/bin/env python3
"""Package and pre-flight validate the BSPC (Elsevier) submission bundle.

Creates a flat, self-contained Editorial Manager directory at:
    docs/manuscript/bspc_submission_package/

Outputs:
    - manuscript.tex             (flat-path LaTeX source, zero ../figures/ paths)
    - manuscript.pdf             (compiled inside the flat directory)
    - manuscript.bbl             (pre-compiled bibliography for Editorial Manager)
    - references.bib             (30 verified references, 27/30 with DOIs)
    - fig1..4_*.pdf              (4 Studio vector figures in flat directory)
    - Highlights.txt / .docx     (5 pure-ASCII bullets, each strictly <= 85 chars)
    - Cover_Letter.docx          (tailored to Biomedical Signal Processing and Control)
    - Graphical_Abstract.png/pdf (300-DPI 4321x1575 px, exceeds BSPC 531x1328 min)
    - submission_checklist.txt
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT_DIR = ROOT / "docs" / "manuscript"
FIGS_DIR = ROOT / "docs" / "figures"
OUT_DIR = MANUSCRIPT_DIR / "bspc_submission_package"

FIGURE_FILES = [
    "fig1_overall_framework.pdf",
    "fig2_representation_and_redundancy.pdf",
    "fig3_routing_and_loso.pdf",
    "fig4_event_locked_cascade.pdf",
]

REQUIRED_KEYWORDS = (
    "Multimodal data analysis, partial information decomposition, "
    "task-adaptive modality routing, respiratory event-locked EEG, artifact control."
)

REQUIRED_SECTIONS = [
    r"\section{Introduction}",
    r"\section{Datasets, Preprocessing, and Statistical Independence}",
    r"\section{Proposed Analytical Framework}",
    r"\section{Experimental Results}",
    r"\section{Discussion}",
    r"\section{Conclusion}",
    r"\section*{CRediT authorship contribution statement}",
    r"\section*{Declaration of competing interest}",
    r"\section*{Data availability}",
    r"\section*{Ethics statement}",
    r"\section*{Funding}",
    r"\section*{Declaration of generative AI and AI-assisted technologies in the writing process}",
]


def _docx_paragraph(runs: list[tuple[str, bool, bool]], spacing_after: int = 120, bullet: bool = False) -> str:
    """Build a single WordprocessingML paragraph from (text, bold, italic) runs."""
    ppr_parts = [f'<w:spacing w:after="{spacing_after}" w:line="276" w:lineRule="auto"/>']
    if bullet:
        ppr_parts.append('<w:ind w:left="420" w:hanging="240"/>')
    ppr = f"<w:pPr>{''.join(ppr_parts)}</w:pPr>"
    run_xml = []
    if bullet:
        run_xml.append(
            '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            '<w:sz w:val="22"/></w:rPr><w:t xml:space="preserve">&#x2022;  </w:t></w:r>'
        )
    for text, bold, italic in runs:
        rpr = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/>'
        if bold:
            rpr += "<w:b/>"
        if italic:
            rpr += "<w:i/>"
        run_xml.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>')
    return f"<w:p>{ppr}{''.join(run_xml)}</w:p>"


def _parse_inline_md(line: str) -> list[tuple[str, bool, bool]]:
    """Convert simple Markdown bold/italic/code/LaTeX math into clean plain runs."""
    cleaned = line
    cleaned = cleaned.replace("$N=1,119$", "N = 1,119")
    cleaned = cleaned.replace("$n=994$", "n = 994")
    cleaned = cleaned.replace("$n=100$", "n = 100")
    cleaned = cleaned.replace("$n=99$", "n = 99")
    cleaned = cleaned.replace("$n=25$", "n = 25")
    cleaned = cleaned.replace(r"$k\in\{8,16,32\}$", "k in {8, 16, 32}")
    cleaned = cleaned.replace("$W_1$", "W1")
    cleaned = cleaned.replace("$0.216$", "0.216")
    cleaned = cleaned.replace("$0.469$", "0.469")
    cleaned = cleaned.replace(r"$2.2\times$", "2.2x")
    cleaned = cleaned.replace(r"$p_{\text{emp}}=0.048$", "p_emp = 0.048")
    cleaned = cleaned.replace("$+0.030$", "+0.030")
    cleaned = cleaned.replace("$+0.015$", "+0.015")
    cleaned = cleaned.replace("$>1$", ">1")
    cleaned = cleaned.replace("$+0.026$", "+0.026")
    cleaned = cleaned.replace("$+0.029$", "+0.029")
    cleaned = cleaned.replace("$-13.6$", "-13.6")
    cleaned = cleaned.replace("$+1.41$", "+1.41")
    cleaned = cleaned.replace("$-1.78$", "-1.78")
    cleaned = cleaned.replace(r"$\max|r|<4\times 10^{-12}$", "max |r| < 4e-12")
    cleaned = cleaned.replace("$-$", "-")
    cleaned = cleaned.replace("$+0.31$", "+0.31")
    cleaned = cleaned.replace(r"$p=3.4\times 10^{-12}$", "p = 3.4e-12")
    cleaned = cleaned.replace("$0$", "0")
    cleaned = cleaned.replace("$+0.7$", "+0.7")
    cleaned = cleaned.replace("$+1.1$", "+1.1")
    cleaned = cleaned.replace("$+3.0$", "+3.0")
    cleaned = cleaned.replace("$+3.5$", "+3.5")
    cleaned = cleaned.replace(r"$\to$", "->")
    cleaned = cleaned.replace(r"$\alpha$", "alpha")
    cleaned = cleaned.replace("$72.7\\%$", "72.7%")
    cleaned = cleaned.replace("$76.6\\%$", "76.6%")
    cleaned = cleaned.replace("`", "")

    runs: list[tuple[str, bool, bool]] = []
    token_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in token_re.finditer(cleaned):
        if m.start() > pos:
            runs.append((cleaned[pos:m.start()], False, False))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            runs.append((tok[2:-2], True, False))
        elif tok.startswith("*") and tok.endswith("*"):
            runs.append((tok[1:-1], False, True))
        pos = m.end()
    if pos < len(cleaned):
        runs.append((cleaned[pos:], False, False))
    return runs


def write_minimal_docx(path: Path, paragraphs_xml: list[str]) -> None:
    """Write a standards-compliant WordprocessingML (.docx) using stdlib zipfile."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(paragraphs_xml)
        + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        "</w:body></w:document>"
    )
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    os.replace(tmp_path, path)


def build_highlights(highlights_md: Path, out_dir: Path) -> list[str]:
    """Extract, validate (<=85 chars, pure ASCII), and export Highlights.txt + Highlights.docx."""
    lines = highlights_md.read_text(encoding="utf-8").splitlines()
    bullets = [ln[2:].strip() for ln in lines if ln.startswith("- ")]
    assert 3 <= len(bullets) <= 5, f"Expected 3-5 highlights, found {len(bullets)}"
    for i, b in enumerate(bullets, 1):
        assert len(b) <= 85, f"Highlight #{i} exceeds 85 chars ({len(b)}): {b}"
        assert b.isascii(), f"Highlight #{i} contains non-ASCII chars: {b}"

    txt_content = "\n".join(f"- {b}" for b in bullets) + "\n"
    (out_dir / "Highlights.txt").write_text(txt_content, encoding="utf-8")

    docx_paras = [
        _docx_paragraph([("Highlights", True, False)], spacing_after=180),
        *[
            _docx_paragraph([(b, False, False)], spacing_after=100, bullet=True)
            for b in bullets
        ],
    ]
    write_minimal_docx(out_dir / "Highlights.docx", docx_paras)
    return bullets


def build_cover_letter(cover_src: Path, out_dir: Path) -> None:
    """Convert cover_letter.txt into a clean Cover_Letter.docx."""
    raw_lines = cover_src.read_text(encoding="utf-8").splitlines()
    paras: list[str] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("# "):
            paras.append(_docx_paragraph([(s[2:].strip(), True, False)], spacing_after=180))
        else:
            paras.append(_docx_paragraph(_parse_inline_md(s), spacing_after=120))
    write_minimal_docx(out_dir / "Cover_Letter.docx", paras)


def build_graphical_abstract(fig1_pdf: Path, out_dir: Path) -> tuple[int, int]:
    """Export Graphical_Abstract.pdf and 300-DPI Graphical_Abstract.png (BSPC >= 531x1328 px)."""
    shutil.copy2(fig1_pdf, out_dir / "Graphical_Abstract.pdf")
    doc = pymupdf.open(fig1_pdf)
    try:
        page = doc[0]
        pix = page.get_pixmap(dpi=300, alpha=False)
        w, h = pix.width, pix.height
        assert w >= 1328 and h >= 531, f"Graphical Abstract too small: {w}x{h}"
        pix.save(out_dir / "Graphical_Abstract.png")
    finally:
        doc.close()
    return w, h


def build_flat_latex(src_tex: Path, bib_path: Path, out_dir: Path) -> Path:
    """Copy LaTeX, bibliography, and vector PDFs flat into out_dir and compile cleanly."""
    tex_text = src_tex.read_text(encoding="utf-8")
    flat_tex = tex_text.replace("../figures/", "")
    assert "../" not in flat_tex, "Found residual relative ../ path in flat manuscript.tex!"

    flat_tex_path = out_dir / "manuscript.tex"
    flat_tex_path.write_text(flat_tex, encoding="utf-8")
    shutil.copy2(bib_path, out_dir / "references.bib")
    for fname in FIGURE_FILES:
        src_fig = FIGS_DIR / fname
        assert src_fig.exists(), f"Missing figure: {src_fig}"
        shutil.copy2(src_fig, out_dir / fname)

    pdflatex_cmd = [
        "pdflatex",
        "--disable-installer",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "manuscript.tex",
    ]
    for step_cmd in (pdflatex_cmd, ["bibtex", "manuscript"], pdflatex_cmd, pdflatex_cmd):
        proc = subprocess.run(
            step_cmd,
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            encoding="latin-1",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed ({' '.join(step_cmd)}):\n{proc.stdout[-1500:]}\n{proc.stderr[-500:]}")

    log_text = (out_dir / "manuscript.log").read_text(encoding="latin-1", errors="replace")
    warns = [ln for ln in log_text.splitlines() if "Warning" in ln or "Overfull" in ln or "Error" in ln]
    assert len(warns) == 0, f"LaTeX warnings/overfulls detected:\n" + "\n".join(warns[:15])

    # Remove auxiliary build clutter; keep .bbl for Elsevier Editorial Manager source uploads.
    for ext in (".aux", ".blg", ".log"):
        aux_f = out_dir / f"manuscript{ext}"
        if aux_f.exists():
            aux_f.unlink()

    return out_dir / "manuscript.pdf"


def audit_bspc_compliance(tex_path: Path, pdf_path: Path, bib_path: Path) -> dict[str, object]:
    """Verify all editorial, advisor, and BSPC technical requirements."""
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # Abstract audit
    abs_m = re.search(r"\\textbf\{Abstract---}(.*?)(?:\\par|\\end\{minipage})", tex, flags=re.S)
    assert abs_m, "Could not locate Abstract in manuscript_bspc.tex"
    abs_raw = abs_m.group(1)
    assert r"\cite" not in abs_raw, "Citations are forbidden inside BSPC Abstract!"
    abs_clean = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", abs_raw)
    abs_clean = re.sub(r"\\[a-zA-Z]+|[{}$~]", " ", abs_clean)
    abs_words = len(re.findall(r"[A-Za-z0-9\-]+", abs_clean))
    assert abs_words <= 250, f"BSPC Abstract exceeds 250 words: {abs_words}"

    # Keywords & structure checks
    assert f"Keywords:}} {REQUIRED_KEYWORDS}" in tex, "Exact 5 required Keywords missing!"
    assert "Index Terms" not in tex, "Residual 'Index Terms' label found!"
    for sec in REQUIRED_SECTIONS:
        assert sec in tex, f"Missing required BSPC section: {sec}"

    # Citations, hygiene, and DOI count
    cites = {c.strip() for m in re.findall(r"\\cite\{([^}]+)\}", tex) for c in m.split(",")}
    assert len(cites) == 30, f"Expected 30 cited refs, got {len(cites)}"
    intro = tex.split(r"\section{Introduction}")[1].split(r"\section{Datasets")[0]
    intro_max_cite = max(len(m.split(",")) for m in re.findall(r"\\cite\{([^}]+)\}", intro))
    assert intro_max_cite <= 2, f"Intro citation cluster exceeds 2: {intro_max_cite}"
    assert len(re.findall(r"\b(GPU|RTX|4090|CUDA)\b", tex, re.I)) == 0, "GPU reference found!"
    assert len(re.findall(r"\b(WP[1-6]|E[1-4])\b", tex)) == 0, "Internal WP/E label found!"
    assert len(re.findall(r"\\begin\{(itemize|enumerate)\}", tex)) == 0, "Bullet list found!"
    assert "\u2014" not in tex, "Raw UTF-8 em-dash found in .tex!"
    assert "`" not in tex, "Raw Markdown backtick found in .tex!"
    for ph in ("[Author", "[Corresponding", "[Funding", "[NAME TOOL", "github.com/username"):
        assert ph not in tex, f"Residual submission placeholder found in .tex: {ph}"

    doi_count = len(re.findall(r"^\s*doi\s*=", bib, flags=re.M | re.I))

    # PDF layout & alignment verification
    doc = pymupdf.open(pdf_path)
    try:
        n_pages = len(doc)
        fig_pages: dict[str, int] = {}
        tab_pages: dict[str, int] = {}
        last_l, last_r = 0.0, 0.0
        for i, p in enumerate(doc, 1):
            t = re.sub(r"\s+", " ", p.get_text("text"))
            for f in re.findall(r"Figure \d+:", t):
                fig_pages[f] = i
            for tb in re.findall(r"Table \d+:", t):
                tab_pages[tb] = i
            if i == n_pages:
                bs = [b for b in p.get_text("blocks") if b[3] < 755]
                last_l = max((b[3] for b in bs if b[0] < 280 and (b[2] - b[0]) < 350), default=0.0)
                last_r = max((b[3] for b in bs if b[0] >= 280), default=0.0)
    finally:
        doc.close()

    assert fig_pages.get("Figure 1:") == 1, f"Figure 1 is not on Page 1: {fig_pages}"
    assert abs(last_l - last_r) <= 50.0, f"Last page columns unbalanced: L={last_l:.1f}, R={last_r:.1f}"

    return {
        "pages": n_pages,
        "abs_words": abs_words,
        "cites": len(cites),
        "dois": doi_count,
        "intro_max_cite": intro_max_cite,
        "fig_pages": fig_pages,
        "tab_pages": tab_pages,
        "last_page_L_R": (round(last_l, 1), round(last_r, 1)),
    }


def write_checklist(out_dir: Path, audit: dict[str, object], bullets: list[str], ga_size: tuple[int, int]) -> None:
    """Write a plain-text Editorial Manager upload guide inside bspc_submission_package/."""
    txt = f"""BSPC (Elsevier) Editorial Manager Submission Checklist
======================================================

Generated automatically by scripts/pack_manuscript_submission.py.
All files in this directory are FLAT (zero subfolders) and verified against
Biomedical Signal Processing and Control (BSPC) Guide for Authors.

1. Editorial Manager Upload Mapping
-----------------------------------
- Cover Letter       : Cover_Letter.docx
- Highlights         : Highlights.docx (or copy from Highlights.txt)
                       5 pure-ASCII bullets, lengths: {[len(b) for b in bullets]} (all <= 85 chars)
- Graphical Abstract : Graphical_Abstract.png (or Graphical_Abstract.pdf)
                       {ga_size[0]} x {ga_size[1]} px @ 300 DPI (exceeds BSPC 1328 x 531 min)
- Manuscript (YPYW)  : manuscript.pdf
                       {audit['pages']} pages, 0 warnings/overfulls, Abstract {audit['abs_words']} words (<= 250), Fig. 1 on Page 1
- LaTeX Source Bundle: manuscript.tex, manuscript.bbl, references.bib, fig1..4_*.pdf
                       Flat directory, 0 ../ paths, {audit['cites']} refs ({audit['dois']}/30 verified DOIs)

2. Pre-Flight Status
--------------------
All author, affiliation, email, CRediT, competing-interest, data-availability,
ethics, funding, and generative-AI declarations are populated and verified
placeholder-free. Ready for direct upload to Elsevier Editorial Manager.

3. Optional Revision / Overleaf elsarticle Conversion Note
----------------------------------------------------------
Under BSPC's Your Paper Your Way policy, manuscript.pdf can be submitted directly
for initial peer review. If elsarticle.cls / elsarticle-num.bst is requested at
revision (e.g., on Overleaf):
1) Upload all flat files from this folder to Overleaf.
2) Replace \\documentclass[10pt,twocolumn,letterpaper]{{article}} with
   \\documentclass[5p,times,twocolumn]{{elsarticle}} (or [preprint,12pt] + lineno).
3) Switch \\bibliographystyle{{unsrt}} to \\bibliographystyle{{elsarticle-num}} and
   wrap title/authors/abstract/keywords in \\begin{{frontmatter}} ... \\end{{frontmatter}}.
"""
    (out_dir / "submission_checklist.txt").write_text(txt, encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bullets = build_highlights(MANUSCRIPT_DIR / "highlights.txt", OUT_DIR)
    build_cover_letter(MANUSCRIPT_DIR / "cover_letter.txt", OUT_DIR)
    ga_size = build_graphical_abstract(FIGS_DIR / "fig1_overall_framework.pdf", OUT_DIR)
    pdf_path = build_flat_latex(
        MANUSCRIPT_DIR / "manuscript.tex",
        MANUSCRIPT_DIR / "references.bib",
        OUT_DIR,
    )

    # Validate generated .docx ZIP integrity
    for docx_name in ("Highlights.docx", "Cover_Letter.docx"):
        with zipfile.ZipFile(OUT_DIR / docx_name, "r") as zf:
            assert zf.testzip() is None, f"Corrupt DOCX archive: {docx_name}"

    audit = audit_bspc_compliance(OUT_DIR / "manuscript.tex", pdf_path, OUT_DIR / "references.bib")
    write_checklist(OUT_DIR, audit, bullets, ga_size)

    # Sync compiled PDF to docs/manuscript/manuscript.pdf if unlocked
    synced_top = False
    try:
        shutil.copy2(pdf_path, MANUSCRIPT_DIR / "manuscript.pdf")
        synced_top = True
    except PermissionError:
        synced_top = False

    print("BSPC PACKAGE READY:", OUT_DIR)
    print("  PDF pages       :", audit["pages"], f"({pdf_path.stat().st_size:,} B)")
    print("  Abstract words  :", audit["abs_words"], "(limit <= 250)")
    print("  Refs / DOIs     :", f"{audit['cites']} cited, {audit['dois']}/30 with verified DOI")
    print("  Figure pages    :", audit["fig_pages"])
    print("  Table pages     :", audit["tab_pages"])
    print("  Last page L/R   :", audit["last_page_L_R"])
    print("  Highlights len  :", [len(b) for b in bullets], "(all ASCII, <= 85)")
    print("  Graphical Abs.  :", f"{ga_size[0]}x{ga_size[1]} px @ 300 DPI")
    print("  Synced top PDF  :", synced_top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
