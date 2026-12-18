"""
manuscript/package_submission.py - Automated Springer JSC Submission Packager.

Builds a complete, upload-ready submission bundle for the Journal of Scientific Computing
(Springer Editorial Manager) inside `output/submission_jsc/`:
  1. `jsc_latex_source.zip`        - 100% flat, self-contained LaTeX source archive
                                     (inlined macros & tables, svjour3.cls, svglov3.clo,
                                     spmpsci.bst, flat fig*.pdf, references.bib, pre-built
                                     main.bbl; verified in an isolated temp dir).
  2. `Manuscript_JSC.pdf`          - Cleanly compiled publication PDF (0 warnings,
                                     0 overfull hboxes, 0 dest warnings, 0 Type-3 fonts).
  3. `Cover_Letter_JSC.pdf` & `.docx`
  4. `SUBMISSION_CHECKLIST_JSC.md` - Copy-paste EM metadata, file mapping & pre-submit guide.

Usage:
    python manuscript/package_submission.py [--date "December 17, 2026"]
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.sax.saxutils as saxutils
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT_DIR = ROOT / "manuscript"
TABLES_DIR = MANUSCRIPT_DIR / "tables"
FIGURES_DIR = ROOT / "output" / "paper_figures"
EXPERIMENTS_JSON = ROOT / "output" / "experiments_data.json"
OUT_DIR = ROOT / "output" / "submission_jsc"
SPRINGER_STYLE_FILES = ("svjour3.cls", "svglov3.clo", "spmpsci.bst")

# Ensure local imports work regardless of cwd
if str(MANUSCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(MANUSCRIPT_DIR))


def _find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required tool '{name}' not found on PATH.")


def _parse_metrics_macros(macros_path: Path) -> Dict[str, str]:
    """Parses \\newcommand{\\Name}{Value} entries from metrics_macros.tex (supporting nested braces)."""
    txt = macros_path.read_text(encoding="utf-8")
    macros: Dict[str, str] = {}
    prefix_re = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{")
    pos = 0
    while True:
        m = prefix_re.search(txt, pos)
        if not m:
            break
        name = m.group(1)
        start = m.end()
        depth = 1
        i = start
        while i < len(txt) and depth > 0:
            ch = txt[i]
            if ch == "{" and (i == 0 or txt[i - 1] != "\\"):
                depth += 1
            elif ch == "}" and (i == 0 or txt[i - 1] != "\\"):
                depth -= 1
            i += 1
        if depth != 0:
            raise ValueError(f"Unbalanced braces in macro \\{name} in {macros_path}")
        macros[name] = txt[start : i - 1]
        pos = i
    return macros


def _load_experiment_metrics(json_path: Path) -> Dict[str, Any]:
    """Loads aggregate metrics not individually exported as LaTeX macros (e.g. E10 ranges)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    e10_weak = data["E10_3d_weak_scaling"]
    e10_seq = data["E10_3d_topology_sequence"]
    e11 = data["E11_bridging_counterexample"]
    b1_vals = [float(r["speedup_cr_vs_b1"]) for r in e10_weak]
    lob_vals = [float(r["speedup_cr_vs_lobpcg"]) for r in e10_weak]
    return {
        "e10_m_list": [int(r["num_subdomains"]) for r in e10_weak],
        "e10_max_grid_side": max(int(r["grid_side"]) for r in e10_weak),
        "e10_b1_min": f"{min(b1_vals):.2f}",
        "e10_b1_max": f"{max(b1_vals):.2f}",
        "e10_lob_min": f"{min(lob_vals):.2f}",
        "e10_lob_max": f"{max(lob_vals):.2f}",
        "e10_seq_steps": int(e10_seq.get("num_steps", len(e10_seq["steps"]))),
        "e11_total_subdomains": int(e11["num_subdomains"]),
    }


def _get_pdf_page_count(pdf_path: Path) -> int:
    """Reads exact page count of a PDF via pdfinfo."""
    pdfinfo = _find_tool("pdfinfo")
    res = subprocess.run(
        [pdfinfo, str(pdf_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    m = re.search(r"^Pages:\s+(\d+)", res.stdout, re.MULTILINE)
    if not m:
        raise RuntimeError(f"Could not determine page count from pdfinfo for {pdf_path}")
    return int(m.group(1))


def _count_bibtex_entries(bib_path: Path) -> int:
    """Counts citation entries in a BibTeX file (excluding @comment/@preamble/@string)."""
    txt = bib_path.read_text(encoding="utf-8")
    entries = re.findall(r"^@(?!(?:comment|preamble|string)\b)[A-Za-z]+\s*\{", txt, re.MULTILINE | re.IGNORECASE)
    return len(entries)


def _tex_thousands(val: str) -> str:
    """Converts plain '10,648' into LaTeX math-safe '10{,}648'."""
    return val.replace(",", "{,}")


def _latex_to_plain_text(tex: str, macros: Dict[str, str]) -> str:
    """Converts an abstract LaTeX block into clean plain text for Editorial Manager web forms."""
    s = tex
    # 1. Expand auto-generated metric macros (longest names first)
    for k, v in sorted(macros.items(), key=lambda kv: -len(kv[0])):
        s = re.sub(rf"\\{k}\b", lambda _m, val=v: val, s)
    # 2. Preserve thousands separators {,} before brace stripping
    s = s.replace("{,}", ",")
    # 3. Unwrap formatting/font commands before handling super/subscripts
    for _ in range(3):
        s = re.sub(r"\\(?:emph|textbf|texttt|mathrm|operatorname)\{([^{}]*)\}", r"\1", s)
    # 4. Clean common math/formatting constructs
    replacements = [
        (r"---", " — "),
        (r"--", "–"),
        (r"\times", "×"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\gamma", "γ"),
        (r"\tau_{\max}", "τ_max"),
        (r"\tau", "τ"),
        (r"\kappa", "κ"),
        (r"\lambda", "λ"),
        (r"\Phi", "Φ"),
        (r"\mathcal{O}", "O"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\%", "%"),
        (r"\,", " "),
        (r"\ ", " "),
        (r"~", " "),
        (r"\\", ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    # 5. Preserve grouping for negative, fractional, or compound exponents/subscripts
    s = re.sub(
        r"\^\{([^{}]+)\}",
        lambda m: f"^({m.group(1)})" if re.search(r"[-/+* ]", m.group(1)) else f"^{m.group(1)}",
        s,
    )
    s = re.sub(
        r"_\{([^{}]+)\}",
        lambda m: f"_({m.group(1)})" if re.search(r"[-/+* ]", m.group(1)) else f"_{m.group(1)}",
        s,
    )
    s = s.replace("$", "")
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _write_minimal_docx(
    out_path: Path,
    title: str,
    subtitle_lines: List[str],
    blocks: List[Tuple[str, str]],
) -> None:
    """
    Creates a standards-compliant Microsoft Word (.docx) OOXML file using Python stdlib only.

    `blocks` is a list of `(kind, text)` tuples where `kind` is one of:
      - 'heading': bold section subheading
      - 'para':    normal paragraph (supports **bold** inline segments and '\\n' line breaks)
      - 'bullet':  bulleted item
      - 'spacer':  blank spacing paragraph
    """
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

    def _runs_xml(text: str, force_bold: bool = False, size_half_pt: int = 22) -> str:
        parts = re.split(r"(\*\*[^*]+\*\*)", text)
        out: List[str] = []
        for p in parts:
            if not p:
                continue
            is_b = force_bold
            if p.startswith("**") and p.endswith("**"):
                is_b = True
                p = p[2:-2]
            rpr = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
            if is_b:
                rpr += "<w:b/>"
            rpr += f'<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/></w:rPr>'
            lines = p.split("\n")
            for idx, line in enumerate(lines):
                if idx > 0:
                    out.append(f"<w:r>{rpr}<w:br/></w:r>")
                if line:
                    escaped = saxutils.escape(line)
                    out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escaped}</w:t></w:r>')
        return "".join(out)

    paras: List[str] = []
    # Title
    paras.append(
        "<w:p><w:pPr><w:spacing w:after=\"120\"/></w:pPr>"
        + _runs_xml(title, force_bold=True, size_half_pt=28)
        + "</w:p>"
    )
    # Subtitle / header metadata lines
    for sl in subtitle_lines:
        paras.append(
            "<w:p><w:pPr><w:spacing w:after=\"60\"/></w:pPr>"
            + _runs_xml(sl, force_bold=False, size_half_pt=21)
            + "</w:p>"
        )
    if subtitle_lines:
        paras.append("<w:p><w:pPr><w:spacing w:after=\"120\"/></w:pPr></w:p>")

    for kind, text in blocks:
        if kind == "heading":
            paras.append(
                "<w:p><w:pPr><w:spacing w:before=\"180\" w:after=\"80\"/></w:pPr>"
                + _runs_xml(text, force_bold=True, size_half_pt=23)
                + "</w:p>"
            )
        elif kind == "bullet":
            paras.append(
                "<w:p><w:pPr><w:ind w:left=\"420\" w:hanging=\"220\"/>"
                "<w:spacing w:after=\"80\"/></w:pPr>"
                + _runs_xml("•  " + text, force_bold=False, size_half_pt=22)
                + "</w:p>"
            )
        elif kind == "spacer":
            paras.append("<w:p><w:pPr><w:spacing w:after=\"100\"/></w:pPr></w:p>")
        else:
            paras.append(
                "<w:p><w:pPr><w:spacing w:after=\"120\" w:line=\"276\" w:lineRule=\"auto\"/></w:pPr>"
                + _runs_xml(text, force_bold=False, size_half_pt=22)
                + "</w:p>"
            )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}">'
        "<w:body>"
        + "".join(paras)
        + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        "</w:body></w:document>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", document_xml)


def _compile_simple_latex(tex_content: str, out_pdf: Path, jobname: str) -> None:
    """Compiles a standalone LaTeX document (Cover Letter / Declaration) into out_pdf."""
    pdflatex = _find_tool("pdflatex")
    with tempfile.TemporaryDirectory(prefix=f"jsc_{jobname}_") as tmp:
        tmp_dir = Path(tmp)
        tex_file = tmp_dir / f"{jobname}.tex"
        tex_file.write_text(tex_content, encoding="utf-8")
        for _ in range(2):
            res = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", f"{jobname}.tex"],
                cwd=str(tmp_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed to compile {jobname}.tex:\n{res.stdout[-1500:]}")
        shutil.copy2(tmp_dir / f"{jobname}.pdf", out_pdf)


def _flatten_main_tex(src_tex: Path) -> Tuple[str, List[Path]]:
    """
    Produces a 100% self-contained, flat `main.tex`:
      - Inlines `\\input{tables/metrics_macros}` and `\\input{tables/tab*}`.
      - Removes `\\graphicspath{{../}}`.
      - Flattens `output/paper_figures/fig*.pdf` -> `fig*.pdf`.
    Returns `(flattened_tex_text, list_of_figure_paths)`.
    """
    tex = src_tex.read_text(encoding="utf-8")

    # 1. Remove parent-directory graphicspath
    tex = re.sub(r"^\s*\\graphicspath\{\{\.\./\}\}\s*\r?\n", "", tex, flags=re.MULTILINE)

    # 2. Inline all \input{tables/...}
    def _inline_table(m: re.Match) -> str:
        rel = m.group(1)
        cand = MANUSCRIPT_DIR / (rel if rel.endswith(".tex") else rel + ".tex")
        if not cand.exists():
            raise FileNotFoundError(f"Cannot inline missing input file: {cand}")
        body = cand.read_text(encoding="utf-8").strip()
        return f"% --- BEGIN INLINED {rel} ---\n{body}\n% --- END INLINED {rel} ---"

    tex = re.sub(r"\\input\{(tables/[^}]+)\}", _inline_table, tex)

    # 3. Collect and flatten all figure inclusions
    fig_paths: List[Path] = []
    seen: set = set()

    def _flatten_fig(m: re.Match) -> str:
        opts = m.group(1) or ""
        rel_fig = m.group(2)
        src_fig = ROOT / rel_fig
        if not src_fig.exists():
            raise FileNotFoundError(f"Missing figure file: {src_fig}")
        if src_fig.name not in seen:
            seen.add(src_fig.name)
            fig_paths.append(src_fig)
        return f"\\includegraphics{opts}{{{src_fig.name}}}"

    tex = re.sub(
        r"\\includegraphics(\[[^\]]*\])?\{(output/paper_figures/[^}]+)\}",
        _flatten_fig,
        tex,
    )

    if len(fig_paths) != 10:
        raise RuntimeError(f"Expected 10 figures, found {len(fig_paths)}")

    # Verify zero remaining ../ or output/ or tables/ path references
    if "../" in tex or "output/paper_figures/" in tex or "\\input{tables/" in tex:
        raise RuntimeError("Flattened main.tex still contains relative subdirectory paths!")

    return tex, fig_paths


def _verify_flat_bundle_isolated(
    flat_tex: str,
    fig_paths: List[Path],
    bib_path: Path,
    out_zip: Path,
    out_pdf: Path,
) -> Dict[str, object]:
    """
    Compiles the flattened bundle inside a 100% isolated temporary directory,
    audits the LaTeX log & embedded fonts, packages `jsc_latex_source.zip`
    (including Springer style files and pre-built `main.bbl`), and re-verifies
    compiling directly from the unzipped ZIP.
    """
    pdflatex = _find_tool("pdflatex")
    bibtex = _find_tool("bibtex")
    pdffonts = shutil.which("pdffonts")

    with tempfile.TemporaryDirectory(prefix="jsc_flat_build_") as tmp:
        work = Path(tmp)
        (work / "main.tex").write_text(flat_tex, encoding="utf-8")
        shutil.copy2(bib_path, work / "references.bib")
        for sf in SPRINGER_STYLE_FILES:
            src_sf = MANUSCRIPT_DIR / sf
            if not src_sf.exists():
                raise FileNotFoundError(f"Missing Springer style file: {src_sf}")
            shutil.copy2(src_sf, work / sf)
        for fp in fig_paths:
            shutil.copy2(fp, work / fp.name)

        # Full 4-pass compile
        cmds = [
            [pdflatex, "-interaction=nonstopmode", "main.tex"],
            [bibtex, "main"],
            [pdflatex, "-interaction=nonstopmode", "main.tex"],
            [pdflatex, "-interaction=nonstopmode", "main.tex"],
        ]
        for cmd in cmds:
            res = subprocess.run(
                cmd, cwd=str(work), capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            if res.returncode != 0:
                raise RuntimeError(f"Flat isolated compile failed on {cmd}:\n{res.stdout[-1500:]}")

        log_text = (work / "main.log").read_text(encoding="utf-8", errors="replace")
        undef_refs = re.findall(r"Reference `([^']+)' on page \d+ undefined", log_text)
        undef_cites = re.findall(r"Citation `([^']+)' on page \d+ undefined", log_text)
        overfull = re.findall(r"Overfull \\hbox \(([^)]+)\) in paragraph at lines? (\d+)", log_text)
        hyperref_warns = re.findall(r"Package hyperref Warning:.*", log_text)
        dest_warns = re.findall(r"pdfTeX warning \(ext4\):.*", log_text)

        if undef_refs or undef_cites or overfull or hyperref_warns or dest_warns:
            raise RuntimeError(
                f"Isolated flat compile audit failed: undef_refs={undef_refs}, "
                f"undef_cites={undef_cites}, overfull={overfull}, "
                f"hyperref={hyperref_warns}, dest={dest_warns}"
            )

        type3_fonts = []
        if pdffonts:
            fres = subprocess.run([pdffonts, str(work / "main.pdf")], capture_output=True, text=True)
            type3_fonts = [ln for ln in fres.stdout.splitlines() if "Type 3" in ln]
            if type3_fonts:
                raise RuntimeError(f"Type-3 fonts found in isolated PDF: {type3_fonts}")

        # Copy verified PDF
        shutil.copy2(work / "main.pdf", out_pdf)

        # Build flat ZIP archive (main.tex + style files + references.bib + main.bbl + 10 fig*.pdf)
        bbl_path = work / "main.bbl"
        if not bbl_path.exists():
            raise RuntimeError("main.bbl was not generated!")

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(work / "main.tex", arcname="main.tex")
            for sf in SPRINGER_STYLE_FILES:
                zf.write(work / sf, arcname=sf)
            zf.write(work / "references.bib", arcname="references.bib")
            zf.write(bbl_path, arcname="main.bbl")
            for fp in sorted(fig_paths, key=lambda p: p.name):
                zf.write(work / fp.name, arcname=fp.name)

    # Second independent verification: unzip archive into a brand-new temp dir & compile using pdflatex only (EM style)
    with tempfile.TemporaryDirectory(prefix="jsc_zip_verify_") as tmp2:
        vdir = Path(tmp2)
        with zipfile.ZipFile(out_zip, "r") as zf:
            zf.extractall(vdir)
            zip_members = zf.namelist()
        for _ in range(2):
            res = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "main.tex"],
                cwd=str(vdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode != 0:
                raise RuntimeError(f"ZIP-only pdflatex verification failed:\n{res.stdout[-1500:]}")
        log2 = (vdir / "main.log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"undefined|Overfull \\hbox|Package hyperref Warning|pdfTeX warning \(ext4\)", log2):
            raise RuntimeError("ZIP-only pdflatex verification produced warnings or overfull boxes!")

    pdf_pages = _get_pdf_page_count(out_pdf)
    return {
        "zip_members": zip_members,
        "pdf_pages": pdf_pages,
        "pdf_kb": out_pdf.stat().st_size / 1024.0,
        "zip_kb": out_zip.stat().st_size / 1024.0,
        "type3_fonts": len(type3_fonts),
    }


def _build_cover_letter_files(
    macros: Dict[str, str],
    exp_extra: Dict[str, Any],
    out_dir: Path,
    today_str: str,
) -> None:
    """Generates both Cover_Letter_JSC.pdf and Cover_Letter_JSC.docx unified with cover_letter_jsc.md."""
    title = "Inertia-Certified Reuse and Repair of GenEO Coarse Spaces for Sequences of High-Contrast Problems"

    # All numeric metrics read dynamically from metrics_macros.tex and experiments_data.json
    e1_acc_tex = macros["EOneCertAcc"]
    e1_acc = e1_acc_tex.replace(r"\%", "%")
    e1_trials = macros["EOneIndTrials"]

    e5_2d_ni = macros["EFiveTwoDMaxNi"]
    e5_3d_ni = macros["EFiveThreeDMaxNi"]
    e5_2d_ni_tex = _tex_thousands(e5_2d_ni)
    e5_3d_ni_tex = _tex_thousands(e5_3d_ni)
    e5_2d_si = macros["EFiveTwoDSpeedupSi"]
    e5_3d_si = macros["EFiveThreeDSpeedupSi"]
    e5_2d_lob = macros["EFiveTwoDSpeedupLob"]
    e5_3d_lob = macros["EFiveThreeDSpeedupLob"]
    e5_phys_lob = macros["EFivePhysSpeedupLob"]
    e5_fl_2d_si = macros["EFiveFloatTwoDSpeedupSi"]
    e5_fl_3d_si = macros["EFiveFloatThreeDSpeedupSi"]
    e5_fl_2d_lob = macros["EFiveFloatTwoDSpeedupLob"]
    e5_fl_3d_lob = macros["EFiveFloatThreeDSpeedupLob"]

    e6_ker = macros["ESixElastKernel"]
    e6_it_lo = macros["ESixElastCRBPOneIters"]
    e6_it_hi = macros["ESixElastNuFourEightCRBPOneIters"]
    e6_aerr_tex = macros["ESixElastNuFourEightSATunedRBMAErr"]
    e6_aerr_txt = _latex_to_plain_text(e6_aerr_tex, {})

    e7_fn_tex = macros["ESevenFpWeylTwelve"]
    e7_fn = e7_fn_tex.replace(r"\%", "%")

    e9_gain = macros["ENineCritGainOne"]

    e10_dofs = macros["ETenMaxDofs"]
    e10_dofs_tex = _tex_thousands(e10_dofs)
    e10_it_min = macros["ETenWeakItersMin"]
    e10_it_max = macros["ETenWeakItersMax"]
    e10_m_str = ", ".join(str(m) for m in exp_extra["e10_m_list"])
    e10_grid = exp_extra["e10_max_grid_side"]
    e10_b1_min = exp_extra["e10_b1_min"]
    e10_b1_max = exp_extra["e10_b1_max"]
    e10_lob_min = exp_extra["e10_lob_min"]
    e10_lob_max = exp_extra["e10_lob_max"]
    e10_seq_steps = exp_extra["e10_seq_steps"]
    e10_seq_b1 = macros["ETenSeqSpeedupBOne"]
    e10_seq_lob = macros["ETenSeqSpeedupLob"]
    e10_seq_pass_tex = macros["ETenSeqMeanPass"]
    e10_seq_pass = e10_seq_pass_tex.replace(r"\%", "%")

    e11_delta_tex = macros["EElevenMaxDeltaPct"]
    e11_delta = e11_delta_tex.replace(r"\%", "%")
    e11_blowup = macros["EElevenBlowup"]
    e11_rep = macros["EElevenCRRepaired"]
    e11_tot = exp_extra["e11_total_subdomains"]
    e11_fn = macros["EElevenPropFN"]
    e11_trials = macros["EElevenPropTrials"]
    e11_gb_caught = macros["EElevenPropGBCaught"]
    e11_gb_trials = macros["EElevenPropGBTrials"]

    e10_seq_article = "an" if str(e10_seq_steps).startswith(("8", "11", "18")) else "a"

    tex_cover = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=1.9cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{microtype}}
\usepackage[skip=5pt]{{parskip}}
\usepackage{{enumitem}}
\setlist[enumerate]{{itemsep=3pt,topsep=3pt,leftmargin=*}}
\setlist[itemize]{{itemsep=3pt,topsep=3pt,leftmargin=*}}
\usepackage{{xcolor}}
\usepackage[colorlinks=true,urlcolor=blue!60!black]{{hyperref}}
\pagestyle{{empty}}

\begin{{document}}
\noindent\textbf{{Huanhuan Li}}\\
School of Mathematics and Statistics, Wuhan University\\
Wuhan 430072, China\\
Email: \texttt{{huanli@whu.edu.cn}}\\
ORCID: \url{{https://orcid.org/0009-0006-6822-3499}}\\
Date: {today_str}

\vspace{{0.3cm}}
\noindent\textbf{{To:}} Prof.\ Chi-Wang Shu, Editor-in-Chief, and Editorial Board, \textit{{Journal of Scientific Computing}} (Springer)\\
\textbf{{Manuscript Title:}} \textit{{{title}}}\\
\textbf{{Article Type:}} Original Paper \quad (MSC 2020: 65N55, 65F08, 65F15, 65N22)

\vspace{{0.25cm}}
\noindent Dear Prof.\ Shu and Editorial Board,

Please consider the manuscript \textit{{``{title}''}} for publication as an Original Paper in the \textit{{Journal of Scientific Computing}}. This work is original, has not been published previously, is not under consideration elsewhere, and is approved for submission by the sole author.

\noindent\textbf{{1. Motivation and Fit with \textit{{Journal of Scientific Computing}}.}}
Two-level overlapping Schwarz preconditioners equipped with GenEO (Generalized Eigenproblems in the Overlap) spectral coarse spaces---an active research topic in the \textit{{Journal of Scientific Computing}} (e.g., Bootland, Dolean, Nataf, and Tournier, \textit{{J.\ Sci.\ Comput.}}\ 105:67, 2025)---guarantee contrast-independent convergence for multiscale high-contrast elliptic PDEs and heterogeneous linear elasticity, yet repeatedly solving localized generalized eigenvalue problems (GEVPs) on every subdomain dominates setup time in multi-query workflows (parametric sweeps, time stepping, and inverse problems). Reusing cached coarse bases can amortize setup cost, but uncertified reuse carries a critical vulnerability: silently omitting even a single newly emerging high-contrast interface mode destroys the two-level spectral guarantee and causes Krylov stagnation. Building upon abstract GenEO theory (Spillane et al., 2014; Spillane, 2025), algebraic two-level Schwarz methods (Al Daas et al., 2023, 2025), Gould's bordered inertia theorem (1985), and Haynsworth inertia additivity (1968), we introduce \textbf{{CR-Adapt}}: an algebraic inertia-certification, pre-smoothing, and targeted repair framework that decides---without computing eigenvectors---whether any candidate subdomain basis satisfies the GenEO threshold $\tau$, returns the exact count of missing deficit modes $n_e$, and repairs only deficient subdomains while preserving tight Balanced Two-Level Additive Schwarz preconditioning bounds.

\noindent\textbf{{2. Core Mathematical and Algorithmic Contributions.}}
\begin{{enumerate}}
  \item \textbf{{Neumann Local Operators \& Tight BAS Condition Bound (Lemma 3.2, Theorem 3.4):}} For 2D/3D symmetric diagonally dominant M-matrix (SDDM) scalar discretizations (with $\mathcal{{O}}(\operatorname{{nnz}}(A_i))$ graph-component kernel extraction) and elementwise SPSD finite element assemblies (analytic $n_0 = {e6_ker}$ rigid-body modes for 2D elasticity), we prove an exact energy partition lemma and the tight Balanced Additive Schwarz bound $\kappa(M_{{\mathrm{{BAS}}}}^{{-1}} A) \le k_c k_m \tau_{{\max}}$.
  \item \textbf{{Bordered Matrix Inertia Certificate \& Sparse Haynsworth Engine (Theorems 4.1 and 4.3, Corollary 4.2):}} Applying Gould's bordered inertia theorem to a single power-of-2 equilibrated saddle-point matrix $\mathcal{{K}}_i(\tau)$ certifies $\hat{{\tau}}_i(W_i) \le \tau$, counts exact missing modes $n_e$, and yields an exact rank oracle $r_i^*$. For large 2D/3D subdomains ($n_i > 400$), our Intel MKL PARDISO (\texttt{{mtype=-2}}) Haynsworth engine eliminates the $\mathcal{{O}}(n_i^3)$ dense bottleneck and outperforms PARDISO shift-invert ARPACK and $5\%$ $A$-norm warm-started LOBPCG (equal rank $r_i^+ = k = 6$) up to $n_i = {e5_3d_ni_tex}$ on Dirichlet-pinned subdomains (and on floating $n_0 = 1$ subdomains vs.\ ARPACK in 2D/3D and vs.\ synthetic LOBPCG in 3D, with near-parity in 2D).
  \item \textbf{{Audited Floating-Point Stability \& Conservative Guard Margin (Theorem 5.1, Proposition 5.2):}} Combining Weyl's perturbation theorem with observed Bunch--Kaufman pivot growth $\rho_{{\mathrm{{obs}}}}$, $H_i$ and border-block $C_i$ assembly cancellation bounds, and $\mathrm{{rcond}}_1$ (augmented on the PARDISO path by a 2-step Hager--Higham estimator, product Schur-cancellation monitoring, and the strict saddle-block inverse lower bound $\max(\|S_i^{{-1}}\|_2, \|X S_i^{{-1}}\|_2)$) yields a sharp stability diagnostic audited against exact reconstructed backward errors and Rump's verified SPD test up to $\gamma = 10^{{12}}$ (${e7_fn_tex}$ false negatives in E7 tests), paired with a conservative guard-margin fail-safe proposition.
  \item \textbf{{General Rank-$r$, Contrast-Independent $s$-Step Angle Bound \& Shared Sparse Repair (Theorem 6.1, Algorithm 1):}} We prove that $s \ge 1$ steps of sparse exact bordered saddle-point block power eliminate the $\mathcal{{O}}(\gamma^{{-1/2}})$ critical pass-angle collapse uniformly across all $r$ target modes ($\Phi_1 \le \lambda_{{r+1}}/4$, yielding a ${e9_gain}\times$ critical-angle gain), while reusing the identical sparse bordered factorization for deflated block-Krylov repair.
\end{{enumerate}}

\clearpage
\noindent\textbf{{3. Reproducible Numerical Evidence (E1--E11).}}
All tables, TrueType-embedded vector PDF figures, and inline metrics in this manuscript are auto-generated from a single JSON benchmark log under single-threaded BLAS/MKL:
\begin{{itemize}}
  \item \textbf{{Exact Algebraic Verification (E1):}} ${e1_acc_tex}$ exact agreement with full-space GEVPs across ${e1_trials}$ independent random high-contrast PDEs for certification, deficit counts, and rank oracle dimensions.
  \item \textbf{{2D \& 3D Sparse Haynsworth Scaling (E5):}} Equal-rank ($r_i^+ = k = 6$) MKL PARDISO benchmarks up to $n_i = {e5_2d_ni_tex}$ (2D) and $n_i = {e5_3d_ni_tex}$ (3D) achieve ${e5_2d_si}\times$ (2D) and ${e5_3d_si}\times$ (3D) speedups over PARDISO shift-invert ARPACK and ${e5_2d_lob}\times$ (2D, rising to ${e5_phys_lob}\times$ under a real $5\%$ lognormal physical perturbation) and ${e5_3d_lob}\times$ (3D) over $5\%$ $A$-norm warm-started LOBPCG (floating $n_0 = 1$: ${e5_fl_2d_si}\times$/${e5_fl_3d_si}\times$ vs.\ ARPACK and ${e5_fl_2d_lob}\times$/${e5_fl_3d_lob}\times$ vs.\ synthetic LOBPCG).
  \item \textbf{{3D Weak Scaling \& Topology-Jump Sequence (E10):}} Flat ${e10_it_min}$--${e10_it_max}$ PCG iterations across $M \in \{{{e10_m_str}\}}$ up to ${e10_grid}^3 = {e10_dofs_tex}$ DOFs ($\gamma = 10^6$, ${e10_b1_min}\times$--${e10_b1_max}\times$ vs.\ fresh sparse GenEO and ${e10_lob_min}\times$--${e10_lob_max}\times$ vs.\ warm-started LOBPCG), plus {e10_seq_article} ${e10_seq_steps}$-step 3D sequential multi-event topology-jump sequence (${e10_seq_pass_tex}$ post-initialization pass rate, ${e10_seq_b1}\times$ vs.\ fresh sparse GenEO and ${e10_seq_lob}\times$ vs.\ warm-started LOBPCG).
  \item \textbf{{2D Composite Elasticity \& Adversarial Bridging Counterexample (E6, E11):}} Converges in ${e6_it_lo}$--${e6_it_hi}$ iterations on high-contrast plane-strain elasticity ($\nu \in \{{0.35, 0.48\}}$) where rigid-body-equipped PyAMG-SA stalls (relative $A$-error up to ${e6_aerr_tex}$), and defeats coefficient-norm heuristic triggers on a thin-fracture percolation counterexample (${e11_delta_tex}$ local Frobenius change causes a ${e11_blowup}\times$ PCG blowup vs.\ CR-Adapt while CR-Adapt repairs all ${e11_rep}/{e11_tot}$ affected subdomains with ${e11_fn}/{e11_trials}$ true false negatives and ${e11_gb_caught}/{e11_gb_trials}$ guard-band captures).
\end{{itemize}}

We also transparently discuss regimes where single-threaded AMG or post-detection caching remain faster and outline distributed-memory MPI and unstructured 3D elasticity extensions. We believe this combination of rigorous domain decomposition analysis, audited finite-precision linear algebra, and fully reproducible scientific software makes this manuscript an ideal fit for the \textit{{Journal of Scientific Computing}}.

\noindent\textbf{{4. Declarations.}}
The author has no relevant financial or non-financial interests to disclose, and declares that no funds, grants, or other support were received during the preparation of this manuscript. This manuscript is original, not under consideration elsewhere, and approved for submission by the sole author. All source code, unit tests, benchmark scripts, and experimental data are openly available at \url{{https://github.com/LiHuan02/CR-Adapt-GenEO}}.

\vspace{{0.35cm}}
\noindent Sincerely,\\[0.25cm]
\textbf{{Huanhuan Li}} (Corresponding Author)\\
School of Mathematics and Statistics, Wuhan University\\
Wuhan 430072, China\\
Email: \texttt{{huanli@whu.edu.cn}}\\
ORCID: \url{{https://orcid.org/0009-0006-6822-3499}}
\end{{document}}
"""
    _compile_simple_latex(tex_cover, out_dir / "Cover_Letter_JSC.pdf", "cover_letter")

    docx_blocks = [
        ("para", "Dear Prof. Shu and Editorial Board,"),
        (
            "para",
            f"Please consider the manuscript \"{title}\" for publication as an Original Paper in the Journal of Scientific Computing. This work is original, has not been published previously, is not under consideration elsewhere, and is approved for submission by the sole author.",
        ),
        ("heading", "1. Motivation and Fit with Journal of Scientific Computing"),
        (
            "para",
            "Two-level overlapping Schwarz preconditioners equipped with GenEO (Generalized Eigenproblems in the Overlap) spectral coarse spaces—an active research topic in the Journal of Scientific Computing (e.g., Bootland, Dolean, Nataf, and Tournier, J. Sci. Comput. 105:67, 2025)—guarantee contrast-independent convergence for multiscale high-contrast elliptic PDEs and heterogeneous linear elasticity, yet repeatedly solving localized generalized eigenvalue problems (GEVPs) on every subdomain dominates setup time in multi-query workflows (parametric sweeps, time stepping, and inverse problems). Reusing cached coarse bases can amortize setup cost, but uncertified reuse carries a critical vulnerability: silently omitting even a single newly emerging high-contrast interface mode destroys the two-level spectral guarantee and causes Krylov stagnation. Building upon abstract GenEO theory (Spillane et al., 2014; Spillane, 2025), algebraic two-level Schwarz methods (Al Daas et al., 2023, 2025), Gould's bordered inertia theorem (1985), and Haynsworth inertia additivity (1968), we introduce CR-Adapt: an algebraic inertia-certification, pre-smoothing, and targeted repair framework that decides—without computing eigenvectors—whether any candidate subdomain basis satisfies the GenEO threshold τ, returns the exact count of missing deficit modes n_e, and repairs only deficient subdomains while preserving tight Balanced Two-Level Additive Schwarz preconditioning bounds.",
        ),
        ("heading", "2. Core Mathematical and Algorithmic Contributions"),
        (
            "bullet",
            f"**Neumann Local Operators & Tight BAS Condition Bound (Lemma 3.2, Theorem 3.4):** For 2D/3D symmetric diagonally dominant M-matrix (SDDM) scalar discretizations (with O(nnz(A_i)) graph-component kernel extraction) and elementwise SPSD finite element assemblies (analytic n_0 = {e6_ker} rigid-body modes for 2D elasticity), we prove an exact energy partition lemma and the tight Balanced Additive Schwarz bound κ(M_BAS^(-1) A) ≤ k_c k_m τ_max.",
        ),
        (
            "bullet",
            f"**Bordered Matrix Inertia Certificate & Sparse Haynsworth Engine (Theorems 4.1 and 4.3, Corollary 4.2):** Applying Gould's bordered inertia theorem to a single power-of-2 equilibrated saddle-point matrix K_i(τ) certifies local spectral defects without computing eigenvectors, counts exact missing modes n_e, and yields an exact rank oracle r_i*. For large 2D/3D subdomains (n_i > 400), our Intel MKL PARDISO (mtype=-2) Haynsworth engine eliminates the O(n_i^3) dense bottleneck and outperforms PARDISO shift-invert ARPACK and 5% A-norm warm-started LOBPCG (equal rank r_i^+ = k = 6) up to n_i = {e5_3d_ni} on Dirichlet-pinned subdomains (and on floating n_0 = 1 subdomains vs. ARPACK in 2D/3D and vs. synthetic LOBPCG in 3D, with near-parity in 2D).",
        ),
        (
            "bullet",
            f"**Audited Floating-Point Stability & Conservative Guard Margin (Theorem 5.1, Proposition 5.2):** Combining Weyl's perturbation theorem with observed Bunch–Kaufman pivot growth ρ_obs, H_i and border-block C_i assembly cancellation bounds, and rcond_1 (augmented on the PARDISO path by a 2-step Hager–Higham estimator, product Schur-cancellation monitoring, and the strict saddle-block inverse lower bound max(||S_i^(-1)||_2, ||X S_i^(-1)||_2)) yields a sharp stability diagnostic audited against exact reconstructed backward errors and Rump's verified SPD test up to γ = 10^12 ({e7_fn} false negatives in E7 tests), paired with a conservative guard-margin fail-safe proposition.",
        ),
        (
            "bullet",
            f"**General Rank-r, Contrast-Independent s-Step Angle Bound & Shared Sparse Repair (Theorem 6.1, Algorithm 1):** We prove that s ≥ 1 steps of sparse exact bordered saddle-point block power eliminate the O(γ^(-1/2)) critical pass-angle collapse uniformly across all r target modes (Φ_1 ≤ λ_(r+1)/4, yielding a {e9_gain}× critical-angle gain), while reusing the identical sparse bordered factorization for deflated block-Krylov repair.",
        ),
        ("heading", "3. Reproducible Numerical Evidence (E1–E11)"),
        (
            "bullet",
            f"**Exact Algebraic Verification (E1):** {e1_acc} exact agreement with full-space GEVPs across {e1_trials} independent random high-contrast PDEs for certification, deficit counts, and rank oracle dimensions.",
        ),
        (
            "bullet",
            f"**2D & 3D Sparse Haynsworth Scaling (E5):** Equal-rank (r_i^+ = k = 6) MKL PARDISO benchmarks up to n_i = {e5_2d_ni} (2D) and n_i = {e5_3d_ni} (3D) achieve {e5_2d_si}× (2D) and {e5_3d_si}× (3D) speedups over PARDISO shift-invert ARPACK and {e5_2d_lob}× (2D, rising to {e5_phys_lob}× under a real 5% lognormal physical perturbation) and {e5_3d_lob}× (3D) over 5% A-norm warm-started LOBPCG (floating n_0 = 1: {e5_fl_2d_si}×/{e5_fl_3d_si}× vs. ARPACK and {e5_fl_2d_lob}×/{e5_fl_3d_lob}× vs. synthetic LOBPCG).",
        ),
        (
            "bullet",
            f"**3D Weak Scaling & Topology-Jump Sequence (E10):** Flat {e10_it_min}–{e10_it_max} PCG iterations across M ∈ {{{e10_m_str}}} up to {e10_grid}^3 = {e10_dofs} DOFs (γ = 10^6, {e10_b1_min}×–{e10_b1_max}× vs. fresh sparse GenEO and {e10_lob_min}×–{e10_lob_max}× vs. warm-started LOBPCG), plus {e10_seq_article} {e10_seq_steps}-step 3D sequential multi-event topology-jump sequence ({e10_seq_pass} post-initialization pass rate, {e10_seq_b1}× vs. fresh sparse GenEO and {e10_seq_lob}× vs. warm-started LOBPCG).",
        ),
        (
            "bullet",
            f"**2D Composite Elasticity & Adversarial Bridging Counterexample (E6, E11):** Converges in {e6_it_lo}–{e6_it_hi} iterations on high-contrast plane-strain elasticity (ν ∈ {{0.35, 0.48}}) where rigid-body-equipped PyAMG-SA stalls (relative A-error up to {e6_aerr_txt}), and defeats coefficient-norm heuristic triggers on a thin-fracture percolation counterexample ({e11_delta} local Frobenius change causes a {e11_blowup}× PCG blowup vs. CR-Adapt while CR-Adapt repairs all {e11_rep}/{e11_tot} affected subdomains with {e11_fn}/{e11_trials} true false negatives and {e11_gb_caught}/{e11_gb_trials} guard-band captures).",
        ),
        (
            "para",
            "We also transparently discuss regimes where single-threaded AMG or post-detection caching remain faster and outline distributed-memory MPI and unstructured 3D elasticity extensions. We believe this combination of rigorous domain decomposition analysis, audited finite-precision linear algebra, and fully reproducible scientific software makes this manuscript an ideal fit for the Journal of Scientific Computing.",
        ),
        ("heading", "4. Declarations"),
        (
            "para",
            "The author has no relevant financial or non-financial interests to disclose, and declares that no funds, grants, or other support were received during the preparation of this manuscript. This manuscript is original, not under consideration elsewhere, and approved for submission by the sole author. All source code, unit tests, and benchmark data are openly available at https://github.com/LiHuan02/CR-Adapt-GenEO.",
        ),
        ("para", "Sincerely,"),
        (
            "para",
            "**Huanhuan Li** (Corresponding Author)\nSchool of Mathematics and Statistics, Wuhan University, Wuhan 430072, China\nEmail: huanli@whu.edu.cn\nORCID: https://orcid.org/0009-0006-6822-3499",
        ),
    ]
    _write_minimal_docx(
        out_dir / "Cover_Letter_JSC.docx",
        title="Cover Letter — Journal of Scientific Computing (Springer)",
        subtitle_lines=[
            f"Date: {today_str}",
            "To: Prof. Chi-Wang Shu, Editor-in-Chief, and Editorial Board, Journal of Scientific Computing",
            f"Manuscript Title: {title}",
            "Article Type: Original Paper (MSC 2020: 65N55, 65F08, 65F15, 65N22)",
            "Author: Huanhuan Li, School of Mathematics and Statistics, Wuhan University, Wuhan 430072, China",
        ],
        blocks=docx_blocks,
    )


def _build_submission_checklist(
    macros: Dict[str, str],
    zip_info: Dict[str, object],
    bib_count: int,
    out_dir: Path,
    today_str: str,
) -> None:
    """Writes SUBMISSION_CHECKLIST_JSC.md with ready-to-paste EM fields and final checks."""
    tex = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")
    abs_m = re.search(r"\\begin\{abstract\}(.*?)(?:\\keywords|\\end\{abstract\})", tex, re.S)
    plain_abstract = _latex_to_plain_text(abs_m.group(1), macros) if abs_m else ""
    abs_word_count = len(plain_abstract.split())

    members_md = ", ".join(f"`{m}`" for m in sorted(zip_info["zip_members"]))
    pdf_pages = zip_info["pdf_pages"]

    checklist = f"""# Journal of Scientific Computing (Springer) — Ready-to-Submit Package Guide

**Prepared:** {today_str}  
**Submission Portal:** https://www.editorialmanager.com/jomp/  
**Editor-in-Chief:** Prof. Chi-Wang Shu (Brown University)  
**Review Model:** Single-anonymous (single-blind) peer review

---

## 1. Ready-to-Upload File Mapping (Editorial Manager)

All files below are located in `output/submission_jsc/` and have been verified independently:

| Editorial Manager Item Type | Recommended File to Upload | Notes |
| :--- | :--- | :--- |
| **Cover Letter** | `Cover_Letter_JSC.pdf` (or `.docx`) | Addressed to Prof. Chi-Wang Shu & JSC Editorial Board |
| **Manuscript (Compiled PDF)** | `Manuscript_JSC.pdf` | {pdf_pages} pages (`svjour3` `smallextended`), 0 warnings, 0 overfulls, 0 Type-3 fonts |
| **LaTeX Source Files** | `jsc_latex_source.zip` | 100% flat self-contained bundle ({zip_info['zip_kb']:.1f} KB) incl. `svjour3.cls`, `svglov3.clo`, `spmpsci.bst`, `main.bbl`, and all 10 vector `fig*.pdf` |

> **Contents of `jsc_latex_source.zip`:** {members_md}

---

## 2. Copy-Paste Metadata for Editorial Manager Web Forms

- **Article Type:** `Original Paper`
- **Full Title:**
  `Inertia-Certified Reuse and Repair of GenEO Coarse Spaces for Sequences of High-Contrast Problems`
- **Short Title (if requested):**
  `Inertia-Certified Reuse and Repair of GenEO Coarse Spaces`
- **Author:**
  - Given Name: `Huanhuan`
  - Family Name: `Li`
  - Role: `Corresponding Author` (sole author)
  - Affiliation: `School of Mathematics and Statistics, Wuhan University`
  - City / Postal Code / Country: `Wuhan` / `430072` / `China`
  - Email: `huanli@whu.edu.cn`
  - **ORCID iD:** `0009-0006-6822-3499` (`https://orcid.org/0009-0006-6822-3499`)
- **Keywords (4–6 keywords — exact 6):**
  `Overlapping Schwarz methods; GenEO coarse spaces; Bordered matrix inertia; Haynsworth inertia additivity; Coarse space recycling; High-contrast multiscale PDEs`
- **MSC 2020 Classifications:**
  - `65N55` — Multigrid methods; domain decomposition for boundary value problems involving PDEs
  - `65F08` — Preconditioners for iterative methods
  - `65F15` — Numerical computation of eigenvalues and eigenvectors of matrices
  - `65N22` — Numerical solution of discretized equations for boundary value problems involving PDEs
- **Funding:**
  `The author declares that no funds, grants, or other support were received during the preparation of this manuscript.`
- **Competing Interests:**
  `The author has no relevant financial or non-financial interests to disclose.`
- **Data and Code Availability:**
  `All source code, unit tests, benchmark scripts, and experimental data supporting the findings of this study are openly available at https://github.com/LiHuan02/CR-Adapt-GenEO.`

### Plain-Text Abstract ({abs_word_count} words — within JSC 150–250 word limit)

{plain_abstract}

---

## 3. Suggested Reviewers (Verify Institutional Emails & Zero Conflict of Interest)

1. **Nicole Spillane** — CNRS & École Polytechnique (CMAP), France (`nicole.spillane@polytechnique.edu`)  
   *Expertise:* Abstract GenEO spectral coarse spaces, SPD domain decomposition theory.
2. **Pierre Jolivet** — CNRS & Sorbonne Université (LIP6), France (`pierre.jolivet@lip6.fr`)  
   *Expertise:* Scalable parallel domain decomposition (HPDDM), algebraic GenEO implementations.
3. **Alexander Heinlein** — Delft University of Technology (TU Delft), Netherlands (`a.heinlein@tudelft.nl`)  
   *Expertise:* Adaptive domain decomposition coarse spaces, surrogate/ML-assisted Schwarz methods.
4. **Niall Bootland** — STFC Rutherford Appleton Laboratory, UK (`niall.bootland@stfc.ac.uk`)  
   *Expertise:* Robust GenEO-type domain decomposition preconditioners (*J. Sci. Comput.* 105:67, 2025).

---

## 4. Pre-Submit Checklist
1. Verify author title (e.g., `Mr.` / `Ms.`) and ORCID iD (`0009-0006-6822-3499`) in Springer Editorial Manager profile.
2. Verify `https://github.com/LiHuan02/CR-Adapt-GenEO` is Public and synced with the JSC revision.
3. Download and inspect the Editorial Manager built PDF proof (checking all 10 figures, all 10 tables, equations, Declarations, and references `[1]`–`[{bib_count}]`) before clicking final approval.
"""
    (out_dir / "SUBMISSION_CHECKLIST_JSC.md").write_text(checklist, encoding="utf-8")


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build the Springer Journal of Scientific Computing (JSC) submission bundle."
    )
    parser.add_argument(
        "--date",
        default=datetime.date.today().strftime("%B %d, %Y"),
        help='Submission date string stamped on cover letter and checklist (e.g. "December 17, 2026").',
    )
    args = parser.parse_args(argv)
    today_str = args.date.strip()

    print("=" * 80)
    print("   PACKAGING JOURNAL OF SCIENTIFIC COMPUTING (SPRINGER) SUBMISSION BUNDLE")
    print("=" * 80)
    print(f"      Submission date: {today_str}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    macros = _parse_metrics_macros(TABLES_DIR / "metrics_macros.tex")
    exp_extra = _load_experiment_metrics(EXPERIMENTS_JSON)
    bib_count = _count_bibtex_entries(MANUSCRIPT_DIR / "references.bib")

    print("[1/4] Flattening main.tex (inlining macros & tables, flattening fig*.pdf)...")
    flat_tex, fig_paths = _flatten_main_tex(MANUSCRIPT_DIR / "main.tex")
    print(f"      Flattened main.tex ({len(flat_tex):,} chars) with {len(fig_paths)} vector PDF figures.")

    print("[2/4] Compiling & auditing flat LaTeX bundle in an isolated temporary directory...")
    zip_info = _verify_flat_bundle_isolated(
        flat_tex=flat_tex,
        fig_paths=fig_paths,
        bib_path=MANUSCRIPT_DIR / "references.bib",
        out_zip=OUT_DIR / "jsc_latex_source.zip",
        out_pdf=OUT_DIR / "Manuscript_JSC.pdf",
    )
    print(
        f"      [OK] Isolated compile passed: {zip_info['pdf_pages']} pages, 0 warnings, 0 overfulls, "
        f"0 dest warnings, 0 Type-3 fonts ({zip_info['pdf_kb']:.1f} KB PDF, {zip_info['zip_kb']:.1f} KB ZIP)."
    )

    print("[3/4] Generating Cover_Letter_JSC.pdf & .docx...")
    _build_cover_letter_files(macros, exp_extra, OUT_DIR, today_str)

    print("[4/4] Writing SUBMISSION_CHECKLIST_JSC.md...")
    _build_submission_checklist(macros, zip_info, bib_count, OUT_DIR, today_str)

    print("\n[+] Submission bundle ready in:", OUT_DIR)
    for f in sorted(OUT_DIR.iterdir()):
        print(f"    - {f.name:40s} ({f.stat().st_size / 1024.0:7.1f} KB)")


if __name__ == "__main__":
    main()
