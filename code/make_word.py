#!/usr/bin/env python3
"""Build an editable Word (.docx) version of the IEEE paper.

Pipeline: preprocess main.tex for Pandoc (expand inputs, PNG figures,
literal citation/reference numbers, manual bibliography as paragraphs),
convert with Pandoc (math becomes native Word OMML equations), then
post-process with python-docx into IEEE-like layout: single-column
title/abstract, two-column body, single-column sections for wide
figures/tables, Roman-numeral headings, Times New Roman.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

tex = (PAPER / "main.tex").read_text(encoding="utf-8")

# --- expand \input{...} (macros + table fragments) ---
def expand(m):
    return (PAPER / m.group(1)).read_text(encoding="utf-8")
tex = re.sub(r"\\input\{([^}]+)\}", expand, tex)

tex = tex.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
tex = tex.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")

# --- figures: PNG for Word ---
tex = tex.replace(".pdf}", ".png}")

# --- remove resizebox wrappers (Pandoc cannot parse them around tabular) ---
tex = re.sub(r"\\resizebox\{[^}]+\}\{!\}\{%\n", "", tex)
tex = tex.replace("\\end{tabular}}", "\\end{tabular}")

# --- title / author for Pandoc metadata ---
tex = re.sub(r"\\title\{.*?\n\}\n", r"\\title{Alcohol Is All You Need: The Distiller Architecture for Human Anxiety Translation Under a Defective Short-Horizon Objective}" + "\n", tex, flags=re.S)
tex = re.sub(r"\\author\{.*?\}\}\n", r"\\author{Josiah C. Calloway, yara_yu and Jiachen Jiang}" + "\n", tex, flags=re.S)
tex = tex.replace("\\maketitle\n",
                  "\\begin{center}\n\\textit{Calloway Institute for Artificial Intelligence and Human Studies}\\\\\nShanghai, China\n\\end{center}\n")

# --- abstract / keywords as labelled paragraphs ---
tex = tex.replace("\\begin{abstract}", "\\noindent\\textbf{\\textit{Abstract}---}")
tex = tex.replace("\\end{abstract}", "")
tex = tex.replace("\\begin{IEEEkeywords}", "\\noindent\\textbf{\\textit{Index Terms}---}")
tex = tex.replace("\\end{IEEEkeywords}", "")

# --- citations -> literal [n] in bibliography order ---
bib_keys = re.findall(r"\\bibitem\{([^}]+)\}", tex)
cite_no = {k: i + 1 for i, k in enumerate(bib_keys)}
def cite_repl(m):
    keys = [k.strip() for k in m.group(1).split(",")]
    return "[" + ", ".join(str(cite_no[k]) for k in keys) + "]"
tex = re.sub(r"\\cite\{([^}]+)\}", cite_repl, tex)

# --- references -> literal numbers ---
fig_labels = re.findall(r"\\label\{(fig:[^}]+)\}", tex)
tab_labels = re.findall(r"\\label\{(tab:[^}]+)\}", tex)
roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
ref_map = {lab: f"Fig. {i+1}" for i, lab in enumerate(fig_labels)}
ref_map.update({lab: f"Table {roman[i]}" for i, lab in enumerate(tab_labels)})
eq_map = {"eq:encoder": "(1)", "eq:alcohol": "(2)", "eq:multihead": "(4)",
          "eq:ffn": "(5)", "eq:pe": "(6)", "eq:loss": "(7)", "eq:ols": "(8)",
          "eq:logit": "(9)", "eq:poisson": "(10)", "eq:nb": "(11)",
          "eq:hazard": "(12)"}
tex = re.sub(r"\\eqref\{([^}]+)\}", lambda m: eq_map.get(m.group(1), "(?)"), tex)
tex = re.sub(r"Fig\.~\\ref\{([^}]+)\}", lambda m: ref_map.get(m.group(1), "Fig. ?"), tex)
tex = re.sub(r"Table~\\ref\{([^}]+)\}", lambda m: ref_map.get(m.group(1), "Table ?"), tex)
tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: ref_map.get(m.group(1), "?"), tex)
tex = re.sub(r"\\label\{(eq:[^}]+)\}",
             lambda m: r"\qquad " + eq_map.get(m.group(1), ""), tex)
tex = tex.replace(r"\mathrm{head}_i &= \mathrm{Alcohol}(QW_i^Q, KW_i^K, VW_i^V), \\",
                  r"\mathrm{head}_i &= \mathrm{Alcohol}(QW_i^Q, KW_i^K, VW_i^V), \qquad (3) \\")
tex = re.sub(r"\\label\{[^}]+\}\n?", "", tex)

# --- bibliography -> numbered paragraphs under a References heading ---
def bib_repl(m):
    body = m.group(1)
    items = re.split(r"\n(?=\\bibitem\{)", body.strip())
    out = ["\\section*{References}"]
    for i, item in enumerate(items, 1):
        item = re.sub(r"\\bibitem\{[^}]+\}\n?", "", item).strip()
        out.append(f"\\noindent \\textbf{{[{i}]}} {item}\n")
    return "\n".join(out)
tex = re.sub(r"\\begin\{thebibliography\}\{24\}(.*?)\\end\{thebibliography\}",
             bib_repl, tex, flags=re.S)
tex = tex.replace("\\appendices\n", "")

tex = re.sub(r"& \\multicolumn\{3\}\{c\}\{Corporate.*?Model & Semantic & Corporate & H-BLEU & Semantic & Corporate & H-BLEU \\\\\n",
             r"Model & Semantic (C$\\to$H) & Corporate (C$\\to$H) & H-BLEU (C$\\to$H) & Semantic (H$\\to$C) & Corporate (H$\\to$C) & H-BLEU (H$\\to$C) \\\\" + "\n",
             tex, flags=re.S)

# --- misc LaTeX-isms Pandoc mishandles ---
tex = tex.replace("\\IEEEPARstart{I}{n}", "In")
tex = re.sub(r"\\(small|footnotesize|centering|noindent)\n", "\n", tex)
tex = tex.replace("\\IEEEoverridecommandlockouts\n", "")

src = OUT / "main_word.tex"
src.write_text(tex, encoding="utf-8")
raw = OUT / "raw.docx"
subprocess.run(["pandoc", str(src), "-o", str(raw),
                "--resource-path", str(PAPER)], check=True)
print("pandoc ->", raw)

# ---------------------------------------------------------------------------
# Post-process into IEEE-like Word layout.
# ---------------------------------------------------------------------------
from copy import deepcopy
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

doc = Document(str(raw))

# Page setup: US Letter, IEEE-ish margins.
for section in doc.sections:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.625)
    section.right_margin = Inches(0.625)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)

def style_font(style, name="Times New Roman", size=10, bold=False, italic=False):
    f = style.font
    f.name = name
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), name)

styles = doc.styles
style_font(styles["Normal"], size=10)
styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
styles["Normal"].paragraph_format.space_after = Pt(2)
styles["Normal"].paragraph_format.line_spacing = 1.0
for name, size, italic, align in [
        ("Heading 1", 10, False, WD_ALIGN_PARAGRAPH.CENTER),
        ("Heading 2", 10, True, WD_ALIGN_PARAGRAPH.LEFT),
        ("Heading 3", 10, True, WD_ALIGN_PARAGRAPH.LEFT),
        ("Title", 24, False, WD_ALIGN_PARAGRAPH.CENTER),
        ("Author", 11, False, WD_ALIGN_PARAGRAPH.CENTER),
        ("Caption", 8, False, WD_ALIGN_PARAGRAPH.JUSTIFY),
        ("Image Caption", 8, False, WD_ALIGN_PARAGRAPH.JUSTIFY),
        ("Table Caption", 8, False, WD_ALIGN_PARAGRAPH.CENTER)]:
    if name in styles:
        style_font(styles[name], size=size, italic=italic)
        styles[name].paragraph_format.alignment = align
        styles[name].paragraph_format.space_before = Pt(8 if name.startswith("Heading") else 2)
        styles[name].paragraph_format.space_after = Pt(4)
        styles[name].paragraph_format.keep_with_next = True
if "Heading 1" in styles:
    rpr = styles["Heading 1"].element.get_or_add_rPr()
    small_caps = OxmlElement("w:smallCaps")
    small_caps.set(qn("w:val"), "true")
    rpr.append(small_caps)

# Heading numbering: I / A. / 1) and appendix letters.
h1_order = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
appendix = ["Appendix A", "Appendix B", "Appendix C"]
h1_idx = 0
h2_idx = 0
h3_idx = 0
seen_references = False
for para in doc.paragraphs:
    text = para.text.strip()
    if para.style.name == "Heading 1" and text:
        if text in ("Acknowledgment", "References"):
            seen_references = seen_references or text == "References"
            h2_idx = 0
            continue
        if seen_references:
            letter = appendix.pop(0) if appendix else "Appendix"
            para.text = f"{letter}: {text}"
        elif h1_idx < len(h1_order):
            para.text = f"{h1_order[h1_idx]}. {text}"
            h1_idx += 1
        h2_idx = 0
        h3_idx = 0
    elif para.style.name == "Heading 2" and text:
        para.text = f"{chr(65 + h2_idx)}. {text}"
        h2_idx += 1
        h3_idx = 0
    elif para.style.name == "Heading 3" and text:
        para.text = f"{h3_idx + 1}) {text}"
        h3_idx += 1

# Image widths: wide figures span the page, column figures fit a column.
wide_figs = {0, 1, 3, 7, 9, 10}   # 0-based, in document order
for i, shape in enumerate(doc.inline_shapes):
    target = Inches(7.0) if i in wide_figs else Inches(3.35)
    ratio = shape.height / shape.width
    shape.width = target
    shape.height = int(target * ratio)

# Tables: small font, centred, spanning their section width.
wide_tables = {0, 3, 4, 5, 6, 7, 8}  # 0-based table order (incl. parsing)
for ti, table in enumerate(doc.tables):
    total = 10440 if ti in wide_tables else 5040  # twips: 7.25in / 3.5in
    ncol = len(table.columns)
    first = int(total * (0.30 if ncol > 2 else 0.62))
    rest = (total - first) // (ncol - 1) if ncol > 1 else total
    widths = [first] + [rest] * (ncol - 1)
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        el = tblPr.find(qn(tag))
        if el is not None:
            tblPr.remove(el)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:type"), "dxa"); tblW.set(qn("w:w"), str(total))
    tblPr.append(tblW)
    indent = OxmlElement("w:tblInd")
    indent.set(qn("w:type"), "dxa"); indent.set(qn("w:w"), "0")
    tblPr.append(indent)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    grid = table._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))
    for row in table.rows:
        for cell, w in zip(row.cells, widths):
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW"); tcPr.append(tcW)
            tcW.set(qn("w:type"), "dxa"); tcW.set(qn("w:w"), str(w))
for table in doc.tables:
    table.alignment = 1  # center
    for row in table.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.space_before = Pt(0)
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(8)

roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
fig_no = 0
tab_no = 0
for para in doc.paragraphs:
    if para.style.name == "Image Caption" and para.text.strip():
        fig_no += 1
        run = para.runs[0] if para.runs else para.add_run()
        run.text = f"Fig. {fig_no}. " + run.text
    elif para.style.name == "Table Caption" and para.text.strip():
        run = para.runs[0] if para.runs else para.add_run()
        run.text = f"TABLE {roman[tab_no]}. " + run.text
        tab_no += 1
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER

# Affiliation centred.
for para in doc.paragraphs:
    if para.text.startswith("Calloway Institute"):
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        break

# --- section breaks: 1-col title, 2-col body, 1-col wide floats ---
body = doc.element.body
final_sectPr = body.find(qn("w:sectPr"))

def make_sectPr(cols):
    sectPr = OxmlElement("w:sectPr")
    footnotePr = final_sectPr.find(qn("w:footnotePr"))
    if footnotePr is not None:
        sectPr.append(deepcopy(footnotePr))
    type_el = OxmlElement("w:type")
    type_el.set(qn("w:val"), "continuous")
    sectPr.append(type_el)
    for tag in ("w:pgSz", "w:pgMar"):
        el = final_sectPr.find(qn(tag))
        if el is not None:
            sectPr.append(deepcopy(el))
    cols_el = OxmlElement("w:cols")
    cols_el.set(qn("w:space"), "360")  # 0.25 inch gutter
    if cols == 2:
        cols_el.set(qn("w:num"), "2")
    sectPr.append(cols_el)
    return sectPr

def end_section_at(paragraph_element, cols):
    """Mark paragraph_element as the last paragraph of a `cols`-column section."""
    pPr = paragraph_element.find(qn("w:pPr"))
    if pPr is None:
        pPr = OxmlElement("w:pPr")
        paragraph_element.insert(0, pPr)
    pPr.append(make_sectPr(cols))

def empty_para_before(element):
    p = OxmlElement("w:p")
    element.addprevious(p)
    return p

def empty_para_after(element):
    p = OxmlElement("w:p")
    element.addnext(p)
    return p

# Final (body) section: two columns.
_cols = OxmlElement("w:cols")
_docGrid = final_sectPr.find(qn("w:docGrid"))
if _docGrid is not None:
    _docGrid.addprevious(_cols)
else:
    final_sectPr.append(_cols)
cols_el = final_sectPr.find(qn("w:cols"))
cols_el.set(qn("w:num"), "2")
cols_el.set(qn("w:space"), "360")

# Title/abstract single column: end that section just before Introduction.
for para in doc.paragraphs:
    if para.text.startswith("Abstract"):
        end_section_at(empty_para_before(para._element), 1)
        break

# Wide floats in single-column sections.  Identify by document order.
# Figures: image paragraph + following caption paragraph.
image_paras = []
for para in doc.paragraphs:
    if para._element.xpath(".//a:blip"):
        image_paras.append(para)
for i, para in enumerate(image_paras):
    if i not in wide_figs:
        continue
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    end_section_at(empty_para_before(para._element), 2)
    nxt = para._element.getnext()
    # caption paragraph follows the image
    end_section_at(nxt if nxt is not None and nxt.tag.endswith("}p")
                   else empty_para_after(para._element), 1)

for i, table in enumerate(doc.tables):
    if i not in wide_tables:
        continue
    tbl = table._tbl
    # caption paragraph immediately before the table, if present
    prev = tbl.getprevious()
    start_el = prev if prev is not None and prev.tag.endswith("}p") else tbl
    end_section_at(empty_para_before(start_el), 2)
    end_section_at(empty_para_after(tbl), 1)

out = Path.home() / "workspace/your_files/Alcohol_Is_All_You_Need_IEEE.docx"
doc.save(str(out))
print("saved", out, out.stat().st_size)
