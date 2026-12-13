"""Scientometric Tool Comparison Matrix exporter.

Renders an IEEEtran-compatible LaTeX table comparing OpenSciencePipe against
established science-mapping tools (bibliometrix, VOSviewer, CiteSpace, SciMAT,
CitNetExplorer) across key analysis capabilities.
"""

import logging
import os

logger = logging.getLogger(__name__)

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text) -> str:
    """Escapes LaTeX special characters in arbitrary text."""
    s = "" if text is None else str(text)
    if s.lower() == "nan":
        return ""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in s)


TOOLS = ["OpenSciencePipe", "bibliometrix", "VOSviewer", "CiteSpace", "SciMAT", "CitNetExplorer"]

# Each row: (capability, {tool: "Yes" | "Partial" | "No"})
CAPABILITY_MATRIX = [
    (
        "Multi-Source API Collection (OpenAlex/S2/Crossref)",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Partial", "VOSviewer": "No",
         "CiteSpace": "No", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
    (
        "Co-Word Network & Callon Strategic Diagram",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Partial", "VOSviewer": "Partial",
         "CiteSpace": "Partial", "SciMAT": "Yes", "CitNetExplorer": "No"},
    ),
    (
        "Keyword Thematic Evolution (Time Slices)",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Yes", "VOSviewer": "No",
         "CiteSpace": "Yes", "SciMAT": "Yes", "CitNetExplorer": "No"},
    ),
    (
        "Author & Source Co-Citation (ACA / JCA)",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Yes", "VOSviewer": "Yes",
         "CiteSpace": "Yes", "SciMAT": "Partial", "CitNetExplorer": "No"},
    ),
    (
        "Historiographic Direct-Citation Paths (SPC)",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Partial", "VOSviewer": "No",
         "CiteSpace": "Partial", "SciMAT": "No", "CitNetExplorer": "Yes"},
    ),
    (
        "RPYS & Bradford / Lotka Laws",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Partial", "VOSviewer": "No",
         "CiteSpace": "No", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
    (
        "Three-Field Sankey & Aggregated Coupling",
        {"OpenSciencePipe": "Yes", "bibliometrix": "Yes", "VOSviewer": "No",
         "CiteSpace": "No", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
    (
        "BERTopic + LLM Topic Naming",
        {"OpenSciencePipe": "Yes", "bibliometrix": "No", "VOSviewer": "No",
         "CiteSpace": "Partial", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
    (
        "GPU Acceleration (cuGraph / RAPIDS)",
        {"OpenSciencePipe": "Yes", "bibliometrix": "No", "VOSviewer": "No",
         "CiteSpace": "No", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
    (
        "Automated Screening & Meta-Analysis",
        {"OpenSciencePipe": "Yes", "bibliometrix": "No", "VOSviewer": "No",
         "CiteSpace": "No", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
    (
        "Camera-Ready IEEEtran LaTeX Export",
        {"OpenSciencePipe": "Yes", "bibliometrix": "No", "VOSviewer": "No",
         "CiteSpace": "No", "SciMAT": "No", "CitNetExplorer": "No"},
    ),
]

_VALUE_TEX = {
    "Yes": r"\checkmark",
    "Partial": "Partial",
    "No": "--",
}


def _cell_tex(value: str) -> str:
    key = str(value).strip().lower()
    if key in {"yes", "partial", "no"}:
        return _VALUE_TEX[key.capitalize()]
    return escape_latex(value)


def render_tool_comparison_tex() -> str:
    """Renders the full IEEEtran LaTeX table for the tool comparison matrix."""
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\caption{Scientometric Tool Comparison Matrix: OpenSciencePipe vs. Established Science-Mapping Tools}")
    tex.append(r"\label{tab:tool_comparison}")
    tex.append(r"\footnotesize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\begin{tabular}{p{0.34\linewidth} c c c c c c}")
    tex.append(r"\toprule")
    header = " & ".join([r"\textbf{Capability}"] + [rf"\textbf{{{escape_latex(t)}}}" for t in TOOLS])
    tex.append(header + r" \\")
    tex.append(r"\midrule")
    for capability, values in CAPABILITY_MATRIX:
        row = [escape_latex(capability)] + [_cell_tex(values.get(tool, "No")) for tool in TOOLS]
        tex.append(" & ".join(row) + r" \\")
    tex.append(r"\bottomrule")
    tex.append(
        r"\multicolumn{7}{p{0.95\linewidth}}{\scriptsize \textit{Note: \checkmark{} = full native support; "
        r"Partial = supported with limitations or via external steps; -- = not supported. "
        r"Assessed against each tool's documented feature set.}} \\"
    )
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    return "\n".join(tex)


def export_tool_comparison_table(output_dir: str = ".", force: bool = False) -> str:
    """Writes tables/tab_tool_comparison.tex under output_dir.

    Returns the path of the written (or pre-existing, when force=False) table.
    """
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_tool_comparison.tex")

    if not force and os.path.exists(fpath) and os.path.getsize(fpath) > 100:
        logger.info("Tool comparison table already exists at %s; skipping (use force=True).", fpath)
        return fpath

    tex = render_tool_comparison_tex()
    with open(fpath, "w", encoding="utf-8") as fh:
        fh.write(tex + "\n")
    logger.info("Wrote tool comparison table to %s", fpath)
    return fpath
