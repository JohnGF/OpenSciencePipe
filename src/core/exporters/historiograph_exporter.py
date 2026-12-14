import logging
import os
import sys
from typing import List, Optional

import pandas as pd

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


def _to_int(val, default: int = 0) -> int:
    num = pd.to_numeric(pd.Series([val]), errors="coerce").fillna(default).iloc[0]
    return int(round(float(num)))


def _to_float(val, default: float = 0.0) -> float:
    num = pd.to_numeric(pd.Series([val]), errors="coerce").fillna(default).iloc[0]
    return float(num)


def render_historiograph_tex(
    nodes_df: pd.DataFrame,
    paths: Optional[List[List[str]]] = None,
    max_rows: int = 20,
) -> str:
    """Renders an IEEEtran-compatible LaTeX table of top historiographic milestone papers."""
    ranked = nodes_df.copy()
    sort_cols = [c for c in ("is_main_path", "main_path_score", "lcs", "gcs") if c in ranked.columns]
    if sort_cols:
        ranked = ranked.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
    ranked = ranked.head(max_rows)

    tex: List[str] = [
        r"\begin{table}[htbp]",
        r"\caption{Historiographic Direct-Citation Milestone Papers (SPC Main-Path Analysis)}",
        r"\label{tab:historiograph}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{r p{0.34\linewidth} r r r l}",
        r"\toprule",
        r"\textbf{Year} & \textbf{Paper} & \textbf{LCS} & \textbf{GCS} & \textbf{SPC Score} & \textbf{Main Path} \\",
        r"\midrule",
    ]

    for _, row in ranked.iterrows():
        year_raw = row.get("year")
        year_str = str(_to_int(year_raw)) if pd.notna(year_raw) else "--"
        label = escape_latex(row.get("label", row.get("paper_id", "")))
        lcs = _to_int(row.get("lcs", 0))
        gcs = _to_int(row.get("gcs", 0))
        spc = _to_float(row.get("main_path_score", 0.0))
        is_mp = bool(row.get("is_main_path", False))
        mp_flag = "Yes" if is_mp else "No"
        tex.append(f"{year_str} & {label} & {lcs:,} & {gcs:,} & {spc:.1f} & {mp_flag} \\\\")

    path_note = ""
    if paths:
        longest = max(len(p) for p in paths)
        path_note = f" Extracted {len(paths)} chronological main path(s) (max chain length {longest} papers)."

    tex.extend(
        [
            r"\bottomrule",
            rf"\multicolumn{{6}}{{p{{0.95\linewidth}}}}{{\scriptsize \textit{{Note: LCS = Local Citation Score (in-corpus citations); GCS = Global Citation Score; SPC = Hummon--Doreian Search Path Count.{escape_latex(path_note)}}}}} \\",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(tex)


def export_historiograph_table(
    output_dir: str,
    nodes_df: Optional[pd.DataFrame] = None,
    paths: Optional[List[List[str]]] = None,
) -> str:
    """Writes tables/tab_historiograph.tex from historiograph milestone nodes."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_historiograph.tex")

    if nodes_df is None:
        nodes_csv = os.path.join(output_dir, "data", "historiograph_nodes.csv")
        if not os.path.exists(nodes_csv):
            nodes_csv = os.path.join(output_dir, "historiograph_nodes.csv")
        if os.path.exists(nodes_csv):
            nodes_df = pd.read_csv(nodes_csv)

    if nodes_df is None or nodes_df.empty:
        logger.warning("Empty historiograph nodes; writing placeholder table.")
        placeholder = (
            "% Historiograph Table (no internal citation paths)\n"
            "\\begin{table}[htbp]\n"
            "\\caption{Historiographic Direct-Citation Milestone Papers}\n"
            "\\label{tab:historiograph}\n"
            "\\centering\n"
            "\\textit{No internal citation paths detected in corpus.}\n"
            "\\end{table}\n"
        )
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(placeholder)
        return fpath

    tex = render_historiograph_tex(nodes_df, paths=paths)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(tex)
    logger.info(f"Generated {fpath} with {len(nodes_df)} historiograph nodes.")
    return fpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[+] %(message)s")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_historiograph_table(out_dir)
