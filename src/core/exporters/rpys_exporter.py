"""LaTeX table exporter for Reference Publication Year Spectroscopy (RPYS)."""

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


def render_rpys_tex(peaks_df: pd.DataFrame, max_rows: int = 15) -> str:
    """Renders an IEEEtran-compatible LaTeX table of RPYS peak years."""
    ranked = peaks_df.copy()
    if "deviation" in ranked.columns:
        ranked = ranked.sort_values(by="deviation", ascending=False)
    ranked = ranked.head(max_rows)

    tex: List[str] = [
        r"\begin{table}[htbp]",
        r"\caption{Reference Publication Year Spectroscopy (RPYS) Peak Years}",
        r"\label{tab:rpys}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{r r r p{0.52\linewidth}}",
        r"\toprule",
        r"\textbf{Year} & \textbf{Ref Count} & \textbf{5-Yr Deviation} & \textbf{Top Cited Reference} \\",
        r"\midrule",
    ]

    for _, row in ranked.iterrows():
        year_raw = row.get("year")
        year_str = str(_to_int(year_raw)) if pd.notna(year_raw) else "--"
        ref_count = _to_int(row.get("ref_count", 0))
        deviation = _to_float(row.get("deviation", 0.0))
        top_ref_raw = str(row.get("top_references", "") or "")
        if len(top_ref_raw) > 120:
            top_ref_raw = top_ref_raw[:117] + "..."
        top_ref = escape_latex(top_ref_raw) if top_ref_raw else "--"
        tex.append(
            f"{year_str} & {ref_count:,} & {deviation:+.1f} & {top_ref} \\\\"
        )

    tex.extend(
        [
            r"\bottomrule",
            r"\multicolumn{4}{p{0.95\linewidth}}{\scriptsize \textit{Note: Deviation is computed as cited reference count minus the 5-year centered rolling median (Marx et al., 2014).}} \\",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(tex)


def export_rpys_table(
    output_dir: str,
    peaks_df: Optional[pd.DataFrame] = None,
) -> str:
    """Writes tables/tab_rpys.tex from RPYS peak years."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_rpys.tex")

    if peaks_df is None:
        peaks_csv = os.path.join(output_dir, "data", "rpys_peaks.csv")
        if not os.path.exists(peaks_csv):
            peaks_csv = os.path.join(output_dir, "rpys_peaks.csv")
        if os.path.exists(peaks_csv):
            peaks_df = pd.read_csv(peaks_csv)

    if peaks_df is None or peaks_df.empty:
        logger.warning("Empty RPYS peaks; writing placeholder table.")
        placeholder = (
            "% RPYS Table (no peak years detected)\n"
            "\\begin{table}[htbp]\n"
            "\\caption{Reference Publication Year Spectroscopy (RPYS) Peak Years}\n"
            "\\label{tab:rpys}\n"
            "\\centering\n"
            "\\textit{No RPYS peak years detected in corpus.}\n"
            "\\end{table}\n"
        )
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(placeholder)
        return fpath

    tex = render_rpys_tex(peaks_df)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(tex)
    logger.info(f"Generated {fpath} with {len(peaks_df)} RPYS peak rows.")
    return fpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[+] %(message)s")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_rpys_table(out_dir)
