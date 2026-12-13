import os
import sys
import pandas as pd
import logging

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
    out = []
    for ch in s:
        out.append(_LATEX_ESCAPES.get(ch, ch))
    return "".join(out)


def _format_keywords(raw, max_terms: int = 5) -> str:
    """Normalizes a top_keywords cell (list, comma/semicolon string) into a LaTeX-safe string."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    if isinstance(raw, (list, tuple)):
        terms = [str(t).strip() for t in raw if str(t).strip()]
    else:
        terms = [t.strip() for t in str(raw).replace(";", ",").split(",") if t.strip()]
    return ", ".join(escape_latex(t) for t in terms[:max_terms])


def render_coword_themes_tex(themes_df: pd.DataFrame) -> str:
    """Renders the IEEEtran-compatible LaTeX table body for co-word themes."""
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\caption{Co-Word Thematic Clusters and Strategic Quadrants}")
    tex.append(r"\label{tab:coword_themes}")
    tex.append(r"\footnotesize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\begin{tabular}{p{0.26\linewidth} l r r r r p{0.22\linewidth}}")
    tex.append(r"\toprule")
    tex.append(
        r"\textbf{Theme} & \textbf{Quadrant} & \textbf{Size} & \textbf{Total Freq.} & \textbf{Centrality} & \textbf{Density} & \textbf{Top Keywords} \\"
    )
    tex.append(r"\midrule")

    for _, row in themes_df.iterrows():
        theme = escape_latex(row.get("theme_name", f"Cluster {row.get('cluster', '')}"))
        quadrant = escape_latex(row.get("quadrant", ""))
        size = int(pd.to_numeric(pd.Series([row.get("size", 0)]), errors="coerce").fillna(0).iloc[0])
        total_freq = int(pd.to_numeric(pd.Series([row.get("total_frequency", 0)]), errors="coerce").fillna(0).iloc[0])
        centrality = float(pd.to_numeric(pd.Series([row.get("centrality", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        density = float(pd.to_numeric(pd.Series([row.get("density", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        keywords = _format_keywords(row.get("top_keywords"))
        tex.append(
            f"{theme} & {quadrant} & {size} & {total_freq} & {centrality:.3f} & {density:.3f} & {keywords} \\\\"
        )

    tex.append(r"\bottomrule")
    tex.append(
        r"\multicolumn{7}{p{0.95\linewidth}}{\scriptsize \textit{Note: Centrality and density follow the Callon strategic-diagram convention; quadrants classify themes as Motor, Basic, Niche, or Emerging/Declining.}} \\"
    )
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    return "\n".join(tex)


def export_coword_themes_table(output_dir: str = "pipeline_results", themes_df: pd.DataFrame = None, force: bool = False):
    """Generates tables/tab_coword_themes.tex from coword themes (DataFrame or data/coword_themes.csv)."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_coword_themes.tex")
    top_fpath = os.path.join(output_dir, "tab_coword_themes.tex")

    if not force and os.path.exists(fpath) and os.path.getsize(fpath) > 100:
        return fpath

    if themes_df is None:
        themes_csv = os.path.join(output_dir, "data", "coword_themes.csv")
        if not os.path.exists(themes_csv):
            themes_csv = os.path.join(output_dir, "coword_themes.csv")
        if not os.path.exists(themes_csv):
            logger.warning(f"Could not find coword themes in {output_dir}; skipping table export.")
            return None
        themes_df = pd.read_csv(themes_csv)

    if themes_df is None or themes_df.empty:
        logger.warning("Empty coword themes dataframe; skipping table export.")
        return None

    tex = render_coword_themes_tex(themes_df)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(tex)
    with open(top_fpath, "w", encoding="utf-8") as f:
        f.write(tex)
    logger.info(f"Generated {fpath} with {len(themes_df)} co-word themes.")
    return fpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[+] %(message)s")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_coword_themes_table(out_dir, force=True)
