import logging
import os
from typing import Optional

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


def _to_int(value, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def export_bradford_table(
    output_dir: str,
    zones_df: pd.DataFrame,
    sources_df: Optional[pd.DataFrame] = None,
) -> str:
    """Write tables/tab_bradford_zones.tex with Bradford zone summary and top sources."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_bradford_zones.tex")

    if zones_df is None or zones_df.empty:
        logger.warning("Empty zones_df; skipping Bradford table export.")
        return ""

    tex = [
        r"\begin{table}[htbp]",
        r"\caption{Bradford's Law Zone Partition of Sources by Article Volume}",
        r"\label{tab:bradford_zones}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{r l r r r r}",
        r"\toprule",
        r"\textbf{Zone} & \textbf{Label} & \textbf{Sources} & \textbf{Articles} & \textbf{\% Sources} & \textbf{\% Articles} \\",
        r"\midrule",
    ]
    for _, row in zones_df.iterrows():
        zone = _to_int(row.get("zone"))
        label = escape_latex(row.get("label", f"Zone {zone}"))
        n_sources = _to_int(row.get("n_sources"))
        n_articles = _to_int(row.get("n_articles"))
        pct_sources = _to_float(row.get("pct_sources"))
        pct_articles = _to_float(row.get("pct_articles"))
        tex.append(
            f"{zone} & {label} & {n_sources} & {n_articles} & {pct_sources:.1f} & {pct_articles:.1f} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    if sources_df is not None and not sources_df.empty:
        top_sources = sources_df.sort_values(
            by=["articles", "source"], ascending=[False, True]
        ).head(20)
        tex.extend(
            [
                "",
                r"\begin{table}[htbp]",
                r"\caption{Top Sources Ranked by Article Count with Bradford Zone Assignment}",
                r"\label{tab:bradford_top_sources}",
                r"\footnotesize",
                r"\setlength{\tabcolsep}{4pt}",
                r"\begin{tabular}{r p{0.42\linewidth} r r r}",
                r"\toprule",
                r"\textbf{Rank} & \textbf{Source} & \textbf{Articles} & \textbf{Cumulative} & \textbf{Zone} \\",
                r"\midrule",
            ]
        )
        for _, row in top_sources.iterrows():
            rank = _to_int(row.get("rank"))
            source = escape_latex(row.get("source", ""))
            articles = _to_int(row.get("articles"))
            cum = _to_int(row.get("cum_articles"))
            zone = _to_int(row.get("zone"))
            tex.append(f"{rank} & {source} & {articles} & {cum} & {zone} \\\\")
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    with open(fpath, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    logger.info("Generated %s", fpath)
    return fpath


def export_author_impact_table(
    output_dir: str,
    author_metrics_df: pd.DataFrame,
    top_n: int = 15,
) -> str:
    """Write tables/tab_author_impact.tex with top-N author impact metrics."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_author_impact.tex")

    if author_metrics_df is None or author_metrics_df.empty:
        logger.warning("Empty author_metrics_df; skipping author impact table export.")
        return ""

    top = author_metrics_df.sort_values(
        by=["papers", "total_citations", "author"], ascending=[False, False, True]
    ).head(max(1, int(top_n)))

    tex = [
        r"\begin{table}[htbp]",
        r"\caption{Top Author Impact Metrics (h/g/m-index, Dominance Factor)}",
        r"\label{tab:author_impact}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{r p{0.22\linewidth} r r r r r r r r}",
        r"\toprule",
        r"\textbf{\#} & \textbf{Author} & \textbf{Papers} & \textbf{Citations} & \textbf{h} & \textbf{g} & \textbf{m} & \textbf{Dominance} & \textbf{First Yr} & \textbf{Last Yr} \\",
        r"\midrule",
    ]
    for i, (_, row) in enumerate(top.iterrows(), start=1):
        author = escape_latex(row.get("author", ""))
        papers = _to_int(row.get("papers"))
        citations = _to_int(row.get("total_citations"))
        h_index = _to_int(row.get("h_index"))
        g_index = _to_int(row.get("g_index"))
        m_index = _to_float(row.get("m_index"))
        dominance = _to_float(row.get("dominance_factor"))
        first_year = _to_int(row.get("first_year"))
        last_year = _to_int(row.get("last_year"))
        tex.append(
            f"{i} & {author} & {papers} & {citations} & {h_index} & {g_index} "
            f"& {m_index:.3f} & {dominance:.3f} & {first_year} & {last_year} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    with open(fpath, "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    logger.info("Generated %s", fpath)
    return fpath
