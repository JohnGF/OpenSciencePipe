import logging
import os
import sys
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


def _format_authors_list(raw, max_terms: int = 5) -> str:
    """Normalizes a top_authors cell into a LaTeX-safe comma-separated string."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    if isinstance(raw, (list, tuple)):
        terms = [str(t).strip() for t in raw if str(t).strip()]
    else:
        terms = [t.strip() for t in str(raw).replace(";", ",").split(",") if t.strip()]
    return ", ".join(escape_latex(t) for t in terms[:max_terms])


def render_author_cocitation_tex(
    nodes_df: Optional[pd.DataFrame] = None,
    clusters_df: Optional[pd.DataFrame] = None,
    top_n: int = 15,
) -> str:
    """Render IEEEtran-compatible LaTeX table(s) for author co-citation nodes and clusters."""
    sections = []

    if nodes_df is not None and not nodes_df.empty:
        top_nodes = nodes_df.sort_values(
            by=["citations", "author"], ascending=[False, True]
        ).head(max(1, int(top_n)))

        tex = [
            r"\begin{table}[htbp]",
            r"\caption{Top Cited Authors in Author Co-Citation Network}",
            r"\label{tab:author_cocitation}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{p{0.28\linewidth} r r r r r}",
            r"\toprule",
            r"\textbf{Author} & \textbf{Citations} & \textbf{Cluster} & \textbf{Degree} & \textbf{Weighted Deg.} & \textbf{Betweenness} \\",
            r"\midrule",
        ]
        for _, row in top_nodes.iterrows():
            author = escape_latex(row.get("author", ""))
            citations = int(pd.to_numeric(pd.Series([row.get("citations", 0)]), errors="coerce").fillna(0).iloc[0])
            cluster = int(pd.to_numeric(pd.Series([row.get("cluster", 0)]), errors="coerce").fillna(0).iloc[0])
            degree = int(pd.to_numeric(pd.Series([row.get("degree", 0)]), errors="coerce").fillna(0).iloc[0])
            w_deg = float(pd.to_numeric(pd.Series([row.get("weighted_degree", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
            betw = float(pd.to_numeric(pd.Series([row.get("betweenness", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
            tex.append(
                f"{author} & {citations} & {cluster} & {degree} & {w_deg:.3f} & {betw:.3f} \\\\"
            )
        tex.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
            ]
        )
        sections.append("\n".join(tex))

    if clusters_df is not None and not clusters_df.empty:
        tex = [
            r"\begin{table}[htbp]",
            r"\caption{Author Co-Citation Clusters Summary}",
            r"\label{tab:author_cocitation_clusters}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{r p{0.22\linewidth} r r p{0.40\linewidth}}",
            r"\toprule",
            r"\textbf{Cluster} & \textbf{Lead Author} & \textbf{Size} & \textbf{Total Citations} & \textbf{Top Authors} \\",
            r"\midrule",
        ]
        for _, row in clusters_df.iterrows():
            cid = int(pd.to_numeric(pd.Series([row.get("cluster", 0)]), errors="coerce").fillna(0).iloc[0])
            label = escape_latex(row.get("label", ""))
            size = int(pd.to_numeric(pd.Series([row.get("size", 0)]), errors="coerce").fillna(0).iloc[0])
            total_cit = int(pd.to_numeric(pd.Series([row.get("total_citations", 0)]), errors="coerce").fillna(0).iloc[0])
            top_auth = _format_authors_list(row.get("top_authors"))
            tex.append(
                f"{cid} & {label} & {size} & {total_cit} & {top_auth} \\\\"
            )
        tex.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
            ]
        )
        sections.append("\n".join(tex))

    return "\n\n".join(sections)


def export_author_cocitation_table(
    output_dir: str,
    nodes_df: Optional[pd.DataFrame] = None,
    clusters_df: Optional[pd.DataFrame] = None,
) -> str:
    """Write tables/tab_author_cocitation.tex from author co-citation nodes and/or clusters."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_author_cocitation.tex")

    if nodes_df is None:
        nodes_csv = os.path.join(output_dir, "data", "author_cocitation_nodes.csv")
        if not os.path.exists(nodes_csv):
            nodes_csv = os.path.join(output_dir, "author_cocitation_nodes.csv")
        if os.path.exists(nodes_csv):
            nodes_df = pd.read_csv(nodes_csv)

    if clusters_df is None:
        clusters_csv = os.path.join(output_dir, "data", "author_cocitation_clusters.csv")
        if not os.path.exists(clusters_csv):
            clusters_csv = os.path.join(output_dir, "author_cocitation_clusters.csv")
        if os.path.exists(clusters_csv):
            clusters_df = pd.read_csv(clusters_csv)

    has_nodes = nodes_df is not None and not nodes_df.empty
    has_clusters = clusters_df is not None and not clusters_df.empty
    if not has_nodes and not has_clusters:
        logger.warning(
            "No author co-citation nodes or clusters found in %s; skipping table export.",
            output_dir,
        )
        return ""

    tex = render_author_cocitation_tex(nodes_df=nodes_df, clusters_df=clusters_df)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(tex)

    logger.info("Generated %s", fpath)
    return fpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[+] %(message)s")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_author_cocitation_table(out_dir)
