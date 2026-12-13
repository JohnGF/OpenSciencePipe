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


def render_aggregated_coupling_tex(
    nodes_df: pd.DataFrame,
    entity_type: str = "source",
    top_n: int = 15,
) -> str:
    """Render an IEEEtran-compatible LaTeX table for aggregated bibliographic coupling."""
    top_nodes = nodes_df.sort_values(
        by=["papers", "unique_references", "entity"],
        ascending=[False, False, True],
    ).head(max(1, int(top_n)))

    entity_label = escape_latex(entity_type.title())
    tex = [
        r"\begin{table}[htbp]",
        f"\\caption{{Top {entity_label}s in Aggregated Bibliographic Coupling Network}}",
        r"\label{tab:aggregated_coupling}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{p{0.34\linewidth} r r r r}",
        r"\toprule",
        r"\textbf{Entity} & \textbf{Papers} & \textbf{Unique Refs} & \textbf{Cluster} & \textbf{Weighted Degree} \\",
        r"\midrule",
    ]

    for _, row in top_nodes.iterrows():
        entity = escape_latex(row.get("entity", ""))
        papers = int(pd.to_numeric(pd.Series([row.get("papers", 0)]), errors="coerce").fillna(0).iloc[0])
        unique_refs = int(pd.to_numeric(pd.Series([row.get("unique_references", 0)]), errors="coerce").fillna(0).iloc[0])
        cluster = int(pd.to_numeric(pd.Series([row.get("cluster", 0)]), errors="coerce").fillna(0).iloc[0])
        weighted_degree = float(pd.to_numeric(pd.Series([row.get("weighted_degree", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        tex.append(
            f"{entity} & {papers} & {unique_refs} & {cluster} & {weighted_degree:.3f} \\\\"
        )

    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(tex)


def export_aggregated_coupling_table(
    output_dir: str,
    nodes_df: Optional[pd.DataFrame] = None,
    entity_type: str = "source",
) -> str:
    """Write tables/tab_aggregated_coupling.tex from aggregated coupling nodes_df or CSV."""
    if nodes_df is None:
        candidates = [
            os.path.join(output_dir, "data", f"aggregated_coupling_{entity_type}_nodes.csv"),
            os.path.join(output_dir, "data", "aggregated_coupling_nodes.csv"),
            os.path.join(output_dir, f"aggregated_coupling_{entity_type}_nodes.csv"),
            os.path.join(output_dir, "aggregated_coupling_nodes.csv"),
        ]
        for csv_path in candidates:
            if os.path.exists(csv_path):
                nodes_df = pd.read_csv(csv_path)
                break

    if nodes_df is None or nodes_df.empty:
        logger.warning("Empty or missing aggregated coupling nodes_df; skipping table export.")
        return ""

    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_aggregated_coupling.tex")

    tex = render_aggregated_coupling_tex(nodes_df, entity_type=entity_type)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(tex)

    logger.info(f"Generated {fpath} with {len(nodes_df)} aggregated coupling entities.")
    return fpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[+] %(message)s")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_aggregated_coupling_table(out_dir)
