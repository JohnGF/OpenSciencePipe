import logging
import os
import sys
from typing import Optional

import pandas as pd

from src.core.exporters.coword_exporter import escape_latex

logger = logging.getLogger(__name__)


def _format_shared_keywords(raw, max_terms: int = 6) -> str:
    """Normalizes a shared_keywords cell (list or ';'/'-joined string) into LaTeX-safe text."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    if isinstance(raw, (list, tuple)):
        terms = [str(t).strip() for t in raw if str(t).strip()]
    else:
        terms = [t.strip() for t in str(raw).replace(";", ",").split(",") if t.strip()]
    return ", ".join(escape_latex(t) for t in terms[:max_terms])


def _render_transitions_tex(transitions_df: pd.DataFrame) -> list:
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\caption{Keyword Thematic Evolution: Period-to-Period Transitions}")
    tex.append(r"\label{tab:thematic_evolution_transitions}")
    tex.append(r"\footnotesize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\begin{tabular}{p{0.09\linewidth} p{0.09\linewidth} p{0.22\linewidth} p{0.22\linewidth} p{0.16\linewidth} r r p{0.10\linewidth}}")
    tex.append(r"\toprule")
    tex.append(
        r"\textbf{From} & \textbf{To} & \textbf{Source Theme} & \textbf{Target Theme} & \textbf{Shared Keywords} & \textbf{Incl.} & \textbf{Jacc.} & \textbf{Type} \\"
    )
    tex.append(r"\midrule")
    if transitions_df is None or transitions_df.empty:
        tex.append(
            r"\multicolumn{8}{p{0.95\linewidth}}{\scriptsize \textit{No thematic transitions detected for the analyzed periods.}} \\"
        )
    else:
        for _, row in transitions_df.iterrows():
            tex.append(
                "{} & {} & {} & {} & {} & {:.3f} & {:.3f} & {} \\\\".format(
                    escape_latex(row.get("source_period", "")),
                    escape_latex(row.get("target_period", "")),
                    escape_latex(row.get("source_theme", "")),
                    escape_latex(row.get("target_theme", "")),
                    _format_shared_keywords(row.get("shared_keywords")),
                    float(pd.to_numeric(pd.Series([row.get("inclusion_index", 0.0)]), errors="coerce").fillna(0.0).iloc[0]),
                    float(pd.to_numeric(pd.Series([row.get("jaccard", 0.0)]), errors="coerce").fillna(0.0).iloc[0]),
                    escape_latex(row.get("transition_type", "")),
                )
            )
    tex.append(r"\bottomrule")
    tex.append(
        r"\multicolumn{8}{p{0.95\linewidth}}{\scriptsize \textit{Note: Incl. is the Cobo et al. (2011) inclusion index $|K_A \cap K_B| / \min(|K_A|, |K_B|)$; Jacc. is $|K_A \cap K_B| / |K_A \cup K_B|$.}} \\"
    )
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    return tex


def _render_lifecycle_tex(lifecycle_df: pd.DataFrame) -> list:
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\caption{Theme Lifecycle Statuses per Period}")
    tex.append(r"\label{tab:thematic_evolution_lifecycle}")
    tex.append(r"\footnotesize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\begin{tabular}{p{0.14\linewidth} p{0.34\linewidth} p{0.16\linewidth} p{0.26\linewidth}}")
    tex.append(r"\toprule")
    tex.append(r"\textbf{Period} & \textbf{Theme} & \textbf{Status} & \textbf{Related Themes} \\")
    tex.append(r"\midrule")
    if lifecycle_df is None or lifecycle_df.empty:
        tex.append(
            r"\multicolumn{4}{p{0.95\linewidth}}{\scriptsize \textit{No theme lifecycle records available.}} \\"
        )
    else:
        for _, row in lifecycle_df.iterrows():
            tex.append(
                "{} & {} & {} & {} \\\\".format(
                    escape_latex(row.get("period_label", "")),
                    escape_latex(row.get("theme_name", "")),
                    escape_latex(row.get("status", "")),
                    escape_latex(row.get("related_themes", "")),
                )
            )
    tex.append(r"\bottomrule")
    tex.append(
        r"\multicolumn{4}{p{0.95\linewidth}}{\scriptsize \textit{Note: statuses follow the conventional thematic-evolution typology (persisting, split, merge, emerged, disappeared).}} \\"
    )
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    return tex


def export_thematic_evolution_table(
    output_dir: str,
    transitions_df: Optional[pd.DataFrame] = None,
    lifecycle_df: Optional[pd.DataFrame] = None,
) -> str:
    """Writes tables/tab_thematic_evolution.tex summarizing thematic transitions and lifecycle statuses."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_thematic_evolution.tex")
    top_fpath = os.path.join(output_dir, "tab_thematic_evolution.tex")

    tex = "\n\n".join(
        _render_transitions_tex(transitions_df) + _render_lifecycle_tex(lifecycle_df)
    )
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(tex + "\n")
    with open(top_fpath, "w", encoding="utf-8") as f:
        f.write(tex + "\n")
    n_trans = 0 if transitions_df is None else len(transitions_df)
    n_life = 0 if lifecycle_df is None else len(lifecycle_df)
    logger.info(
        "Generated %s with %d transitions and %d lifecycle records.", fpath, n_trans, n_life
    )
    return fpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[+] %(message)s")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_thematic_evolution_table(out_dir)
