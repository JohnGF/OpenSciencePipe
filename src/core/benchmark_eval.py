"""Science-Mapping Benchmark Evaluation suite.

Provides:
- run_synthetic_scientometric_benchmark(): runs a deterministic synthetic
  corpus through all scientometric analyzers and records runtime plus a key
  validation metric per method.
- inspect_published_tool_benchmarks(): summarizes the published per-tool
  benchmark JSONs in data/benchmarks.
- export_benchmark_summary_table(): renders an IEEEtran LaTeX summary table.
"""

import glob
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import polars as pl

from src.core.aggregated_coupling import AggregatedCouplingAnalyzer
from src.core.author_cocitation import AuthorCoCitationAnalyzer
from src.core.coword import CoWordAnalyzer
from src.core.historiograph import HistoriographAnalyzer
from src.core.rpys import RPYSAnalyzer
from src.core.scientometrics import (
    BradfordAnalyzer,
    LotkaAnalyzer,
    SourceCoCitationAnalyzer,
)
from src.core.three_field import ThreeFieldAnalyzer
from src.core.thematic_evolution import ThematicEvolutionAnalyzer
from src.core.exporters.tool_comparison_exporter import escape_latex

logger = logging.getLogger(__name__)

BENCHMARK_COLUMNS = [
    "method",
    "items_or_nodes",
    "edges_or_links",
    "runtime_ms",
    "metric_name",
    "metric_value",
]

PUBLISHED_TOOL_PATTERNS = (
    "*vosviewer*",
    "*bibliometrix*",
    "*citespace*",
    "*citnetexplorer*",
    "*bibexcel*",
    "*gephi*",
)

PUBLISHED_BENCHMARK_COLUMNS = [
    "benchmark_file",
    "target_tool",
    "domain",
    "total_records",
    "num_top_keywords",
    "top_keywords",
    "num_top_countries",
    "top_countries",
    "num_top_authors",
    "num_clusters",
    "ground_truth_targets",
]

# ---------------------------------------------------------------------------
# Deterministic synthetic corpus
# ---------------------------------------------------------------------------

_SYNTH_SEED = 42
_SYNTH_N_PAPERS = 120

_THEME_KEYWORDS = {
    "network": ["network analysis", "social network", "complex networks", "graph theory"],
    "mapping": ["science mapping", "bibliometrics", "scientometrics", "knowledge domain"],
    "ml": ["machine learning", "deep learning", "neural networks", "classification"],
    "health": ["public health", "epidemiology", "clinical trial", "health policy"],
}

_SYNTH_SOURCES = [
    ("Journal of Informetrics", 28),
    ("Scientometrics", 24),
    ("Research Policy", 18),
    ("Journal of Documentation", 14),
    ("PloS One", 12),
    ("arXiv Preprint Server", 10),
    ("Lecture Notes in CS", 8),
    ("EPJ Data Science", 6),
]

_SYNTH_AUTHORS = [
    "Garfield, E.", "Small, H.", "Leydesdorff, L.", "Callon, M.",
    "Cobo, M. J.", "Marx, W.", "Bornmann, L.", "Waltman, L.",
    "van Eck, N. J.", "Chen, C.", "Blei, D. M.", "Ding, Y.",
]

# Large synthetic author pool with Zipfian selection probabilities so productivity
# follows a Lotka-like inverse-power tail (many 1-paper authors, few prolific ones).
_SYNTH_AUTHOR_POOL = [f"Author{i:03d}, A." for i in range(150)]
_SYNTH_AUTHOR_PROBS = 1.0 / (np.arange(1, len(_SYNTH_AUTHOR_POOL) + 1) ** 1.25)
_SYNTH_AUTHOR_PROBS /= _SYNTH_AUTHOR_PROBS.sum()

_SYNTH_JOURNALS_CITED = [
    "Scientometrics", "Journal of Informetrics", "Research Policy",
    "JASIST", "Nature", "Science", "PloS One",
]


def _build_synthetic_corpus() -> pd.DataFrame:
    """Builds a deterministic synthetic scientometric corpus (seed fixed at 42)."""
    rng = np.random.default_rng(_SYNTH_SEED)
    theme_names = list(_THEME_KEYWORDS)
    rows: List[Dict[str, Any]] = []

    # Pre-compute DOIs so references can point at corpus-internal papers.
    dois = [f"10.0000/synth.{2005 + i // 10}.{i + 1:04d}" for i in range(_SYNTH_N_PAPERS)]

    for i in range(_SYNTH_N_PAPERS):
        year = 2005 + (i * 20) // _SYNTH_N_PAPERS  # 2005..2024 spread
        theme = theme_names[i % len(theme_names)]
        kws = list(_THEME_KEYWORDS[theme])
        rng.shuffle(kws)
        keywords = "; ".join(kws[: 2 + int(rng.integers(0, 3))])

        n_authors = 1 + int(rng.integers(0, 3))
        # Zipfian author sampling produces a true Lotka-like inverse-power
        # productivity distribution (many single-paper authors, few prolific).
        pool = _SYNTH_AUTHOR_POOL
        chosen = rng.choice(len(pool), size=n_authors, replace=False, p=_SYNTH_AUTHOR_PROBS)
        authors = "; ".join(pool[int(a)] for a in chosen)

        # Skewed source distribution for a meaningful Bradford curve.
        r = rng.random()
        if r < 0.35:
            source = _SYNTH_SOURCES[0][0]
        else:
            idx = min(len(_SYNTH_SOURCES) - 1, 1 + int(rng.integers(0, len(_SYNTH_SOURCES) - 1)))
            source = _SYNTH_SOURCES[idx][0]

        # References: a mix of internal DOIs (historiograph edges, RPYS years,
        # co-citation signal) and external formatted citations (author/source
        # extraction).
        refs: List[str] = []
        n_internal = int(rng.integers(1, 4))
        for _ in range(n_internal):
            j = int(rng.integers(0, i + 1)) if i > 0 else 0  # cite earlier papers
            refs.append(f"doi:{dois[j]}")
        n_external = int(rng.integers(2, 5))
        for _ in range(n_external):
            ref_year = int(rng.integers(1995, year + 1))
            last = _SYNTH_AUTHORS[int(rng.integers(0, len(_SYNTH_AUTHORS)))].split(",")[0]
            initial = _SYNTH_AUTHORS[int(rng.integers(0, len(_SYNTH_AUTHORS)))].split(", ")[-1].replace(".", "")
            journal = _SYNTH_JOURNALS_CITED[int(rng.integers(0, len(_SYNTH_JOURNALS_CITED)))]
            refs.append(f"{last}, {initial}. ({ref_year}). Some study title. {journal}, 12, 34-56")
        references = "; ".join(refs)

        rows.append(
            {
                "paper_id": f"synth-{i + 1:04d}",
                "DOI": dois[i],
                "Title": f"Synthetic study {i + 1} on {theme} methods",
                "Authors": authors,
                "Year": year,
                "Author Keywords": keywords,
                "Source Title": source,
                "References": references,
                "Cite Count": int(rng.integers(0, 60)),
            }
        )

    return pd.DataFrame(rows)


def _time_call(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


def run_synthetic_scientometric_benchmark() -> pd.DataFrame:
    """Runs the deterministic synthetic corpus through all scientometric analyzers.

    Returns a DataFrame with one row per analyzer: method name, items/nodes,
    edges/links, runtime_ms, and a key validation metric.
    """
    df = _build_synthetic_corpus()
    df_pl = pl.from_pandas(df)
    records: List[Dict[str, Any]] = []

    def add(method, nodes, edges, runtime_ms, metric_name, metric_value):
        records.append(
            {
                "method": method,
                "items_or_nodes": int(nodes),
                "edges_or_links": int(edges),
                "runtime_ms": round(float(runtime_ms), 3),
                "metric_name": metric_name,
                "metric_value": metric_value,
            }
        )

    # 1. Co-word analysis + Callon strategic diagram
    coword = CoWordAnalyzer(min_freq=2)
    res, ms = _time_call(coword.analyze, df_pl)
    add("CoWordAnalyzer", len(res.nodes_df), len(res.edges_df), ms,
        "callon_clusters", int(res.summary.get("num_themes", 0)))

    # 2. Author co-citation (ACA)
    aca = AuthorCoCitationAnalyzer(min_citations=2)
    res, ms = _time_call(aca.analyze, df)
    add("AuthorCoCitationAnalyzer", len(res.nodes_df), len(res.edges_df), ms,
        "aca_clusters", int(res.summary.get("num_clusters", 0)))

    # 3. Keyword thematic evolution across 3 time slices
    periods = [(2005, 2011), (2012, 2018), (2019, 2024)]
    evol = ThematicEvolutionAnalyzer(min_freq=2)
    res, ms = _time_call(evol.analyze, df_pl, periods=periods)
    n_themes = int(len(res.period_themes_df))
    add("ThematicEvolutionAnalyzer", n_themes, int(res.summary.get("num_transitions", 0)), ms,
        "time_slices", int(res.summary.get("num_periods", 0)))

    # 4. Historiograph direct-citation paths (SPC)
    hist = HistoriographAnalyzer(top_n_nodes=40, max_paths=5)
    res, ms = _time_call(hist.analyze, df)
    add("HistoriographAnalyzer", len(res.nodes_df), len(res.edges_df), ms,
        "spc_main_paths", int(res.summary.get("num_paths", 0)))

    # 5. RPYS
    rpys = RPYSAnalyzer(min_year=1990, max_year=2025, peak_zscore=1.0)
    res, ms = _time_call(rpys.analyze, df, top_n_peaks=10)
    peak_year = res.summary.get("top_peak_year")
    add("RPYSAnalyzer", int(res.summary.get("unique_years", 0)),
        int(res.summary.get("total_references", 0)), ms,
        "rpys_peak_year", "--" if peak_year is None else int(peak_year))

    # 6. Three-field Sankey
    three = ThreeFieldAnalyzer(top_n_per_field=10)
    res, ms = _time_call(three.analyze, df)
    add("ThreeFieldAnalyzer", len(res.nodes_df), len(res.links_df), ms,
        "flows_total_papers", int(res.summary.get("total_papers", 0)))

    # 7. Bradford's Law
    bradford = BradfordAnalyzer()
    res, ms = _time_call(bradford.analyze, df)
    add("BradfordAnalyzer", int(res.summary.get("num_sources", 0)), 0, ms,
        "bradford_k", round(float(res.bradford_multiplier), 4))

    # 8. Lotka's Law
    lotka = LotkaAnalyzer()
    res, ms = _time_call(lotka.analyze, df)
    add("LotkaAnalyzer", int(res.summary.get("num_authors", 0)), 0, ms,
        "lotka_beta", round(float(res.beta), 4))

    # 9. Source (journal) co-citation (JCA)
    jca = SourceCoCitationAnalyzer(min_citations=2)
    res, ms = _time_call(jca.analyze, df)
    add("SourceCoCitationAnalyzer", len(res.nodes_df), len(res.edges_df), ms,
        "jca_clusters", int(res.summary.get("num_clusters", 0)))

    # 10. Aggregated bibliographic coupling (by source)
    coupling = AggregatedCouplingAnalyzer(entity_type="source", min_papers=2)
    res, ms = _time_call(coupling.analyze, df)
    add("AggregatedCouplingAnalyzer", len(res.nodes_df), len(res.edges_df), ms,
        "coupling_clusters", int(res.summary.get("num_clusters", 0)))

    return pd.DataFrame(records, columns=BENCHMARK_COLUMNS)


# ---------------------------------------------------------------------------
# Published per-tool benchmark inspection
# ---------------------------------------------------------------------------


def _tool_from_name(path: str, data: Dict[str, Any]) -> str:
    cohort = data.get("tool_cohort")
    if cohort:
        return str(cohort)
    name = os.path.basename(path).lower()
    for key in ("vosviewer", "bibliometrix", "citespace", "citnetexplorer", "bibexcel", "gephi"):
        if key in name:
            return key.capitalize() if key != "vosviewer" else "VOSviewer"
    return "unknown"


def _join_terms(raw: Any, max_terms: int = 6) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple)):
        items = [str(t.get("country") if isinstance(t, dict) else t).strip() for t in raw]
        items = [t for t in items if t]
    else:
        items = [t.strip() for t in str(raw).replace(";", ",").split(",") if t.strip()]
    return ", ".join(items[:max_terms])


def inspect_published_tool_benchmarks(benchmarks_dir: str = "data/benchmarks") -> pd.DataFrame:
    """Loads published tool benchmark JSONs and summarizes each one.

    Returns a DataFrame with target tool, domain, corpus size, and the
    ground-truth scientometric targets stored in each benchmark file.
    """
    records: List[Dict[str, Any]] = []
    seen = set()
    for pattern in PUBLISHED_TOOL_PATTERNS:
        for path in sorted(glob.glob(os.path.join(benchmarks_dir, pattern))):
            if not os.path.isfile(path) or path in seen:
                continue
            seen.add(path)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping unreadable benchmark %s: %s", path, exc)
                continue

            scientometrics = data.get("scientometrics", {}) or {}
            provenance = data.get("corpus_provenance", {}) or {}
            top_keywords = scientometrics.get("top_keywords", []) or []
            top_countries = scientometrics.get("top_countries", []) or []
            top_authors = scientometrics.get("top_authors", []) or []
            clusters = scientometrics.get("clusters", []) or []

            extra = {
                k: v for k, v in scientometrics.items()
                if k not in {"top_keywords", "top_countries", "top_authors", "clusters"}
            }

            records.append(
                {
                    "benchmark_file": os.path.basename(path),
                    "target_tool": _tool_from_name(path, data),
                    "domain": str(data.get("benchmark_title", ""))[:120],
                    "total_records": int(provenance.get("total_records", 0) or 0),
                    "num_top_keywords": len(top_keywords),
                    "top_keywords": _join_terms(top_keywords),
                    "num_top_countries": len(top_countries),
                    "top_countries": _join_terms(top_countries),
                    "num_top_authors": len(top_authors),
                    "num_clusters": len(clusters),
                    "ground_truth_targets": json.dumps(extra, ensure_ascii=False) if extra else "",
                }
            )

    return pd.DataFrame(records, columns=PUBLISHED_BENCHMARK_COLUMNS)


# ---------------------------------------------------------------------------
# LaTeX summary export
# ---------------------------------------------------------------------------


def render_benchmark_summary_tex(bench_df: pd.DataFrame) -> str:
    """Renders an IEEEtran-compatible LaTeX table for the synthetic benchmark run."""
    tex = []
    tex.append(r"\begin{table}[htbp]")
    tex.append(r"\caption{Science-Mapping Benchmark Evaluation: Synthetic Corpus Run Across Scientometric Analyzers}")
    tex.append(r"\label{tab:science_mapping_benchmark}")
    tex.append(r"\footnotesize")
    tex.append(r"\setlength{\tabcolsep}{3pt}")
    tex.append(r"\begin{tabular}{l r r r l c}")
    tex.append(r"\toprule")
    tex.append(r"\textbf{Method} & \textbf{Nodes/Items} & \textbf{Edges/Links} & \textbf{Runtime (ms)} & \textbf{Metric} & \textbf{Value} \\")
    tex.append(r"\midrule")
    for _, row in bench_df.iterrows():
        method = escape_latex(row.get("method", ""))
        nodes = int(pd.to_numeric(pd.Series([row.get("items_or_nodes", 0)]), errors="coerce").fillna(0).iloc[0])
        edges = int(pd.to_numeric(pd.Series([row.get("edges_or_links", 0)]), errors="coerce").fillna(0).iloc[0])
        runtime = float(pd.to_numeric(pd.Series([row.get("runtime_ms", 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        metric = escape_latex(row.get("metric_name", ""))
        value = row.get("metric_value", "")
        value_tex = escape_latex(value) if not isinstance(value, (int, float, np.integer, np.floating)) else str(value)
        tex.append(f"{method} & {nodes} & {edges} & {runtime:.1f} & {metric} & {value_tex} \\\\")
    tex.append(r"\bottomrule")
    tex.append(
        r"\multicolumn{6}{p{0.95\linewidth}}{\scriptsize \textit{Note: Deterministic synthetic corpus (120 records, seed 42) "
        r"run through each analyzer; metrics are key validation outputs (Callon clusters, SPC main paths, RPYS peak year, "
        r"Bradford $k$, Lotka $\beta$).}} \\"
    )
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    return "\n".join(tex)


def export_benchmark_summary_table(output_dir: str, bench_df: pd.DataFrame, force: bool = True) -> str:
    """Writes tables/tab_science_mapping_benchmark.tex under output_dir."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "tab_science_mapping_benchmark.tex")

    if not force and os.path.exists(fpath) and os.path.getsize(fpath) > 100:
        return fpath

    tex = render_benchmark_summary_tex(bench_df)
    with open(fpath, "w", encoding="utf-8") as fh:
        fh.write(tex + "\n")
    logger.info("Wrote science-mapping benchmark table to %s", fpath)
    return fpath
