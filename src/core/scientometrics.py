import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

VALID_NORMALIZATIONS = (
    "salton_cosine",
    "jaccard",
    "association_strength",
    "raw",
)

SOURCE_COL_FALLBACKS = ("Source Title", "Journal", "Venue", "Source")

BRADFORD_SOURCES_COLUMNS = ["source", "articles", "cum_articles", "rank", "zone"]
BRADFORD_ZONES_COLUMNS = [
    "zone",
    "label",
    "n_sources",
    "n_articles",
    "pct_sources",
    "pct_articles",
]
ZONE_LABELS = {
    1: "Zone 1: Core",
    2: "Zone 2: Moderate",
    3: "Zone 3: Peripheral",
}

LOTKA_DISTRIBUTION_COLUMNS = [
    "n_papers",
    "n_authors",
    "observed_prop",
    "theoretical_prop",
]
AUTHOR_METRICS_COLUMNS = [
    "author",
    "papers",
    "total_citations",
    "h_index",
    "g_index",
    "m_index",
    "dominance_factor",
    "first_year",
    "last_year",
]

SRC_NODES_COLUMNS = ["source", "citations", "cluster", "degree", "weighted_degree"]
SRC_EDGES_COLUMNS = [
    "source",
    "target",
    "co_citations",
    "weight",
    "salton_cosine",
    "jaccard",
    "association_strength",
]
SRC_CLUSTERS_COLUMNS = ["cluster", "label", "size", "total_citations", "top_sources"]

_BARE_ID_RE = re.compile(
    r"^(?:"
    r"https?://\S+"
    r"|(?:dx\.)?doi\.org/\S+"
    r"|doi:\s*10\.\d{4,9}/\S+"
    r"|10\.\d{4,9}/\S+"
    r"|W\d{5,}"
    r"|arXiv:\S+"
    r"|PMID:\s*\d+"
    r")$",
    re.IGNORECASE,
)
_LEADING_INDEX_RE = re.compile(r"^\s*(?:\[\d+\]|\(\d+\)|\d+\.)\s+")
_PAREN_YEAR_ONLY_RE = re.compile(r"\s*\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)")
_BARE_YEAR_RE = re.compile(r"^(?:18|19|20)\d{2}[a-z]?$")
_INITIALS_RE = re.compile(r"^[A-Z]\.?(?:\s+[A-Z]\.?)*$")
_VOL_PAGE_RE = re.compile(
    r"^(?:v|vol|volume|p|pp|pages|doi|isbn|issn)\b[\d\s:.,-]*$", re.IGNORECASE
)


def _clean_cell(value: Any) -> str:
    """Normalize a raw cell value to a stripped string or '' when empty."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _save_fig(fig: plt.Figure, save_path: str) -> None:
    """Save a figure as .pdf plus a .png sibling next to save_path."""
    base, _ext = os.path.splitext(save_path)
    parent = os.path.dirname(os.path.abspath(base))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(base + ".pdf", dpi=300, bbox_inches="tight")
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight")


# ----------------------------------------------------------------------
# Bradford's Law
# ----------------------------------------------------------------------


@dataclass
class BradfordResult:
    """Container for Bradford's Law zone analysis outputs."""

    sources_df: pd.DataFrame
    zones_df: pd.DataFrame
    bradford_multiplier: float
    summary: Dict[str, Any] = field(default_factory=dict)


class BradfordAnalyzer:
    """Bradford's Law analyzer: ranks sources and partitions them into 3 zones."""

    def _resolve_source_col(self, df: pd.DataFrame, source_col: str) -> Optional[str]:
        candidates = [source_col] + [
            c for c in SOURCE_COL_FALLBACKS if c != source_col
        ]
        for col in candidates:
            if col in df.columns and df[col].notna().any():
                return col
        return None

    def _empty_result(self) -> BradfordResult:
        return BradfordResult(
            sources_df=pd.DataFrame(columns=BRADFORD_SOURCES_COLUMNS),
            zones_df=pd.DataFrame(columns=BRADFORD_ZONES_COLUMNS),
            bradford_multiplier=0.0,
            summary={
                "num_sources": 0,
                "num_articles": 0,
                "bradford_multiplier": 0.0,
                "source_col": None,
                "zones": [],
            },
        )

    def analyze(
        self, df: pd.DataFrame, source_col: str = "Source Title"
    ) -> BradfordResult:
        """Rank sources by article count and partition into 3 equal-volume zones."""
        if df is None:
            return self._empty_result()
        if not isinstance(df, pd.DataFrame):
            if hasattr(df, "to_pandas"):
                df = df.to_pandas()
            else:
                raise TypeError("df must be a pandas DataFrame")
        if df.empty:
            return self._empty_result()

        resolved_col = self._resolve_source_col(df, source_col)
        if resolved_col is None:
            logger.warning(
                "No source column found (tried %s); returning empty Bradford result.",
                list(SOURCE_COL_FALLBACKS),
            )
            return self._empty_result()

        clean_sources = df[resolved_col].map(_clean_cell)
        counts = clean_sources[clean_sources != ""].value_counts()
        # Sort descending by article count; deterministic tie-break on source name
        ordered = sorted(counts.items(), key=lambda kv: (-int(kv[1]), kv[0]))

        total_articles = int(sum(int(v) for _, v in ordered))
        total_sources = len(ordered)
        if total_articles <= 0 or total_sources == 0:
            return self._empty_result()

        target1 = total_articles / 3.0
        target2 = 2.0 * total_articles / 3.0

        records: List[Dict[str, Any]] = []
        cum = 0
        zone = 1
        for rank, (source, articles) in enumerate(ordered, start=1):
            articles = int(articles)
            cum += articles
            records.append(
                {
                    "source": source,
                    "articles": articles,
                    "cum_articles": cum,
                    "rank": rank,
                    "zone": zone,
                }
            )
            if zone == 1 and cum >= target1:
                zone = 2
            elif zone == 2 and cum >= target2:
                zone = 3

        sources_df = pd.DataFrame(records, columns=BRADFORD_SOURCES_COLUMNS)

        zone_records: List[Dict[str, Any]] = []
        for z in (1, 2, 3):
            sub = sources_df[sources_df["zone"] == z]
            n_sources = int(len(sub))
            n_articles = int(sub["articles"].sum()) if n_sources else 0
            zone_records.append(
                {
                    "zone": z,
                    "label": ZONE_LABELS[z],
                    "n_sources": n_sources,
                    "n_articles": n_articles,
                    "pct_sources": (100.0 * n_sources / total_sources)
                    if total_sources
                    else 0.0,
                    "pct_articles": (100.0 * n_articles / total_articles)
                    if total_articles
                    else 0.0,
                }
            )
        zones_df = pd.DataFrame(zone_records, columns=BRADFORD_ZONES_COLUMNS)

        n1 = zone_records[0]["n_sources"]
        n2 = zone_records[1]["n_sources"]
        n3 = zone_records[2]["n_sources"]
        if n1 > 0 and n2 > 0 and n3 > 0:
            bradford_multiplier = float(math.sqrt((n2 / n1) * (n3 / n2)))
        else:
            bradford_multiplier = 0.0

        summary = {
            "num_sources": total_sources,
            "num_articles": total_articles,
            "bradford_multiplier": bradford_multiplier,
            "source_col": resolved_col,
            "zones": zone_records,
        }
        return BradfordResult(
            sources_df=sources_df,
            zones_df=zones_df,
            bradford_multiplier=bradford_multiplier,
            summary=summary,
        )


def plot_bradford_law(
    result: BradfordResult, save_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """Log-rank vs cumulative articles plot with Zone 1/2/3 shaded regions."""
    if result is None or result.sources_df is None or result.sources_df.empty:
        logger.warning("Empty BradfordResult; skipping Bradford plot.")
        return None

    df = result.sources_df
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)

    zone_colors = {1: "#dbeafe", 2: "#fef3c7", 3: "#fee2e2"}
    zone_bounds: Dict[int, Tuple[float, float]] = {}
    for z in (1, 2, 3):
        sub = df[df["zone"] == z]
        if sub.empty:
            continue
        r_min = float(sub["rank"].min()) - 0.5
        r_max = float(sub["rank"].max()) + 0.5
        zone_bounds[z] = (r_min, r_max)
        ax.axvspan(
            r_min,
            r_max,
            color=zone_colors[z],
            alpha=0.65,
            label=ZONE_LABELS[z],
            zorder=0,
        )

    ax.plot(
        df["rank"],
        df["cum_articles"],
        marker="o",
        color="#1d4ed8",
        linewidth=1.8,
        markersize=4,
        label="Cumulative articles",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Source rank (log scale)")
    ax.set_ylabel("Cumulative articles")
    ax.set_title(
        f"Bradford's Law of Scattering (k = {result.bradford_multiplier:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

    if save_path:
        _save_fig(fig, save_path)
    return fig


# ----------------------------------------------------------------------
# Lotka's Law & Author Impact Metrics
# ----------------------------------------------------------------------


@dataclass
class LotkaResult:
    """Container for Lotka's Law fit and per-author impact metrics."""

    distribution_df: pd.DataFrame
    author_metrics_df: pd.DataFrame
    beta: float
    c_constant: float
    ks_statistic: float
    ks_pvalue: float
    summary: Dict[str, Any] = field(default_factory=dict)


def split_authors(authors_str: Any) -> List[str]:
    """Split a multi-author cell into individual author names.

    Splits on ';' primarily. When ';' is absent, splits on ',' unless the string
    is a single 'Last, F.' style name (or a list of such 'Last, F., Last, F.'
    pairs, which are re-merged pairwise).
    """
    text = _clean_cell(authors_str)
    if not text:
        return []

    if ";" in text:
        parts = [p.strip() for p in text.split(";") if p.strip()]
    elif "," in text:
        raw_parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(raw_parts) == 2 and _INITIALS_RE.match(raw_parts[1]):
            # Single author in "Last, F." format
            parts = [f"{raw_parts[0]}, {raw_parts[1]}"]
        elif (
            len(raw_parts) >= 4
            and len(raw_parts) % 2 == 0
            and all(
                _INITIALS_RE.match(raw_parts[i]) for i in range(1, len(raw_parts), 2)
            )
        ):
            # "Last, F., Last, F." style multi-author list
            parts = [
                f"{raw_parts[i]}, {raw_parts[i + 1]}"
                for i in range(0, len(raw_parts), 2)
            ]
        else:
            parts = raw_parts
    else:
        parts = [text]

    return [re.sub(r"\s+", " ", p).strip(" ,;:") for p in parts if p.strip(" ,;:")]


def _h_index(citations: List[float]) -> int:
    """Largest h such that h papers each have at least h citations."""
    ordered = sorted(citations, reverse=True)
    h = 0
    for i, value in enumerate(ordered, start=1):
        if value >= i:
            h = i
        else:
            break
    return h


def _g_index(citations: List[float]) -> int:
    """Largest g such that the top g papers have at least g^2 citations in total."""
    ordered = sorted(citations, reverse=True)
    g = 0
    running = 0.0
    for i, value in enumerate(ordered, start=1):
        running += value
        if running >= i * i:
            g = i
    return g


class LotkaAnalyzer:
    """Lotka's Law fit plus h/g/m-index and dominance factor per author."""

    AUTHORS_FALLBACKS = ("Authors", "authors", "Author")
    YEAR_FALLBACKS = ("Year", "year", "Publication Year", "publication_year")
    CITES_FALLBACKS = ("Cite Count", "Citations", "cited_by_count", "citations", "Citation Count")

    def _resolve_col(self, df: pd.DataFrame, primary: str, fallbacks: Tuple[str, ...]) -> Optional[str]:
        for col in (primary,) + fallbacks:
            if col in df.columns and df[col].notna().any():
                return col
        return None

    def _empty_result(self) -> LotkaResult:
        return LotkaResult(
            distribution_df=pd.DataFrame(columns=LOTKA_DISTRIBUTION_COLUMNS),
            author_metrics_df=pd.DataFrame(columns=AUTHOR_METRICS_COLUMNS),
            beta=0.0,
            c_constant=0.0,
            ks_statistic=0.0,
            ks_pvalue=1.0,
            summary={
                "num_papers": 0,
                "num_authors": 0,
                "beta": 0.0,
                "c_constant": 0.0,
                "ks_statistic": 0.0,
                "ks_pvalue": 1.0,
            },
        )

    def analyze(
        self,
        df: pd.DataFrame,
        authors_col: str = "Authors",
        year_col: str = "Year",
        cites_col: str = "Cite Count",
    ) -> LotkaResult:
        """Fit Lotka's power law and compute per-author impact metrics."""
        if df is None:
            return self._empty_result()
        if not isinstance(df, pd.DataFrame):
            if hasattr(df, "to_pandas"):
                df = df.to_pandas()
            else:
                raise TypeError("df must be a pandas DataFrame")
        if df.empty:
            return self._empty_result()

        a_col = self._resolve_col(df, authors_col, self.AUTHORS_FALLBACKS)
        if a_col is None:
            logger.warning("No authors column found; returning empty Lotka result.")
            return self._empty_result()
        y_col = self._resolve_col(df, year_col, self.YEAR_FALLBACKS)
        c_col = self._resolve_col(df, cites_col, self.CITES_FALLBACKS)

        years = (
            pd.to_numeric(df[y_col], errors="coerce") if y_col else pd.Series([np.nan] * len(df), index=df.index)
        )
        cites = (
            pd.to_numeric(df[c_col], errors="coerce").fillna(0.0) if c_col else pd.Series([0.0] * len(df), index=df.index)
        )
        valid_years = years.dropna().astype(int)
        max_year = int(valid_years.max()) if len(valid_years) else int(date.today().year)

        # Per-paper author lists and per-author accumulators
        paper_authors: List[List[str]] = []
        author_papers: Dict[str, List[int]] = {}
        author_cites: Dict[str, float] = {}
        author_years: Dict[str, List[int]] = {}
        author_multi_total: Dict[str, int] = {}
        author_multi_first: Dict[str, int] = {}

        for idx in df.index:
            authors = split_authors(df.at[idx, a_col])
            if not authors:
                paper_authors.append([])
                continue
            paper_authors.append(authors)
            raw_year = years.at[idx] if y_col else np.nan
            year_val = int(raw_year) if pd.notna(raw_year) else max_year
            cite_val = float(cites.at[idx]) if c_col else 0.0

            is_multi = len(authors) > 1
            for position, author in enumerate(authors):
                author_papers.setdefault(author, []).append(idx)
                author_cites[author] = author_cites.get(author, 0.0) + cite_val
                author_years.setdefault(author, []).append(year_val)
                if is_multi:
                    author_multi_total[author] = author_multi_total.get(author, 0) + 1
                    if position == 0:
                        author_multi_first[author] = author_multi_first.get(author, 0) + 1

        if not author_papers:
            return self._empty_result()

        # Author impact metrics
        metric_records: List[Dict[str, Any]] = []
        papers_per_author: Counter = Counter()
        for author, idxs in author_papers.items():
            papers = len(idxs)
            papers_per_author[author] = papers
            total_cites = float(author_cites.get(author, 0.0))
            author_cite_list = [float(cites.at[i]) if c_col else 0.0 for i in idxs]
            h_index = _h_index(author_cite_list)
            g_index = _g_index(author_cite_list)
            yrs = author_years.get(author, [max_year])
            first_year = int(min(yrs))
            last_year = int(max(yrs))
            span = max(1, max_year - first_year + 1)
            m_index = h_index / span
            multi_total = author_multi_total.get(author, 0)
            dominance = (
                author_multi_first.get(author, 0) / multi_total if multi_total > 0 else 0.0
            )
            metric_records.append(
                {
                    "author": author,
                    "papers": papers,
                    "total_citations": total_cites,
                    "h_index": h_index,
                    "g_index": g_index,
                    "m_index": float(m_index),
                    "dominance_factor": float(dominance),
                    "first_year": first_year,
                    "last_year": last_year,
                }
            )
        author_metrics_df = pd.DataFrame(metric_records, columns=AUTHOR_METRICS_COLUMNS)
        author_metrics_df = author_metrics_df.sort_values(
            by=["papers", "total_citations", "author"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        # Lotka distribution over n_papers >= 1
        dist_counter: Counter = Counter(papers_per_author.values())
        x_vals = sorted(n for n in dist_counter if n >= 1)
        total_authors = sum(dist_counter[n] for n in x_vals)
        if total_authors == 0 or not x_vals:
            return self._empty_result()

        y_vals = np.array([dist_counter[n] for n in x_vals], dtype=float)
        x_arr = np.array(x_vals, dtype=float)
        observed_prop = y_vals / y_vals.sum()

        if len(x_vals) >= 2 and np.all(y_vals > 0):
            slope, intercept = np.polyfit(np.log(x_arr), np.log(y_vals), 1)
            beta = float(-slope)
            c_constant = float(math.exp(intercept))
        else:
            # Degenerate distribution: fall back to Lotka's classical beta = 2
            beta = 2.0
            c_constant = float(y_vals[0] / (x_arr[0] ** beta)) if x_arr[0] > 0 else 0.0

        theoretical_raw = c_constant / np.power(x_arr, beta)
        theo_sum = theoretical_raw.sum()
        theoretical_prop = (
            theoretical_raw / theo_sum if theo_sum > 0 else np.full_like(x_arr, 1.0 / len(x_arr))
        )

        distribution_df = pd.DataFrame(
            {
                "n_papers": x_vals,
                "n_authors": y_vals.astype(int),
                "observed_prop": observed_prop,
                "theoretical_prop": theoretical_prop,
            },
            columns=LOTKA_DISTRIBUTION_COLUMNS,
        )

        ks_stat, ks_pval = scipy_stats.ks_2samp(observed_prop, theoretical_prop)

        summary = {
            "num_papers": int(len(df)),
            "num_authors": int(total_authors),
            "max_papers_per_author": int(max(x_vals)),
            "mean_papers_per_author": float(
                sum(dist_counter[n] * n for n in x_vals) / total_authors
            ),
            "beta": float(beta),
            "c_constant": float(c_constant),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pval),
            "authors_col": a_col,
            "year_col": y_col,
            "cites_col": c_col,
            "max_year": max_year,
        }

        return LotkaResult(
            distribution_df=distribution_df,
            author_metrics_df=author_metrics_df,
            beta=float(beta),
            c_constant=float(c_constant),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            summary=summary,
        )


def plot_lotka_law(
    result: LotkaResult, save_path: Optional[str] = None
) -> Optional[plt.Figure]:
    """Observed vs theoretical Lotka curve (log-log bars + line)."""
    if result is None or result.distribution_df is None or result.distribution_df.empty:
        logger.warning("Empty LotkaResult; skipping Lotka plot.")
        return None

    df = result.distribution_df
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)

    x = df["n_papers"].to_numpy(dtype=float)
    ax.bar(
        x,
        df["observed_prop"],
        width=0.55,
        color="#93c5fd",
        edgecolor="#1d4ed8",
        label="Observed proportion",
        zorder=2,
    )
    ax.plot(
        x,
        df["theoretical_prop"],
        marker="s",
        color="#dc2626",
        linewidth=1.8,
        markersize=5,
        label=f"Theoretical Lotka fit (beta = {result.beta:.3f})",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Papers per author (log scale)")
    ax.set_ylabel("Proportion of authors (log scale)")
    ax.set_title(
        f"Lotka's Law (KS = {result.ks_statistic:.3f}, p = {result.ks_pvalue:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        _save_fig(fig, save_path)
    return fig


# ----------------------------------------------------------------------
# Journal / Source Co-Citation Analysis
# ----------------------------------------------------------------------


@dataclass
class SourceCoCitationResult:
    """Container for source (journal) co-citation analysis outputs."""

    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    clusters_df: pd.DataFrame
    graph: nx.Graph
    summary: Dict[str, Any] = field(default_factory=dict)


class SourceCoCitationAnalyzer:
    """Journal/Source co-citation engine over the References column."""

    def __init__(
        self,
        min_citations: int = 2,
        min_co_citations: int = 1,
        normalization: str = "salton_cosine",
    ) -> None:
        if normalization not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown normalization '{normalization}'. "
                f"Expected one of {VALID_NORMALIZATIONS}."
            )
        self.min_citations = int(min_citations)
        self.min_co_citations = int(min_co_citations)
        self.normalization = normalization

    @staticmethod
    def _is_journal_like(candidate: str) -> bool:
        """Heuristic check that a string fragment looks like a journal/source name."""
        text = candidate.strip().strip(",;:.")
        if len(text) < 3 or not any(ch.isalpha() for ch in text):
            return False
        if _BARE_YEAR_RE.match(text):
            return False
        if _VOL_PAGE_RE.match(text):
            return False
        if _BARE_ID_RE.match(text):
            return False
        lowered = text.lower()
        if lowered in {"et al", "doi", "in press", "advance online publication"}:
            return False
        if text[0].isdigit():
            return False
        return True

    @staticmethod
    def _normalize_source(name: str) -> str:
        cleaned = re.sub(r"\s+", " ", name.strip().strip(",;:."))
        return cleaned

    def extract_cited_source(self, ref_str: Any) -> Optional[str]:
        """Extract the cited journal/source from a WoS/Scopus style reference string.

        Handles styles such as:
        - "Smith J, 2020, Nature, V12, P34"          -> "Nature"
        - "Smith, J. (2020). Title. Nature, 12, 34"   -> "Nature"
        - "Smith J (2020) Title. Scientometrics 85"  -> "Scientometrics 85" tail handling

        Returns None for bare DOIs/URIs or unparseable strings.
        """
        text = _clean_cell(ref_str)
        if not text:
            return None
        if _BARE_ID_RE.match(text):
            return None

        text = _LEADING_INDEX_RE.sub("", text).strip()
        if not text or _BARE_ID_RE.match(text):
            return None

        # Pattern A: comma-separated "Author, Year, Journal, V..., P..."
        comma_parts = [p.strip() for p in text.split(",") if p.strip()]
        for i, part in enumerate(comma_parts[:3]):
            if _BARE_YEAR_RE.match(part) and i + 1 < len(comma_parts):
                candidate = comma_parts[i + 1]
                if self._is_journal_like(candidate):
                    return self._normalize_source(candidate)

        # Pattern B: "Author (Year). Title. Journal, Vol, Pages"
        stripped = _PAREN_YEAR_ONLY_RE.sub(" ", text).strip()
        segments = [s.strip() for s in stripped.split(".") if s.strip()]
        for segment in reversed(segments):
            head = segment.split(",")[0].strip()
            if self._is_journal_like(head):
                return self._normalize_source(head)
            if self._is_journal_like(segment):
                return self._normalize_source(segment)
        return None

    @staticmethod
    def _compute_edge_metrics(c_i: int, c_j: int, c_ij: int) -> Dict[str, float]:
        denom_prod = c_i * c_j
        salton_cosine = c_ij / math.sqrt(denom_prod) if denom_prod > 0 else 0.0
        denom_jaccard = c_i + c_j - c_ij
        jaccard = c_ij / denom_jaccard if denom_jaccard > 0 else 0.0
        association_strength = c_ij / denom_prod if denom_prod > 0 else 0.0
        return {
            "salton_cosine": float(salton_cosine),
            "jaccard": float(jaccard),
            "association_strength": float(association_strength),
            "raw": float(c_ij),
        }

    @staticmethod
    def _detect_communities(graph: nx.Graph) -> List[set]:
        if graph.number_of_nodes() == 0:
            return []
        if graph.number_of_edges() == 0:
            return [{node} for node in sorted(graph.nodes())]
        try:
            communities = nx.community.louvain_communities(
                graph, weight="weight", seed=42
            )
            return [set(c) for c in communities if c]
        except Exception as exc:
            logger.warning(
                "Louvain community detection failed (%s); falling back to greedy modularity.",
                exc,
            )
            communities = nx.community.greedy_modularity_communities(
                graph, weight="weight"
            )
            return [set(c) for c in communities if c]

    def _empty_result(
        self,
        num_documents: int = 0,
        num_references: int = 0,
        num_mapped_references: int = 0,
    ) -> SourceCoCitationResult:
        return SourceCoCitationResult(
            nodes_df=pd.DataFrame(columns=SRC_NODES_COLUMNS),
            edges_df=pd.DataFrame(columns=SRC_EDGES_COLUMNS),
            clusters_df=pd.DataFrame(columns=SRC_CLUSTERS_COLUMNS),
            graph=nx.Graph(),
            summary={
                "num_documents": num_documents,
                "num_references": num_references,
                "num_mapped_references": num_mapped_references,
                "num_sources": 0,
                "num_edges": 0,
                "num_clusters": 0,
                "normalization": self.normalization,
                "min_citations": self.min_citations,
                "min_co_citations": self.min_co_citations,
            },
        )

    def _resolve_source(self, ref_val: Any, source_map: Dict[str, str]) -> Optional[str]:
        raw = _clean_cell(ref_val)
        if not raw:
            return None
        if source_map and raw in source_map:
            mapped = _clean_cell(source_map[raw])
            return mapped or None
        return self.extract_cited_source(raw)

    def _extract_doc_source_sets(
        self,
        df: pd.DataFrame,
        references_col: str,
        source_map: Dict[str, str],
    ) -> Tuple[List[set], int, int]:
        doc_sources: Dict[str, set] = {}
        total_refs = 0
        mapped_refs = 0

        if {"source", "cited_source"}.issubset(df.columns):
            for _, row in df.iterrows():
                src = _clean_cell(row["source"])
                if not src:
                    continue
                total_refs += 1
                dest = self._resolve_source(row["cited_source"], source_map)
                if dest:
                    mapped_refs += 1
                    doc_sources.setdefault(src, set()).add(dest)
            return list(doc_sources.values()), total_refs, mapped_refs

        if references_col not in df.columns or df[references_col].dropna().empty:
            return [], 0, 0

        source_col = (
            "DOI"
            if "DOI" in df.columns and df["DOI"].notnull().any()
            else ("Title" if "Title" in df.columns else None)
        )

        for idx, row in df.iterrows():
            raw_refs = row[references_col]
            if raw_refs is None or (isinstance(raw_refs, float) and pd.isna(raw_refs)):
                continue

            if source_col is not None and pd.notnull(row[source_col]):
                src_val = _clean_cell(row[source_col]) or f"doc_{idx}"
            else:
                src_val = f"doc_{idx}"

            if isinstance(raw_refs, (list, tuple)):
                refs_list = [str(r) for r in raw_refs if r is not None]
            else:
                refs_list = [str(raw_refs)]
                for delim in (";", "\n", "|"):
                    refs_list = [
                        item for sub in refs_list for item in sub.split(delim)
                    ]

            sources_set = doc_sources.setdefault(src_val, set())
            for ref in refs_list:
                cleaned = ref.strip()
                if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
                    continue
                total_refs += 1
                dest = self._resolve_source(cleaned, source_map)
                if dest:
                    mapped_refs += 1
                    sources_set.add(dest)

        return list(doc_sources.values()), total_refs, mapped_refs

    def analyze(
        self,
        df: pd.DataFrame,
        references_col: str = "References",
        ref_source_map: Optional[Dict[str, str]] = None,
    ) -> SourceCoCitationResult:
        """Run source (journal) co-citation analysis on a publication DataFrame."""
        if df is None:
            return self._empty_result()
        if not isinstance(df, pd.DataFrame):
            if hasattr(df, "to_pandas"):
                df = df.to_pandas()
            else:
                raise TypeError("df must be a pandas DataFrame")
        if df.empty:
            return self._empty_result()

        source_map: Dict[str, str] = (
            {str(k).strip(): str(v).strip() for k, v in ref_source_map.items() if v is not None}
            if ref_source_map
            else {}
        )

        doc_source_sets, total_refs, mapped_refs = self._extract_doc_source_sets(
            df, references_col, source_map
        )
        num_documents = len(doc_source_sets)
        if num_documents == 0:
            return self._empty_result(
                num_documents=0,
                num_references=total_refs,
                num_mapped_references=mapped_refs,
            )

        freq_counter: Counter = Counter()
        cooc_counter: Counter = Counter()

        for sources in doc_source_sets:
            if not sources:
                continue
            for source in sources:
                freq_counter[source] += 1
            sorted_sources = sorted(sources)
            for i in range(len(sorted_sources)):
                for j in range(i + 1, len(sorted_sources)):
                    cooc_counter[(sorted_sources[i], sorted_sources[j])] += 1

        valid_sources = {
            source for source, count in freq_counter.items() if count >= self.min_citations
        }
        if not valid_sources:
            return self._empty_result(
                num_documents=num_documents,
                num_references=total_refs,
                num_mapped_references=mapped_refs,
            )

        graph = nx.Graph()
        for source in sorted(valid_sources):
            graph.add_node(source, citations=int(freq_counter[source]))

        edge_records: List[Dict[str, Any]] = []
        for (src, tgt), c_ij in sorted(cooc_counter.items()):
            if src not in valid_sources or tgt not in valid_sources:
                continue
            if c_ij < self.min_co_citations:
                continue
            metrics = self._compute_edge_metrics(
                freq_counter[src], freq_counter[tgt], c_ij
            )
            weight = metrics[self.normalization]
            graph.add_edge(
                src,
                tgt,
                weight=weight,
                co_citations=int(c_ij),
                salton_cosine=metrics["salton_cosine"],
                jaccard=metrics["jaccard"],
                association_strength=metrics["association_strength"],
            )
            edge_records.append(
                {
                    "source": src,
                    "target": tgt,
                    "co_citations": int(c_ij),
                    "weight": weight,
                    "salton_cosine": metrics["salton_cosine"],
                    "jaccard": metrics["jaccard"],
                    "association_strength": metrics["association_strength"],
                }
            )

        edges_df = (
            pd.DataFrame(edge_records, columns=SRC_EDGES_COLUMNS).sort_values(
                by=["co_citations", "source", "target"],
                ascending=[False, True, True],
            ).reset_index(drop=True)
            if edge_records
            else pd.DataFrame(columns=SRC_EDGES_COLUMNS)
        )

        raw_communities = self._detect_communities(graph)
        sorted_communities = sorted(
            raw_communities,
            key=lambda comm: (
                -sum(freq_counter[s] for s in comm),
                -len(comm),
                min(comm),
            ),
        )

        node_cluster: Dict[str, int] = {}
        cluster_records: List[Dict[str, Any]] = []
        for cid, comm in enumerate(sorted_communities):
            ordered_sources = sorted(comm, key=lambda s: (-freq_counter[s], s))
            label = ordered_sources[0]
            for source in ordered_sources:
                node_cluster[source] = cid
                graph.nodes[source]["cluster"] = cid
            cluster_records.append(
                {
                    "cluster": cid,
                    "label": label,
                    "size": len(ordered_sources),
                    "total_citations": int(sum(freq_counter[s] for s in ordered_sources)),
                    "top_sources": "; ".join(ordered_sources[:5]),
                }
            )
        clusters_df = (
            pd.DataFrame(cluster_records, columns=SRC_CLUSTERS_COLUMNS)
            if cluster_records
            else pd.DataFrame(columns=SRC_CLUSTERS_COLUMNS)
        )

        node_records: List[Dict[str, Any]] = []
        for source in sorted(graph.nodes(), key=lambda s: (-freq_counter[s], s)):
            node_records.append(
                {
                    "source": source,
                    "citations": int(freq_counter[source]),
                    "cluster": node_cluster[source],
                    "degree": int(graph.degree(source)),
                    "weighted_degree": float(graph.degree(source, weight="weight")),
                }
            )
        nodes_df = pd.DataFrame(node_records, columns=SRC_NODES_COLUMNS)

        summary = {
            "num_documents": num_documents,
            "num_references": total_refs,
            "num_mapped_references": mapped_refs,
            "num_sources": len(nodes_df),
            "num_edges": len(edges_df),
            "num_clusters": len(clusters_df),
            "normalization": self.normalization,
            "min_citations": self.min_citations,
            "min_co_citations": self.min_co_citations,
        }
        return SourceCoCitationResult(
            nodes_df=nodes_df,
            edges_df=edges_df,
            clusters_df=clusters_df,
            graph=graph,
            summary=summary,
        )


def plot_source_cocitation_network(
    result: SourceCoCitationResult,
    save_path: Optional[str] = None,
    top_n: int = 40,
    title: str = "Source Co-Citation Network",
) -> Optional[plt.Figure]:
    """Plot the source co-citation network, nodes sized by citations, colored by cluster."""
    if (
        result is None
        or result.graph is None
        or result.graph.number_of_nodes() == 0
        or result.nodes_df is None
        or result.nodes_df.empty
    ):
        logger.warning("Empty SourceCoCitationResult; skipping network plot.")
        return None

    top_nodes = result.nodes_df.head(max(1, int(top_n)))["source"].tolist()
    subgraph = result.graph.subgraph(top_nodes).copy()
    if subgraph.number_of_nodes() == 0:
        return None

    fig, ax = plt.subplots(figsize=(12, 9), dpi=150)

    k_val = 1.6 / math.sqrt(max(1, subgraph.number_of_nodes()))
    pos = nx.spring_layout(subgraph, k=k_val, iterations=80, weight="weight", seed=42)

    clusters = sorted({subgraph.nodes[n].get("cluster", 0) for n in subgraph.nodes()})
    cmap = plt.get_cmap("tab20" if len(clusters) > 10 else "tab10")
    cluster_color = {cid: cmap(idx % cmap.N) for idx, cid in enumerate(clusters)}

    citations_vals = [max(1, int(subgraph.nodes[n].get("citations", 1))) for n in subgraph.nodes()]
    max_cit = max(citations_vals) if citations_vals else 1
    node_sizes = [180.0 + 1100.0 * (c / max_cit) for c in citations_vals]
    node_colors = [cluster_color[subgraph.nodes[n].get("cluster", 0)] for n in subgraph.nodes()]

    if subgraph.number_of_edges() > 0:
        weights = [float(d.get("weight", 1.0)) for _, _, d in subgraph.edges(data=True)]
        max_w = max(weights) if weights and max(weights) > 0 else 1.0
        edge_widths = [0.6 + 3.2 * (w / max_w) for w in weights]
        nx.draw_networkx_edges(
            subgraph, pos, ax=ax, width=edge_widths, edge_color="#64748b", alpha=0.35
        )

    nx.draw_networkx_nodes(
        subgraph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="#ffffff",
        linewidths=1.2,
        alpha=0.92,
    )

    for node, (lx, ly) in pos.items():
        ax.text(
            lx,
            ly + 0.03,
            str(node),
            fontsize=8,
            ha="center",
            va="bottom",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72),
        )

    cluster_labels = {}
    if result.clusters_df is not None and not result.clusters_df.empty:
        for _, row in result.clusters_df.iterrows():
            cluster_labels[int(row["cluster"])] = str(row["label"])

    legend_handles = []
    for cid in clusters[:10]:
        lbl = cluster_labels.get(cid, f"Cluster {cid}")
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label=f"C{cid}: {lbl}",
                markerfacecolor=cluster_color[cid],
                markersize=8,
            )
        )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title="Source Clusters",
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=True,
            fontsize=8,
            title_fontsize=9,
        )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        _save_fig(fig, save_path)
    return fig
