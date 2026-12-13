import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VALID_NORMALIZATIONS = (
    "salton_cosine",
    "jaccard",
    "association_strength",
    "raw",
)

NODES_COLUMNS = [
    "author",
    "citations",
    "cluster",
    "degree",
    "weighted_degree",
    "betweenness",
]

EDGES_COLUMNS = [
    "source",
    "target",
    "co_citations",
    "weight",
    "salton_cosine",
    "jaccard",
    "association_strength",
]

CLUSTERS_COLUMNS = [
    "cluster",
    "label",
    "size",
    "total_citations",
    "top_authors",
]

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
_ET_AL_RE = re.compile(r"\bet\s+al\.?\b.*$", re.IGNORECASE)
_PAREN_YEAR_RE = re.compile(r"\s*\(\s*(?:18|19|20)\d{2}[a-z]?\s*\).*$")
_COMMA_YEAR_RE = re.compile(r",\s*(?:18|19|20)\d{2}[a-z]?\b.*$")
_SPACE_YEAR_RE = re.compile(r"\s+(?:18|19|20)\d{2}[a-z]?\b.*$")


@dataclass
class AuthorCoCitationResult:
    """Container for Author Co-Citation Analysis (ACA) outputs."""

    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    clusters_df: pd.DataFrame
    graph: nx.Graph
    summary: Dict[str, Any]


class AuthorCoCitationAnalyzer:
    """Author Co-Citation Analysis (ACA) engine for bibliometric reference networks."""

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

    def extract_cited_author(self, ref_str: str) -> Optional[str]:
        """Extract and normalize the first/lead cited author from a reference string.

        Handles WoS/Scopus styles such as:
        - "Smith, J. (2020)..." -> "Smith J"
        - "Smith J, 2020, ..." -> "Smith J"
        - "Smith, John (2020)..." -> "Smith John"
        - "Smith et al. (2020)..." -> "Smith"

        Returns None for bare OpenAlex URIs, bare DOIs, or unparseable strings.
        """
        if ref_str is None or not isinstance(ref_str, str):
            return None

        text = ref_str.strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return None

        if _BARE_ID_RE.match(text):
            return None

        text = _LEADING_INDEX_RE.sub("", text).strip()
        if not text or _BARE_ID_RE.match(text):
            return None

        # Strip year and everything after it
        candidate = _PAREN_YEAR_RE.sub("", text)
        candidate = _COMMA_YEAR_RE.sub("", candidate)
        candidate = _SPACE_YEAR_RE.sub("", candidate)
        candidate = _ET_AL_RE.sub("", candidate).strip()

        if not candidate:
            return None

        # Keep only the first author if multiple authors are separated by ;, &, or "and"
        candidate = re.split(r"\s*;\s*|\s+and\s+|\s*&\s*", candidate, maxsplit=1, flags=re.IGNORECASE)[0].strip()

        # If multiple "Last, Initials" pairs are comma-separated (e.g. "Smith, J., Doe, A."),
        # keep only the first "Last, Initials" pair.
        comma_parts = [p.strip() for p in candidate.split(",") if p.strip()]
        if len(comma_parts) >= 2:
            last_name = comma_parts[0]
            first_part = comma_parts[1]
            combined = f"{last_name} {first_part}"
        elif len(comma_parts) == 1:
            combined = comma_parts[0]
        else:
            return None

        # Remove periods and normalize whitespace
        combined = combined.replace(".", " ")
        combined = re.sub(r"\s+", " ", combined).strip(" ,;:")

        # Collapse spaced single-letter initials (e.g. "Smith J A" -> "Smith JA")
        tokens = combined.split()
        if len(tokens) >= 3 and all(len(t) == 1 and t.isalpha() for t in tokens[1:]):
            combined = f"{tokens[0]} {''.join(tokens[1:])}"

        if len(combined) < 2 or not any(ch.isalpha() for ch in combined):
            return None

        return combined.title()

    @staticmethod
    def _compute_edge_metrics(c_i: int, c_j: int, c_ij: int) -> Dict[str, float]:
        """Compute Salton cosine, Jaccard, and association strength for an edge."""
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
        """Detect author communities using Louvain with greedy modularity fallback."""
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
    ) -> AuthorCoCitationResult:
        """Return an empty AuthorCoCitationResult with canonical schemas."""
        return AuthorCoCitationResult(
            nodes_df=pd.DataFrame(columns=NODES_COLUMNS),
            edges_df=pd.DataFrame(columns=EDGES_COLUMNS),
            clusters_df=pd.DataFrame(columns=CLUSTERS_COLUMNS),
            graph=nx.Graph(),
            summary={
                "num_documents": num_documents,
                "num_references": num_references,
                "num_mapped_references": num_mapped_references,
                "num_authors": 0,
                "num_edges": 0,
                "num_clusters": 0,
                "normalization": self.normalization,
                "min_citations": self.min_citations,
                "min_co_citations": self.min_co_citations,
            },
        )

    def _resolve_author(
        self, ref_val: Any, clean_map: Dict[str, str]
    ) -> Optional[str]:
        """Resolve a reference string or pre-extracted author via map or parser."""
        if ref_val is None or (isinstance(ref_val, float) and pd.isna(ref_val)):
            return None
        ref_str = str(ref_val).strip()
        if not ref_str or ref_str.lower() in {"nan", "none", "null"}:
            return None
        if clean_map and ref_str in clean_map:
            mapped = clean_map[ref_str].strip()
            return mapped if mapped else None
        return self.extract_cited_author(ref_str)

    def _extract_doc_author_sets(
        self,
        df: pd.DataFrame,
        references_col: str,
        clean_map: Dict[str, str],
    ) -> Tuple[List[set], int, int]:
        """Extract per-document deduplicated cited author sets from input DataFrame."""
        doc_authors: Dict[str, set] = {}
        total_refs = 0
        mapped_refs = 0

        if {"source", "cited_author"}.issubset(df.columns):
            for _, row in df.iterrows():
                src = str(row["source"]).strip()
                raw_author = row["cited_author"]
                if not src or src.lower() == "nan":
                    continue
                total_refs += 1
                if raw_author is None or (isinstance(raw_author, float) and pd.isna(raw_author)):
                    continue
                raw_str = str(raw_author).strip()
                if not raw_str or raw_str.lower() in {"nan", "none", "null"}:
                    continue
                author = clean_map.get(raw_str, raw_str)
                if author:
                    mapped_refs += 1
                    doc_authors.setdefault(src, set()).add(author)
            return list(doc_authors.values()), total_refs, mapped_refs

        if {"source", "destination"}.issubset(df.columns):
            for _, row in df.iterrows():
                src = str(row["source"]).strip()
                if not src or src.lower() == "nan":
                    continue
                total_refs += 1
                author = self._resolve_author(row["destination"], clean_map)
                if author:
                    mapped_refs += 1
                    doc_authors.setdefault(src, set()).add(author)
            return list(doc_authors.values()), total_refs, mapped_refs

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
                src_val = str(row[source_col]).strip()
                if not src_val or src_val.lower() == "nan":
                    src_val = f"doc_{idx}"
            else:
                src_val = f"doc_{idx}"

            if isinstance(raw_refs, (list, tuple)):
                refs_list = [str(r).strip() for r in raw_refs if r is not None]
            else:
                refs_list = [str(raw_refs)]
                for delim in (";", "\n", "|"):
                    refs_list = [
                        item for sub in refs_list for item in sub.split(delim)
                    ]

            authors_set = doc_authors.setdefault(src_val, set())
            for ref in refs_list:
                cleaned = ref.strip()
                if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
                    continue
                total_refs += 1
                author = self._resolve_author(cleaned, clean_map)
                if author:
                    mapped_refs += 1
                    authors_set.add(author)

        return list(doc_authors.values()), total_refs, mapped_refs

    def analyze(
        self,
        df: pd.DataFrame,
        references_col: str = "References",
        ref_author_map: Optional[Dict[str, str]] = None,
    ) -> AuthorCoCitationResult:
        """Run Author Co-Citation Analysis on publication or reference DataFrames."""
        if df is None:
            return self._empty_result()

        if not isinstance(df, pd.DataFrame):
            if hasattr(df, "to_pandas"):
                df = df.to_pandas()
            else:
                raise TypeError("df must be a pandas DataFrame")

        if df.empty:
            return self._empty_result()

        clean_map: Dict[str, str] = (
            {str(k).strip(): str(v).strip() for k, v in ref_author_map.items() if v is not None}
            if ref_author_map
            else {}
        )

        doc_author_sets, total_refs, mapped_refs = self._extract_doc_author_sets(
            df, references_col, clean_map
        )
        num_documents = len(doc_author_sets)
        if num_documents == 0:
            return self._empty_result(
                num_documents=0,
                num_references=total_refs,
                num_mapped_references=mapped_refs,
            )

        freq_counter: Counter = Counter()
        cooc_counter: Counter = Counter()

        for authors in doc_author_sets:
            if not authors:
                continue
            for author in authors:
                freq_counter[author] += 1
            sorted_authors = sorted(authors)
            for i in range(len(sorted_authors)):
                for j in range(i + 1, len(sorted_authors)):
                    cooc_counter[(sorted_authors[i], sorted_authors[j])] += 1

        valid_authors = {
            author for author, count in freq_counter.items() if count >= self.min_citations
        }
        if not valid_authors:
            return self._empty_result(
                num_documents=num_documents,
                num_references=total_refs,
                num_mapped_references=mapped_refs,
            )

        graph = nx.Graph()
        for author in sorted(valid_authors):
            graph.add_node(author, citations=int(freq_counter[author]))

        edge_records: List[Dict[str, Any]] = []
        for (src, tgt), c_ij in sorted(cooc_counter.items()):
            if src not in valid_authors or tgt not in valid_authors:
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
            pd.DataFrame(edge_records, columns=EDGES_COLUMNS).sort_values(
                by=["co_citations", "source", "target"],
                ascending=[False, True, True],
            ).reset_index(drop=True)
            if edge_records
            else pd.DataFrame(columns=EDGES_COLUMNS)
        )

        raw_communities = self._detect_communities(graph)
        sorted_communities = sorted(
            raw_communities,
            key=lambda comm: (
                -sum(freq_counter[a] for a in comm),
                -len(comm),
                min(comm),
            ),
        )

        node_cluster: Dict[str, int] = {}
        cluster_records: List[Dict[str, Any]] = []

        for cid, comm in enumerate(sorted_communities):
            ordered_authors = sorted(comm, key=lambda a: (-freq_counter[a], a))
            label = ordered_authors[0]
            for author in ordered_authors:
                node_cluster[author] = cid
                graph.nodes[author]["cluster"] = cid
            cluster_records.append(
                {
                    "cluster": cid,
                    "label": label,
                    "size": len(ordered_authors),
                    "total_citations": int(sum(freq_counter[a] for a in ordered_authors)),
                    "top_authors": "; ".join(ordered_authors[:5]),
                }
            )

        clusters_df = (
            pd.DataFrame(cluster_records, columns=CLUSTERS_COLUMNS)
            if cluster_records
            else pd.DataFrame(columns=CLUSTERS_COLUMNS)
        )

        num_nodes = graph.number_of_nodes()
        if graph.number_of_edges() > 0:
            if num_nodes > 500:
                betweenness_dict = nx.betweenness_centrality(
                    graph, k=min(num_nodes, 500), weight="weight", seed=42
                )
            else:
                betweenness_dict = nx.betweenness_centrality(graph, weight="weight")
        else:
            betweenness_dict = {author: 0.0 for author in graph.nodes()}

        node_records: List[Dict[str, Any]] = []
        for author in sorted(graph.nodes(), key=lambda a: (-freq_counter[a], a)):
            node_records.append(
                {
                    "author": author,
                    "citations": int(freq_counter[author]),
                    "cluster": node_cluster[author],
                    "degree": int(graph.degree(author)),
                    "weighted_degree": float(graph.degree(author, weight="weight")),
                    "betweenness": float(betweenness_dict.get(author, 0.0)),
                }
            )
        nodes_df = pd.DataFrame(node_records, columns=NODES_COLUMNS)

        summary = {
            "num_documents": num_documents,
            "num_references": total_refs,
            "num_mapped_references": mapped_refs,
            "num_authors": len(nodes_df),
            "num_edges": len(edges_df),
            "num_clusters": len(clusters_df),
            "normalization": self.normalization,
            "min_citations": self.min_citations,
            "min_co_citations": self.min_co_citations,
        }

        return AuthorCoCitationResult(
            nodes_df=nodes_df,
            edges_df=edges_df,
            clusters_df=clusters_df,
            graph=graph,
            summary=summary,
        )


def plot_author_cocitation_network(
    result: AuthorCoCitationResult,
    save_path: Optional[str] = None,
    top_n: int = 50,
    title: str = "Author Co-Citation Network",
) -> Optional[plt.Figure]:
    """Plot an Author Co-Citation Network with nodes sized by citations and colored by cluster."""
    if (
        result is None
        or result.graph is None
        or result.graph.number_of_nodes() == 0
        or result.nodes_df is None
        or result.nodes_df.empty
    ):
        logger.warning("Empty AuthorCoCitationResult; skipping network plot.")
        return None

    top_nodes = result.nodes_df.head(max(1, int(top_n)))["author"].tolist()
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
            subgraph,
            pos,
            ax=ax,
            width=edge_widths,
            edge_color="#64748b",
            alpha=0.35,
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

    label_pos = {n: (xy[0], xy[1] + 0.03) for n, xy in pos.items()}
    for node, (lx, ly) in label_pos.items():
        ax.text(
            lx,
            ly,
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
            title="Author Clusters",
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
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        if save_path.lower().endswith(".pdf"):
            fig.savefig(save_path[:-4] + ".png", dpi=300, bbox_inches="tight")

    return fig
