import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import polars as pl

logger = logging.getLogger(__name__)

VALID_NORMALIZATIONS = (
    "association_strength",
    "salton_cosine",
    "jaccard",
    "equivalence_index",
)

NODES_COLUMNS = [
    "keyword",
    "frequency",
    "cluster",
    "theme_name",
    "degree",
    "weighted_degree",
    "betweenness",
]

EDGES_COLUMNS = [
    "source",
    "target",
    "co_occurrence",
    "weight",
    "association_strength",
    "salton_cosine",
    "jaccard",
    "equivalence_index",
]

THEMES_COLUMNS = [
    "cluster",
    "theme_name",
    "size",
    "total_frequency",
    "centrality",
    "density",
    "quadrant",
    "top_keywords",
]


@dataclass
class CoWordResult:
    """Container for co-word analysis outputs."""

    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    themes_df: pd.DataFrame
    graph: nx.Graph
    summary: Dict[str, Any]


class CoWordAnalyzer:
    """Co-word analysis and Callon strategic diagram engine."""

    def __init__(
        self,
        min_freq: int = 2,
        normalization: str = "association_strength",
        term_mapping: Optional[Dict[str, str]] = None,
        min_cooccurrence: int = 1,
    ) -> None:
        if normalization not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown normalization '{normalization}'. "
                f"Expected one of {VALID_NORMALIZATIONS}."
            )
        self.min_freq = min_freq
        self.normalization = normalization
        self.term_mapping: Dict[str, str] = (
            {str(k).strip().lower(): str(v).strip().lower() for k, v in term_mapping.items()}
            if term_mapping
            else {}
        )
        self.min_cooccurrence = min_cooccurrence

    def extract_keyword_lists(
        self, df: pl.DataFrame, keyword_col: str = "Author Keywords"
    ) -> List[List[str]]:
        """Extract normalized, per-document deduplicated keyword lists from a Polars DataFrame."""
        if df is None or df.height == 0:
            return []

        candidate_cols = [keyword_col]
        for fallback in ("Keywords", "Processed Keywords"):
            if fallback not in candidate_cols:
                candidate_cols.append(fallback)

        selected_col: Optional[str] = None
        for col in candidate_cols:
            if col in df.columns and df[col].null_count() < df.height:
                selected_col = col
                break

        if selected_col is None:
            return []

        keyword_lists: List[List[str]] = []
        for raw_val in df[selected_col].to_list():
            if raw_val is None:
                keyword_lists.append([])
                continue

            if isinstance(raw_val, (list, tuple)):
                raw_parts = [str(item) for item in raw_val if item is not None]
            else:
                raw_str = str(raw_val)
                if not raw_str.strip():
                    keyword_lists.append([])
                    continue
                sep = ";" if ";" in raw_str else ","
                raw_parts = raw_str.split(sep)

            seen = set()
            doc_keywords: List[str] = []
            for part in raw_parts:
                kw = part.strip().lower()
                if not kw:
                    continue
                if self.term_mapping:
                    kw = self.term_mapping.get(kw, kw).strip().lower()
                if not kw or kw in seen:
                    continue
                seen.add(kw)
                doc_keywords.append(kw)

            keyword_lists.append(doc_keywords)

        return keyword_lists

    @staticmethod
    def _compute_edge_metrics(c_i: int, c_j: int, c_ij: int) -> Dict[str, float]:
        """Compute all four co-word normalization metrics for an edge."""
        denom_prod = c_i * c_j
        association_strength = c_ij / denom_prod if denom_prod > 0 else 0.0
        salton_cosine = c_ij / math.sqrt(denom_prod) if denom_prod > 0 else 0.0
        denom_jaccard = c_i + c_j - c_ij
        jaccard = c_ij / denom_jaccard if denom_jaccard > 0 else 0.0
        equivalence_index = (c_ij ** 2) / denom_prod if denom_prod > 0 else 0.0
        return {
            "association_strength": float(association_strength),
            "salton_cosine": float(salton_cosine),
            "jaccard": float(jaccard),
            "equivalence_index": float(equivalence_index),
        }

    @staticmethod
    def _detect_communities(graph: nx.Graph) -> List[set]:
        """Detect keyword communities using Louvain with greedy modularity fallback."""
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

    @staticmethod
    def _classify_quadrant(
        centrality: float, density: float, median_c: float, median_d: float
    ) -> str:
        """Assign a Callon strategic diagram quadrant."""
        if centrality >= median_c and density >= median_d:
            return "Motor"
        if centrality < median_c and density >= median_d:
            return "Niche"
        if centrality >= median_c and density < median_d:
            return "Basic"
        return "Emerging/Declining"

    def _empty_result(self, num_documents: int = 0) -> CoWordResult:
        """Return an empty CoWordResult with canonical DataFrame schemas."""
        return CoWordResult(
            nodes_df=pd.DataFrame(columns=NODES_COLUMNS),
            edges_df=pd.DataFrame(columns=EDGES_COLUMNS),
            themes_df=pd.DataFrame(columns=THEMES_COLUMNS),
            graph=nx.Graph(),
            summary={
                "num_documents": num_documents,
                "num_keywords": 0,
                "num_edges": 0,
                "num_themes": 0,
                "normalization": self.normalization,
                "min_freq": self.min_freq,
                "min_cooccurrence": self.min_cooccurrence,
                "median_centrality": 0.0,
                "median_density": 0.0,
            },
        )

    def analyze(
        self, df: pl.DataFrame, keyword_col: str = "Author Keywords"
    ) -> CoWordResult:
        """Run full co-word analysis, community detection, and Callon strategic mapping."""
        keyword_lists = self.extract_keyword_lists(df, keyword_col=keyword_col)
        num_documents = len(keyword_lists)
        if num_documents == 0:
            return self._empty_result(num_documents=0)

        freq_counter: Counter = Counter()
        cooc_counter: Counter = Counter()

        for kws in keyword_lists:
            if not kws:
                continue
            for kw in kws:
                freq_counter[kw] += 1
            sorted_kws = sorted(kws)
            for i in range(len(sorted_kws)):
                for j in range(i + 1, len(sorted_kws)):
                    cooc_counter[(sorted_kws[i], sorted_kws[j])] += 1

        valid_keywords = {
            kw for kw, freq in freq_counter.items() if freq >= self.min_freq
        }
        if not valid_keywords:
            return self._empty_result(num_documents=num_documents)

        graph = nx.Graph()
        for kw in sorted(valid_keywords):
            graph.add_node(kw, frequency=int(freq_counter[kw]))

        edge_records: List[Dict[str, Any]] = []
        for (src, tgt), c_ij in sorted(cooc_counter.items()):
            if src not in valid_keywords or tgt not in valid_keywords:
                continue
            if c_ij < self.min_cooccurrence:
                continue

            metrics = self._compute_edge_metrics(
                freq_counter[src], freq_counter[tgt], c_ij
            )
            weight = metrics[self.normalization]

            graph.add_edge(src, tgt, weight=weight, co_occurrence=int(c_ij))
            edge_records.append(
                {
                    "source": src,
                    "target": tgt,
                    "co_occurrence": int(c_ij),
                    "weight": weight,
                    "association_strength": metrics["association_strength"],
                    "salton_cosine": metrics["salton_cosine"],
                    "jaccard": metrics["jaccard"],
                    "equivalence_index": metrics["equivalence_index"],
                }
            )

        edges_df = (
            pd.DataFrame(edge_records, columns=EDGES_COLUMNS)
            if edge_records
            else pd.DataFrame(columns=EDGES_COLUMNS)
        )

        raw_communities = self._detect_communities(graph)
        # Sort communities deterministically: highest total frequency, then size, then first keyword
        sorted_communities = sorted(
            raw_communities,
            key=lambda comm: (
                -sum(freq_counter[kw] for kw in comm),
                -len(comm),
                min(comm),
            ),
        )

        node_cluster: Dict[str, int] = {}
        cluster_keywords: Dict[int, List[str]] = {}
        cluster_names: Dict[int, str] = {}

        for cid, comm in enumerate(sorted_communities):
            ordered_kws = sorted(comm, key=lambda kw: (-freq_counter[kw], kw))
            cluster_keywords[cid] = ordered_kws
            theme_name = (
                " / ".join(ordered_kws[:2]) if len(ordered_kws) >= 2 else ordered_kws[0]
            )
            cluster_names[cid] = theme_name
            for kw in ordered_kws:
                node_cluster[kw] = cid
                graph.nodes[kw]["cluster"] = cid
                graph.nodes[kw]["theme_name"] = theme_name

        # Compute node centrality metrics
        num_nodes = graph.number_of_nodes()
        if graph.number_of_edges() > 0:
            if num_nodes > 500:
                betweenness_dict = nx.betweenness_centrality(
                    graph, k=min(num_nodes, 500), weight="weight", seed=42
                )
            else:
                betweenness_dict = nx.betweenness_centrality(graph, weight="weight")
        else:
            betweenness_dict = {kw: 0.0 for kw in graph.nodes()}

        node_records: List[Dict[str, Any]] = []
        for kw in sorted(graph.nodes(), key=lambda k: (-freq_counter[k], k)):
            cid = node_cluster[kw]
            node_records.append(
                {
                    "keyword": kw,
                    "frequency": int(freq_counter[kw]),
                    "cluster": cid,
                    "theme_name": cluster_names[cid],
                    "degree": int(graph.degree(kw)),
                    "weighted_degree": float(graph.degree(kw, weight="weight")),
                    "betweenness": float(betweenness_dict.get(kw, 0.0)),
                }
            )
        nodes_df = pd.DataFrame(node_records, columns=NODES_COLUMNS)

        # Compute Callon centrality and density per cluster
        internal_sum: Dict[int, float] = {cid: 0.0 for cid in cluster_keywords}
        external_sum: Dict[int, float] = {cid: 0.0 for cid in cluster_keywords}

        for u, v, data in graph.edges(data=True):
            w = float(data.get("weight", 0.0))
            cu = node_cluster[u]
            cv = node_cluster[v]
            if cu == cv:
                internal_sum[cu] += w
            else:
                external_sum[cu] += w
                external_sum[cv] += w

        theme_stats: List[Dict[str, Any]] = []
        for cid, kws in cluster_keywords.items():
            n_k = len(kws)
            centrality = 10.0 * external_sum[cid]
            density = (100.0 * internal_sum[cid] / n_k) if n_k > 0 else 0.0
            theme_stats.append(
                {
                    "cluster": cid,
                    "theme_name": cluster_names[cid],
                    "size": n_k,
                    "total_frequency": int(sum(freq_counter[kw] for kw in kws)),
                    "centrality": float(centrality),
                    "density": float(density),
                    "top_keywords": "; ".join(kws[:5]),
                }
            )

        if theme_stats:
            median_c = float(np.median([t["centrality"] for t in theme_stats]))
            median_d = float(np.median([t["density"] for t in theme_stats]))
            for t in theme_stats:
                t["quadrant"] = self._classify_quadrant(
                    t["centrality"], t["density"], median_c, median_d
                )
            themes_df = pd.DataFrame(theme_stats, columns=THEMES_COLUMNS)
        else:
            median_c = 0.0
            median_d = 0.0
            themes_df = pd.DataFrame(columns=THEMES_COLUMNS)

        summary = {
            "num_documents": num_documents,
            "num_keywords": len(nodes_df),
            "num_edges": len(edges_df),
            "num_themes": len(themes_df),
            "normalization": self.normalization,
            "min_freq": self.min_freq,
            "min_cooccurrence": self.min_cooccurrence,
            "median_centrality": median_c,
            "median_density": median_d,
        }

        return CoWordResult(
            nodes_df=nodes_df,
            edges_df=edges_df,
            themes_df=themes_df,
            graph=graph,
            summary=summary,
        )
