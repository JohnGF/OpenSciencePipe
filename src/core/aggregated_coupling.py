import logging
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse as sp

from src.core.gpu_graph_utils import cluster_and_centrality
from src.core.ingestion import extract_countries

logger = logging.getLogger(__name__)

VALID_ENTITY_TYPES = ("author", "source", "country")
VALID_NORMALIZATIONS = (
    "salton_cosine",
    "jaccard",
    "association_strength",
    "raw",
)

NODES_COLUMNS = [
    "entity",
    "papers",
    "unique_references",
    "cluster",
    "degree",
    "weighted_degree",
    "betweenness",
]

EDGES_COLUMNS = [
    "source",
    "target",
    "shared_references",
    "weight",
    "salton_cosine",
    "jaccard",
    "association_strength",
]

CLUSTERS_COLUMNS = [
    "cluster",
    "label",
    "size",
    "total_papers",
    "top_entities",
]

_EMPTY_STRINGS = {"", "nan", "none", "null", "n/a", "na"}
_SOURCE_COL_CANDIDATES = ("Source Title", "Journal", "Venue", "Source")


@dataclass
class AggregatedCouplingResult:
    """Container for Aggregated Bibliographic Coupling analysis outputs."""

    entity_type: str
    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    clusters_df: pd.DataFrame
    graph: nx.Graph
    summary: Dict[str, Any]


class AggregatedCouplingAnalyzer:
    """Aggregated Bibliographic Coupling analyzer by author, source/journal, or country."""

    def __init__(
        self,
        entity_type: str = "source",
        min_papers: int = 1,
        min_shared_refs: int = 1,
        normalization: str = "salton_cosine",
        use_gpu: bool = True,
    ) -> None:
        if entity_type not in VALID_ENTITY_TYPES:
            raise ValueError(
                f"Unknown entity_type '{entity_type}'. Expected one of {VALID_ENTITY_TYPES}."
            )
        if normalization not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown normalization '{normalization}'. Expected one of {VALID_NORMALIZATIONS}."
            )
        self.entity_type = entity_type
        self.min_papers = max(1, int(min_papers))
        self.min_shared_refs = max(1, int(min_shared_refs))
        self.normalization = normalization
        self.use_gpu = bool(use_gpu)

    @staticmethod
    def _is_empty_val(val: Any) -> bool:
        if val is None:
            return True
        if isinstance(val, float) and pd.isna(val):
            return True
        return str(val).strip().lower() in _EMPTY_STRINGS

    @classmethod
    def _parse_references(cls, raw_refs: Any) -> Set[str]:
        if cls._is_empty_val(raw_refs):
            return set()
        tokens = re.split(r"[;\n|]+", str(raw_refs))
        refs: Set[str] = set()
        for tok in tokens:
            cleaned = re.sub(r"\s+", " ", tok).strip().lower()
            if cleaned and cleaned not in _EMPTY_STRINGS:
                refs.add(cleaned)
        return refs

    @classmethod
    def _extract_row_entities(cls, row: pd.Series, entity_type: str) -> List[str]:
        entities: List[str] = []
        seen: Set[str] = set()

        def _add(token: str) -> None:
            cleaned = re.sub(r"\s+", " ", token).strip()
            if cleaned and cleaned.lower() not in _EMPTY_STRINGS and cleaned not in seen:
                seen.add(cleaned)
                entities.append(cleaned)

        if entity_type == "author":
            raw = row.get("Authors")
            if not cls._is_empty_val(raw):
                for part in str(raw).split(";"):
                    _add(part)
        elif entity_type == "source":
            for col in _SOURCE_COL_CANDIDATES:
                if col in row.index and not cls._is_empty_val(row.get(col)):
                    _add(str(row.get(col)))
                    break
        elif entity_type == "country":
            raw_countries = row.get("Countries") if "Countries" in row.index else None
            if not cls._is_empty_val(raw_countries):
                for part in re.split(r"[;,]+", str(raw_countries)):
                    _add(part)
            else:
                raw_affil = row.get("Affiliations") if "Affiliations" in row.index else None
                if not cls._is_empty_val(raw_affil):
                    for affil in str(raw_affil).split(";"):
                        affil_s = affil.strip().rstrip(".")
                        if not affil_s:
                            continue
                        extracted = extract_countries(affil_s)
                        if extracted:
                            for country in extracted:
                                _add(country)
                        else:
                            parts = [p.strip().rstrip(".") for p in affil_s.split(",") if p.strip().rstrip(".")]
                            if parts:
                                _add(parts[-1])

        return entities

    @staticmethod
    def _compute_edge_metrics(r_i: int, r_j: int, shared: int) -> Dict[str, float]:
        denom_prod = r_i * r_j
        salton_cosine = shared / math.sqrt(denom_prod) if denom_prod > 0 else 0.0
        denom_jaccard = r_i + r_j - shared
        jaccard = shared / denom_jaccard if denom_jaccard > 0 else 0.0
        association_strength = shared / denom_prod if denom_prod > 0 else 0.0
        return {
            "salton_cosine": float(salton_cosine),
            "jaccard": float(jaccard),
            "association_strength": float(association_strength),
            "raw": float(shared),
        }

    @staticmethod
    def _detect_communities(graph: nx.Graph) -> List[Set[str]]:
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
        num_documents_with_refs: int = 0,
    ) -> AggregatedCouplingResult:
        return AggregatedCouplingResult(
            entity_type=self.entity_type,
            nodes_df=pd.DataFrame(columns=NODES_COLUMNS),
            edges_df=pd.DataFrame(columns=EDGES_COLUMNS),
            clusters_df=pd.DataFrame(columns=CLUSTERS_COLUMNS),
            graph=nx.Graph(),
            summary={
                "entity_type": self.entity_type,
                "num_documents": num_documents,
                "num_documents_with_refs": num_documents_with_refs,
                "num_entities": 0,
                "num_edges": 0,
                "num_clusters": 0,
                "normalization": self.normalization,
                "min_papers": self.min_papers,
                "min_shared_refs": self.min_shared_refs,
            },
        )

    def analyze(
        self,
        df: pd.DataFrame,
        references_col: str = "References",
    ) -> AggregatedCouplingResult:
        """Run aggregated bibliographic coupling analysis on a publication DataFrame."""
        if df is None or df.empty or references_col not in df.columns:
            num_docs = 0 if df is None else len(df)
            return self._empty_result(num_documents=num_docs, num_documents_with_refs=0)

        num_documents = len(df)
        num_docs_with_refs = 0
        entity_papers: Dict[str, int] = defaultdict(int)
        entity_refs: Dict[str, Set[str]] = defaultdict(set)

        for _, row in df.iterrows():
            refs = self._parse_references(row.get(references_col))
            if not refs:
                continue
            num_docs_with_refs += 1
            entities = self._extract_row_entities(row, self.entity_type)
            for entity in entities:
                entity_papers[entity] += 1
                entity_refs[entity].update(refs)

        eligible_entities = sorted(
            e
            for e, count in entity_papers.items()
            if count >= self.min_papers and len(entity_refs[e]) > 0
        )

        if not eligible_entities:
            return self._empty_result(
                num_documents=num_documents,
                num_documents_with_refs=num_docs_with_refs,
            )

        graph = nx.Graph()
        for entity in eligible_entities:
            graph.add_node(
                entity,
                papers=int(entity_papers[entity]),
                unique_references=int(len(entity_refs[entity])),
            )

        edge_records: List[Dict[str, Any]] = []
        ref_to_idx: Dict[str, int] = {}
        rows: List[int] = []
        cols: List[int] = []
        for ent_idx, entity in enumerate(eligible_entities):
            for ref in entity_refs[entity]:
                col_idx = ref_to_idx.get(ref)
                if col_idx is None:
                    col_idx = len(ref_to_idx)
                    ref_to_idx[ref] = col_idx
                rows.append(ent_idx)
                cols.append(col_idx)

        n_ent = len(eligible_entities)
        n_refs = len(ref_to_idx)
        if rows and n_refs > 0:
            data = np.ones(len(rows), dtype=np.int64)
            X = sp.csr_matrix(
                (data, (rows, cols)), shape=(n_ent, n_refs), dtype=np.int64
            )
            C = (X @ X.T).tocoo()
            for r, c, shared_val in zip(C.row, C.col, C.data):
                if r < c and shared_val >= self.min_shared_refs:
                    e_i = eligible_entities[int(r)]
                    e_j = eligible_entities[int(c)]
                    shared = int(shared_val)
                    metrics = self._compute_edge_metrics(
                        len(entity_refs[e_i]), len(entity_refs[e_j]), shared
                    )
                    weight = metrics[self.normalization]
                    graph.add_edge(
                        e_i,
                        e_j,
                        shared_references=shared,
                        weight=float(weight),
                        salton_cosine=metrics["salton_cosine"],
                        jaccard=metrics["jaccard"],
                        association_strength=metrics["association_strength"],
                    )
                    edge_records.append(
                        {
                            "source": e_i,
                            "target": e_j,
                            "shared_references": shared,
                            "weight": float(weight),
                            "salton_cosine": metrics["salton_cosine"],
                            "jaccard": metrics["jaccard"],
                            "association_strength": metrics["association_strength"],
                        }
                    )

        edges_df = (
            pd.DataFrame(edge_records, columns=EDGES_COLUMNS)
            .sort_values(by=["shared_references", "source", "target"], ascending=[False, True, True])
            .reset_index(drop=True)
            if edge_records
            else pd.DataFrame(columns=EDGES_COLUMNS)
        )

        node_to_cid, betweenness_dict = cluster_and_centrality(
            graph, use_gpu=self.use_gpu
        )
        comm_map: Dict[int, Set[str]] = {}
        for node, cid in node_to_cid.items():
            comm_map.setdefault(cid, set()).add(node)
        raw_communities = list(comm_map.values())
        sorted_communities = sorted(
            raw_communities,
            key=lambda comm: (
                -sum(entity_papers[e] for e in comm),
                -len(comm),
                min(comm),
            ),
        )

        node_cluster: Dict[str, int] = {}
        cluster_records: List[Dict[str, Any]] = []
        for cid, comm in enumerate(sorted_communities):
            ordered = sorted(
                comm,
                key=lambda e: (-entity_papers[e], -len(entity_refs[e]), e),
            )
            for entity in ordered:
                node_cluster[entity] = cid
                graph.nodes[entity]["cluster"] = cid
            cluster_records.append(
                {
                    "cluster": cid,
                    "label": ordered[0],
                    "size": len(ordered),
                    "total_papers": int(sum(entity_papers[e] for e in ordered)),
                    "top_entities": "; ".join(ordered[:5]),
                }
            )

        clusters_df = (
            pd.DataFrame(cluster_records, columns=CLUSTERS_COLUMNS)
            if cluster_records
            else pd.DataFrame(columns=CLUSTERS_COLUMNS)
        )

        node_records: List[Dict[str, Any]] = []
        for entity in sorted(
            graph.nodes(),
            key=lambda e: (-entity_papers[e], -len(entity_refs[e]), e),
        ):
            node_records.append(
                {
                    "entity": entity,
                    "papers": int(entity_papers[entity]),
                    "unique_references": int(len(entity_refs[entity])),
                    "cluster": node_cluster[entity],
                    "degree": int(graph.degree(entity)),
                    "weighted_degree": float(graph.degree(entity, weight="weight")),
                    "betweenness": float(betweenness_dict.get(entity, 0.0)),
                }
            )

        nodes_df = pd.DataFrame(node_records, columns=NODES_COLUMNS)

        summary = {
            "entity_type": self.entity_type,
            "num_documents": num_documents,
            "num_documents_with_refs": num_docs_with_refs,
            "num_entities": len(nodes_df),
            "num_edges": len(edges_df),
            "num_clusters": len(clusters_df),
            "normalization": self.normalization,
            "min_papers": self.min_papers,
            "min_shared_refs": self.min_shared_refs,
        }

        return AggregatedCouplingResult(
            entity_type=self.entity_type,
            nodes_df=nodes_df,
            edges_df=edges_df,
            clusters_df=clusters_df,
            graph=graph,
            summary=summary,
        )


def plot_aggregated_coupling_network(
    result: AggregatedCouplingResult,
    save_path: Optional[str] = None,
    top_n: int = 50,
    title: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Plot an Aggregated Bibliographic Coupling network with nodes sized by papers and colored by cluster."""
    if (
        result is None
        or result.graph is None
        or result.graph.number_of_nodes() == 0
        or result.nodes_df is None
        or result.nodes_df.empty
    ):
        logger.warning("Empty AggregatedCouplingResult; skipping network plot.")
        return None

    top_nodes = result.nodes_df.head(max(1, int(top_n)))["entity"].tolist()
    subgraph = result.graph.subgraph(top_nodes).copy()
    if subgraph.number_of_nodes() == 0:
        return None

    fig, ax = plt.subplots(figsize=(12, 9), dpi=150)

    k_val = 1.6 / math.sqrt(max(1, subgraph.number_of_nodes()))
    pos = nx.spring_layout(subgraph, k=k_val, iterations=80, weight="weight", seed=42)

    clusters = sorted({subgraph.nodes[n].get("cluster", 0) for n in subgraph.nodes()})
    cmap = plt.get_cmap("tab20" if len(clusters) > 10 else "tab10")
    cluster_color = {cid: cmap(idx % cmap.N) for idx, cid in enumerate(clusters)}

    papers_vals = [max(1, int(subgraph.nodes[n].get("papers", 1))) for n in subgraph.nodes()]
    max_papers = max(papers_vals) if papers_vals else 1
    node_sizes = [180.0 + 1100.0 * (p / max_papers) for p in papers_vals]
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

    cluster_labels: Dict[int, str] = {}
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
            title=f"{result.entity_type.title()} Clusters",
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=True,
            fontsize=8,
            title_fontsize=9,
        )

    resolved_title = title or f"Aggregated Bibliographic Coupling ({result.entity_type.title()})"
    ax.set_title(resolved_title, fontsize=13, fontweight="bold", pad=12)
    ax.axis("off")
    fig.tight_layout()

    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        lower_path = save_path.lower()
        if lower_path.endswith(".pdf"):
            fig.savefig(save_path[:-4] + ".png", dpi=300, bbox_inches="tight")
        elif lower_path.endswith(".png"):
            fig.savefig(save_path[:-4] + ".pdf", dpi=300, bbox_inches="tight")

    return fig
