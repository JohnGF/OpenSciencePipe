import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_DOI_EXTRACT_RE = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_doi(raw: Any) -> str:
    """Normalizes a DOI string for case-insensitive matching."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return ""
    s = _DOI_PREFIX_RE.sub("", s).strip().rstrip(".,;)")
    return s.lower()


def _normalize_title(raw: Any) -> str:
    """Normalizes a paper title to lowercase alphanumeric tokens."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return ""
    return _NON_ALNUM_RE.sub(" ", s.lower()).strip()


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    """Converts a value to int if finite, otherwise returns default."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    try:
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return default
        return int(round(num))
    except (TypeError, ValueError):
        return default


def _format_label(authors: Any, title: Any, year: Optional[int], fallback_id: str) -> str:
    """Builds a concise human-readable label like 'FirstAuthor (Year)'."""
    name = ""
    if authors is not None and not (isinstance(authors, float) and pd.isna(authors)):
        if isinstance(authors, (list, tuple)) and authors:
            first_raw = str(authors[0]).strip()
        else:
            raw_str = str(authors).strip()
            if raw_str.lower() in {"", "nan", "none", "n/a"}:
                first_raw = ""
            elif ";" in raw_str:
                first_raw = raw_str.split(";", 1)[0].strip()
            elif "|" in raw_str:
                first_raw = raw_str.split("|", 1)[0].strip()
            else:
                first_raw = raw_str

        if first_raw:
            if "," in first_raw:
                parts = [p.strip() for p in first_raw.split(",") if p.strip()]
                if parts:
                    # Handle "Last, F." vs "First Last, First2 Last2"
                    if len(parts) >= 2 and len(parts[1].replace(".", "").strip()) <= 4:
                        name = parts[0]
                    elif " " in parts[0]:
                        name = parts[0].split()[-1]
                    else:
                        name = parts[0]
            else:
                tokens = first_raw.split()
                name = tokens[-1] if tokens else ""

    if not name:
        t_str = "" if title is None or (isinstance(title, float) and pd.isna(title)) else str(title).strip()
        if t_str and t_str.lower() != "nan":
            words = t_str.split()[:3]
            name = " ".join(words)
            if len(t_str.split()) > 3:
                name += "..."
        else:
            name = str(fallback_id)[:20]

    return f"{name} ({year})" if year is not None else name


@dataclass
class HistoriographResult:
    """Container for Garfield's Historiograph direct-citation backbone analysis."""

    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    paths: List[List[str]]
    graph: nx.DiGraph
    summary: Dict[str, Any] = field(default_factory=dict)


class HistoriographAnalyzer:
    """
    Computes Garfield's Historiograph (chronological direct-citation DAG)
    and Hummon-Doreian Search Path Count (SPC) main paths.

    Edge convention:
        Every directed edge (u -> v) in `graph` and `edges_df` represents
        `u` (cited / older) -> `v` (citing / newer), with `year(u) <= year(v)`,
        so citation flow runs chronologically left-to-right.
    """

    NODE_COLUMNS = [
        "paper_id",
        "label",
        "year",
        "lcs",
        "gcs",
        "in_degree",
        "out_degree",
        "main_path_score",
        "is_main_path",
        "cluster",
    ]
    EDGE_COLUMNS = [
        "source",
        "target",
        "source_year",
        "target_year",
        "spc_weight",
        "is_main_path",
    ]

    def __init__(self, top_n_nodes: int = 30, max_paths: int = 5):
        self.top_n_nodes = max(1, int(top_n_nodes))
        self.max_paths = max(1, int(max_paths))

    def _empty_result(self, total_papers: int = 0) -> HistoriographResult:
        return HistoriographResult(
            nodes_df=pd.DataFrame(columns=self.NODE_COLUMNS),
            edges_df=pd.DataFrame(columns=self.EDGE_COLUMNS),
            paths=[],
            graph=nx.DiGraph(),
            summary={
                "total_papers": total_papers,
                "total_internal_edges": 0,
                "selected_nodes": 0,
                "selected_edges": 0,
                "num_paths": 0,
                "num_clusters": 0,
            },
        )

    def _index_corpus(
        self, df: pd.DataFrame
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], Dict[str, str]]:
        """Extracts canonical paper records and DOI/Title lookup indices."""
        papers: Dict[str, Dict[str, Any]] = {}
        doi_index: Dict[str, str] = {}
        title_index: Dict[str, str] = {}
        has_cite_col = any(c in df.columns for c in ("Cite Count", "Cited by", "citations"))

        for idx, row in df.iterrows():
            raw_pid = row.get("paper_id")
            raw_doi = row.get("DOI")
            raw_eid = row.get("EID")
            raw_title = row.get("Title")

            norm_doi = _normalize_doi(raw_doi)
            norm_title = _normalize_title(raw_title)

            if raw_pid is not None and not (isinstance(raw_pid, float) and pd.isna(raw_pid)) and str(raw_pid).strip():
                pid = str(raw_pid).strip()
            elif norm_doi:
                pid = norm_doi
            elif raw_eid is not None and not (isinstance(raw_eid, float) and pd.isna(raw_eid)) and str(raw_eid).strip():
                pid = str(raw_eid).strip()
            elif norm_title:
                pid = norm_title[:80]
            else:
                pid = f"paper_{idx}"

            # Ensure unique pid if duplicate rows exist
            if pid in papers:
                continue

            year = _safe_int(row.get("Year"))
            gcs_val: Optional[int] = None
            for col in ("Cite Count", "Cited by", "citations"):
                if col in df.columns:
                    gcs_val = _safe_int(row.get(col), default=0)
                    break

            label = _format_label(row.get("Authors"), raw_title, year, pid)
            papers[pid] = {
                "paper_id": pid,
                "label": label,
                "year": year,
                "gcs": gcs_val if has_cite_col else None,
                "title": "" if raw_title is None or (isinstance(raw_title, float) and pd.isna(raw_title)) else str(raw_title),
                "norm_title": norm_title,
                "norm_doi": norm_doi,
                "references": row.get("References"),
            }

            if norm_doi and norm_doi not in doi_index:
                doi_index[norm_doi] = pid
            if raw_eid is not None and not (isinstance(raw_eid, float) and pd.isna(raw_eid)):
                eid_str = str(raw_eid).strip()
                if eid_str and eid_str not in doi_index:
                    doi_index[eid_str.lower()] = pid
            if norm_title and norm_title not in title_index:
                title_index[norm_title] = pid

        return papers, doi_index, title_index

    def _resolve_endpoint(
        self,
        raw_ref: Any,
        papers: Dict[str, Dict[str, Any]],
        doi_index: Dict[str, str],
        title_index: Dict[str, str],
    ) -> Optional[str]:
        """Matches a reference string or ID to a corpus paper_id."""
        if raw_ref is None or (isinstance(raw_ref, float) and pd.isna(raw_ref)):
            return None
        s = str(raw_ref).strip()
        if not s or s.lower() == "nan":
            return None
        if s in papers:
            return s

        norm_d = _normalize_doi(s)
        if norm_d in doi_index:
            return doi_index[norm_d]

        # Extract embedded DOI from full reference string
        for match in _DOI_EXTRACT_RE.findall(s):
            cand = match.lower().rstrip(".,;)")
            if cand in doi_index:
                return doi_index[cand]

        norm_t = _normalize_title(s)
        if not norm_t:
            return None
        if norm_t in title_index:
            return title_index[norm_t]

        # Substring match for formatted bibliographic reference strings
        if len(norm_t) >= 15:
            for c_title, pid in title_index.items():
                if len(c_title) >= 15 and c_title in norm_t:
                    return pid
        return None

    def _extract_internal_edges(
        self,
        papers: Dict[str, Dict[str, Any]],
        doi_index: Dict[str, str],
        title_index: Dict[str, str],
    ) -> List[Tuple[str, str]]:
        """Extracts (cited_id, citing_id) pairs from df['References']."""
        edges: set[Tuple[str, str]] = set()
        for citing_id, info in papers.items():
            raw_refs = info.get("references")
            if raw_refs is None or (isinstance(raw_refs, float) and pd.isna(raw_refs)):
                continue
            if isinstance(raw_refs, (list, tuple)):
                ref_items = [str(r) for r in raw_refs]
            else:
                ref_items = re.split(r"[;\n|]+", str(raw_refs))

            for item in ref_items:
                cited_id = self._resolve_endpoint(item, papers, doi_index, title_index)
                if cited_id and cited_id != citing_id:
                    edges.add((cited_id, citing_id))
        return sorted(edges)

    def _normalize_provided_edges(
        self,
        directed_edges_df: pd.DataFrame,
        papers: Dict[str, Dict[str, Any]],
        doi_index: Dict[str, str],
        title_index: Dict[str, str],
    ) -> List[Tuple[str, str]]:
        """Normalizes externally provided directed edges to (cited_id, citing_id)."""
        if directed_edges_df is None or directed_edges_df.empty:
            return []

        src_col = "source" if "source" in directed_edges_df.columns else directed_edges_df.columns[0]
        if "target" in directed_edges_df.columns:
            dst_col = "target"
            explicit_citing_to_cited = False
        elif "destination" in directed_edges_df.columns:
            # network.py / citations.py convention: source (citing) -> destination (cited)
            dst_col = "destination"
            explicit_citing_to_cited = True
        else:
            dst_col = directed_edges_df.columns[1]
            explicit_citing_to_cited = False

        edges: set[Tuple[str, str]] = set()
        for _, row in directed_edges_df.iterrows():
            u = self._resolve_endpoint(row.get(src_col), papers, doi_index, title_index)
            v = self._resolve_endpoint(row.get(dst_col), papers, doi_index, title_index)
            if not u or not v or u == v:
                continue

            if explicit_citing_to_cited:
                # Flip to cited -> citing
                u, v = v, u
            else:
                yu = papers[u]["year"]
                yv = papers[v]["year"]
                if yu is not None and yv is not None and yu > yv:
                    # Provided as citing -> cited; flip so older -> newer
                    u, v = v, u

            edges.add((u, v))
        return sorted(edges)

    def _build_chronological_dag(
        self,
        papers: Dict[str, Dict[str, Any]],
        raw_edges: List[Tuple[str, str]],
    ) -> nx.DiGraph:
        """
        Builds a chronological DAG where edge (u -> v) means u is cited by v
        and year(u) <= year(v). Same-year cycles are broken deterministically.
        """
        dag = nx.DiGraph()
        for pid, info in papers.items():
            dag.add_node(pid, **info)

        # Keep only chronologically valid edges (year(u) <= year(v) when both known)
        valid_edges: List[Tuple[str, str]] = []
        for u, v in raw_edges:
            if u not in papers or v not in papers or u == v:
                continue
            yu = papers[u]["year"]
            yv = papers[v]["year"]
            if yu is not None and yv is not None and yu > yv:
                continue
            valid_edges.append((u, v))

        # Sort nodes deterministically so cycle breaking is reproducible:
        # earlier year first, then higher global citations, then paper_id.
        node_order = sorted(
            papers.keys(),
            key=lambda pid: (
                papers[pid]["year"] if papers[pid]["year"] is not None else 9999,
                -(papers[pid]["gcs"] or 0),
                pid,
            ),
        )
        rank = {pid: i for i, pid in enumerate(node_order)}

        # Add edges in deterministic order, skipping any edge that would form a cycle
        for u, v in sorted(valid_edges, key=lambda e: (rank[e[0]], rank[e[1]])):
            if dag.has_edge(u, v):
                continue
            if nx.has_path(dag, v, u):
                # Same-year (or missing-year) cycle detected; break it
                continue
            dag.add_edge(u, v)

        return dag

    @staticmethod
    def _compute_spc(dag: nx.DiGraph) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float]]:
        """
        Computes Hummon-Doreian Search Path Count (SPC) weights on a DAG.
        Returns (node_spc, edge_spc).
        """
        if dag.number_of_nodes() == 0:
            return {}, {}

        topo = list(nx.topological_sort(dag))
        n_minus: Dict[str, float] = {}
        for u in topo:
            preds = list(dag.predecessors(u))
            n_minus[u] = 1.0 if not preds else sum(n_minus[p] for p in preds)

        n_plus: Dict[str, float] = {}
        for v in reversed(topo):
            succs = list(dag.successors(v))
            n_plus[v] = 1.0 if not succs else sum(n_plus[q] for q in succs)

        edge_spc: Dict[Tuple[str, str], float] = {}
        for u, v in dag.edges():
            edge_spc[(u, v)] = float(n_minus[u] * n_plus[v])

        node_spc: Dict[str, float] = {}
        for u in dag.nodes():
            node_spc[u] = float(n_minus[u] * n_plus[u]) if dag.degree(u) > 0 else 0.0

        return node_spc, edge_spc

    def _extract_main_paths(
        self,
        dag: nx.DiGraph,
        edge_spc: Dict[Tuple[str, str], float],
    ) -> List[List[str]]:
        """
        Extracts up to `max_paths` highest-SPC chronological citation chains
        from source nodes (in_degree == 0) to sink nodes (out_degree == 0).
        """
        if dag.number_of_edges() == 0:
            return []

        topo = list(nx.topological_sort(dag))
        weights = dict(edge_spc)
        paths: List[List[str]] = []
        seen_paths: set[Tuple[str, ...]] = set()

        for _ in range(self.max_paths):
            # Longest-path DP on DAG from any source to any sink
            best_score: Dict[str, float] = {}
            prev_node: Dict[str, Optional[str]] = {}

            for u in topo:
                preds = list(dag.predecessors(u))
                if not preds:
                    best_score[u] = 0.0
                    prev_node[u] = None
                else:
                    best_p = max(preds, key=lambda p: best_score[p] + weights.get((p, u), 0.0))
                    best_score[u] = best_score[best_p] + weights.get((best_p, u), 0.0)
                    prev_node[u] = best_p

            sinks = [n for n in dag.nodes() if dag.out_degree(n) == 0 and dag.in_degree(n) > 0]
            if not sinks:
                break

            best_sink = max(sinks, key=lambda s: best_score[s])
            if best_score[best_sink] <= 0.0:
                break

            path: List[str] = []
            curr: Optional[str] = best_sink
            while curr is not None:
                path.append(curr)
                curr = prev_node[curr]
            path.reverse()

            if len(path) < 2:
                break

            path_key = tuple(path)
            if path_key in seen_paths:
                break
            seen_paths.add(path_key)
            paths.append(path)

            # Downweight used edges to surface alternative research lines
            for a, b in zip(path[:-1], path[1:]):
                weights[(a, b)] = weights.get((a, b), 0.0) * 0.1

        return paths

    @staticmethod
    def _assign_clusters(subgraph: nx.DiGraph) -> Dict[str, int]:
        """Assigns deterministic community/cluster IDs to nodes in the subgraph."""
        if subgraph.number_of_nodes() == 0:
            return {}

        undirected = subgraph.to_undirected()
        communities: List[set[str]] = []
        if undirected.number_of_edges() > 0:
            try:
                communities = list(nx.community.louvain_communities(undirected, seed=42))
            except Exception:
                communities = list(nx.connected_components(undirected))
        else:
            communities = [{n} for n in subgraph.nodes()]

        # Sort communities by size descending, then lexicographically by smallest node ID
        communities.sort(key=lambda c: (-len(c), min(c)))
        cluster_map: Dict[str, int] = {}
        for cid, comp in enumerate(communities):
            for node in comp:
                cluster_map[node] = cid
        return cluster_map

    def analyze(
        self,
        df: pd.DataFrame,
        directed_edges_df: Optional[pd.DataFrame] = None,
    ) -> HistoriographResult:
        """Runs historiographic citation path analysis on the corpus."""
        if df is None:
            return self._empty_result(0)
        if hasattr(df, "to_pandas"):
            df = df.to_pandas()
        if df.empty:
            return self._empty_result(0)

        papers, doi_index, title_index = self._index_corpus(df)
        if not papers:
            return self._empty_result(len(df))

        if directed_edges_df is not None:
            raw_edges = self._normalize_provided_edges(directed_edges_df, papers, doi_index, title_index)
        else:
            raw_edges = self._extract_internal_edges(papers, doi_index, title_index)

        full_dag = self._build_chronological_dag(papers, raw_edges)
        if full_dag.number_of_edges() == 0:
            return self._empty_result(len(papers))

        node_spc, edge_spc = self._compute_spc(full_dag)
        paths = self._extract_main_paths(full_dag, edge_spc)

        main_path_nodes = {n for p in paths for n in p}
        main_path_edges = {(a, b) for p in paths for a, b in zip(p[:-1], p[1:])}

        # LCS = number of corpus papers citing this paper (out-degree in cited -> citing DAG)
        lcs_map = {n: int(full_dag.out_degree(n)) for n in full_dag.nodes()}
        gcs_map = {
            n: int(papers[n]["gcs"]) if papers[n]["gcs"] is not None else lcs_map[n]
            for n in full_dag.nodes()
        }

        # Select top_n_nodes prioritizing main-path nodes, then SPC / LCS / GCS
        connected_nodes = [n for n in full_dag.nodes() if full_dag.degree(n) > 0]
        ranked_nodes = sorted(
            connected_nodes,
            key=lambda n: (
                1 if n in main_path_nodes else 0,
                node_spc.get(n, 0.0),
                lcs_map.get(n, 0),
                gcs_map.get(n, 0),
                n,
            ),
            reverse=True,
        )
        selected_ids = ranked_nodes[: self.top_n_nodes]
        selected_set = set(selected_ids)

        sub_dag = full_dag.subgraph(selected_set).copy()
        cluster_map = self._assign_clusters(sub_dag)

        node_rows = []
        for pid in selected_ids:
            info = papers[pid]
            node_rows.append(
                {
                    "paper_id": pid,
                    "label": info["label"],
                    "year": info["year"],
                    "lcs": lcs_map[pid],
                    "gcs": gcs_map[pid],
                    "in_degree": int(sub_dag.in_degree(pid)),
                    "out_degree": int(sub_dag.out_degree(pid)),
                    "main_path_score": float(node_spc.get(pid, 0.0)),
                    "is_main_path": pid in main_path_nodes,
                    "cluster": int(cluster_map.get(pid, 0)),
                }
            )

        nodes_df = pd.DataFrame(node_rows, columns=self.NODE_COLUMNS)
        if not nodes_df.empty:
            nodes_df = nodes_df.sort_values(
                by=["year", "lcs", "main_path_score"],
                ascending=[True, False, False],
                na_position="last",
            ).reset_index(drop=True)

        edge_rows = []
        for u, v in sub_dag.edges():
            edge_rows.append(
                {
                    "source": u,
                    "target": v,
                    "source_year": papers[u]["year"],
                    "target_year": papers[v]["year"],
                    "spc_weight": float(edge_spc.get((u, v), 0.0)),
                    "is_main_path": (u, v) in main_path_edges,
                }
            )
        edges_df = pd.DataFrame(edge_rows, columns=self.EDGE_COLUMNS)
        if not edges_df.empty:
            edges_df = edges_df.sort_values(
                by=["is_main_path", "spc_weight"],
                ascending=[False, False],
            ).reset_index(drop=True)

        valid_years = [papers[n]["year"] for n in selected_ids if papers[n]["year"] is not None]
        top_node = max(selected_ids, key=lambda n: (lcs_map[n], node_spc.get(n, 0.0))) if selected_ids else None

        summary = {
            "total_papers": len(papers),
            "total_internal_edges": full_dag.number_of_edges(),
            "selected_nodes": len(nodes_df),
            "selected_edges": len(edges_df),
            "num_paths": len(paths),
            "num_clusters": len(set(cluster_map.values())) if cluster_map else 0,
            "year_min": min(valid_years) if valid_years else None,
            "year_max": max(valid_years) if valid_years else None,
            "top_paper_id": top_node,
            "top_paper_lcs": lcs_map.get(top_node, 0) if top_node else 0,
        }

        return HistoriographResult(
            nodes_df=nodes_df,
            edges_df=edges_df,
            paths=paths,
            graph=sub_dag,
            summary=summary,
        )


def plot_historiograph(
    result: HistoriographResult,
    save_path: Optional[str] = None,
    title: str = "Historiographic Direct Citation Network",
):
    """
    Plots Garfield's Historiograph as a chronological left-to-right DAG.
    x-axis = publication year; y-axis = separated by research cluster.
    """
    fig, ax = plt.subplots(figsize=(13, 7.5))

    if result is None or result.nodes_df is None or result.nodes_df.empty:
        ax.text(
            0.5,
            0.5,
            "No internal citation paths found in corpus",
            ha="center",
            va="center",
            fontsize=12,
            color="#555555",
            transform=ax.transAxes,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_axis_off()
        if save_path:
            _save_figure(fig, save_path)
            plt.close(fig)
        return fig

    nodes_df = result.nodes_df.copy()
    edges_df = result.edges_df if result.edges_df is not None else pd.DataFrame()

    # Fill missing years with median year so every node has a finite x coordinate
    valid_years = pd.to_numeric(nodes_df["year"], errors="coerce").dropna()
    fallback_year = int(valid_years.median()) if not valid_years.empty else 2020
    nodes_df["_x"] = pd.to_numeric(nodes_df["year"], errors="coerce").fillna(fallback_year)

    # Spread nodes vertically by cluster, and within same (year, cluster) to prevent overlap
    clusters = sorted(nodes_df["cluster"].unique().tolist())
    cluster_to_band = {c: idx for idx, c in enumerate(clusters)}

    pos: Dict[str, Tuple[float, float]] = {}
    grouped = nodes_df.groupby(["cluster", "_x"], sort=True)
    for (cluster_id, x_val), group in grouped:
        band = cluster_to_band[cluster_id]
        k = len(group)
        offsets = np.linspace(-0.32, 0.32, k) if k > 1 else [0.0]
        group_sorted = group.sort_values(by=["lcs", "main_path_score"], ascending=[False, False])
        for (_, row), dy in zip(group_sorted.iterrows(), offsets):
            pos[row["paper_id"]] = (float(x_val), float(band) + float(dy))

    # Draw non-main-path edges first, then main-path edges on top
    if not edges_df.empty:
        for is_mp in (False, True):
            sub_e = edges_df[edges_df["is_main_path"] == is_mp]
            for _, erow in sub_e.iterrows():
                u, v = erow["source"], erow["target"]
                if u not in pos or v not in pos:
                    continue
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                ax.annotate(
                    "",
                    xy=(x2, y2),
                    xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.5,head_width=0.3",
                        color="#D62728" if is_mp else "#B0B8C4",
                        lw=2.2 if is_mp else 0.9,
                        alpha=0.9 if is_mp else 0.45,
                        connectionstyle="arc3,rad=0.08" if abs(y2 - y1) < 1e-6 else "arc3,rad=0.04",
                        shrinkA=6,
                        shrinkB=6,
                    ),
                    zorder=3 if is_mp else 1,
                )

    cmap = plt.get_cmap("tab10")
    for _, row in nodes_df.iterrows():
        pid = row["paper_id"]
        x, y = pos[pid]
        lcs = float(row.get("lcs", 0) or 0)
        size = 90.0 + 45.0 * math.sqrt(max(lcs, 0.0))
        color = cmap(int(row["cluster"]) % 10)
        is_mp = bool(row.get("is_main_path", False))
        ax.scatter(
            [x],
            [y],
            s=size,
            color=color,
            edgecolors="#D62728" if is_mp else "#222222",
            linewidths=1.8 if is_mp else 0.8,
            alpha=0.92,
            zorder=4,
        )
        ax.text(
            x,
            y + 0.08,
            str(row["label"]),
            fontsize=8,
            ha="center",
            va="bottom",
            color="#111111",
            fontweight="bold" if is_mp else "normal",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72),
            zorder=5,
        )

    ax.set_xlabel("Publication Year", fontsize=11)
    ax.set_ylabel("Research Line / Cluster", fontsize=11)
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels([f"Cluster {c}" for c in clusters])
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    # Integer year ticks
    x_vals = sorted(set(int(round(x)) for x, _ in pos.values()))
    if x_vals:
        if len(x_vals) <= 15:
            ax.set_xticks(x_vals)
        ax.set_xlim(min(x_vals) - 0.8, max(x_vals) + 0.8)
    ax.set_ylim(-0.6, max(len(clusters) - 0.4, 0.6))

    plt.tight_layout()
    if save_path:
        _save_figure(fig, save_path)
        plt.close(fig)
    return fig


def _save_figure(fig: plt.Figure, save_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(save_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if save_path.lower().endswith(".pdf"):
        png_path = save_path[:-4] + ".png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
