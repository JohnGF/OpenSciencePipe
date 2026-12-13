import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy import sparse as sp

logger = logging.getLogger(__name__)


def is_cugraph_available() -> bool:
    """Return True if both cudf and cugraph can be imported."""
    try:
        import cudf  # noqa: F401
        import cugraph  # noqa: F401

        return True
    except Exception:
        return False


def sparse_cooccurrence_pairs(
    doc_items: Sequence[Iterable[str]],
    min_freq: int = 1,
    min_cooccurrence: int = 1,
) -> Tuple[Dict[str, int], List[Tuple[str, str, int]]]:
    """Count per-item document frequencies and exact co-occurrence pairs using CSR matrix multiplication.

    Deduplicates items within each document, keeps items with frequency >= min_freq,
    builds a binary CSR matrix X (n_docs x n_kept_items), computes C = (X.T @ X).tocoo(),
    and extracts upper-triangle pairs (u, v, c_ij) with u < v and c_ij >= min_cooccurrence.
    """
    if not doc_items:
        return {}, []

    freq_counter: Counter = Counter()
    dedup_docs: List[set] = []
    for items in doc_items:
        if not items:
            continue
        unique = set(items)
        if unique:
            dedup_docs.append(unique)
            freq_counter.update(unique)

    kept_items = sorted(item for item, cnt in freq_counter.items() if cnt >= min_freq)
    freqs: Dict[str, int] = {item: int(freq_counter[item]) for item in kept_items}

    if not kept_items or not dedup_docs:
        return freqs, []

    item_to_idx = {item: idx for idx, item in enumerate(kept_items)}
    rows: List[int] = []
    cols: List[int] = []
    for doc_idx, unique in enumerate(dedup_docs):
        for item in unique:
            col_idx = item_to_idx.get(item)
            if col_idx is not None:
                rows.append(doc_idx)
                cols.append(col_idx)

    if not rows:
        return freqs, []

    data = np.ones(len(rows), dtype=np.int64)
    X = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(dedup_docs), len(kept_items)),
        dtype=np.int64,
    )
    C = (X.T @ X).tocoo()

    pairs: List[Tuple[str, str, int]] = []
    for r, c, val in zip(C.row, C.col, C.data):
        if r < c and val >= min_cooccurrence:
            pairs.append((kept_items[int(r)], kept_items[int(c)], int(val)))

    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return freqs, pairs


def cluster_and_centrality(
    G: nx.Graph,
    use_gpu: bool = True,
    seed: int = 42,
) -> Tuple[Dict[Any, int], Dict[Any, float]]:
    """Compute Louvain communities and betweenness centrality with optional cuGraph GPU acceleration."""
    num_nodes = G.number_of_nodes()
    if num_nodes == 0:
        return {}, {}

    if G.number_of_edges() == 0:
        try:
            ordered_nodes = sorted(G.nodes())
        except TypeError:
            ordered_nodes = list(G.nodes())
        clusters = {node: idx for idx, node in enumerate(ordered_nodes)}
        betweenness = {node: 0.0 for node in G.nodes()}
        return clusters, betweenness

    if use_gpu and is_cugraph_available():
        try:
            import cudf
            import cugraph

            nodes = list(G.nodes())
            node_to_idx = {node: idx for idx, node in enumerate(nodes)}
            src_idx: List[int] = []
            dst_idx: List[int] = []
            weights: List[float] = []
            for u, v, data in G.edges(data=True):
                src_idx.append(node_to_idx[u])
                dst_idx.append(node_to_idx[v])
                weights.append(float(data.get("weight", 1.0)))

            gdf = cudf.DataFrame(
                {
                    "src": np.asarray(src_idx, dtype=np.int32),
                    "dst": np.asarray(dst_idx, dtype=np.int32),
                    "weight": np.asarray(weights, dtype=np.float64),
                }
            )
            cg = cugraph.Graph(directed=False)
            cg.from_cudf_edgelist(
                gdf,
                source="src",
                destination="dst",
                edge_attr="weight",
                renumber=False,
            )

            parts_df, _modularity = cugraph.louvain(cg)
            bc_df = cugraph.betweenness_centrality(
                cg, k=min(256, num_nodes), normalized=True
            )

            clusters: Dict[Any, int] = {}
            max_cid = -1
            for v_idx, part in zip(
                parts_df["vertex"].to_pandas().tolist(),
                parts_df["partition"].to_pandas().tolist(),
            ):
                cid = int(part)
                clusters[nodes[int(v_idx)]] = cid
                if cid > max_cid:
                    max_cid = cid

            # Assign any isolated nodes (not present in edge list) their own cluster IDs
            for node in nodes:
                if node not in clusters:
                    max_cid += 1
                    clusters[node] = max_cid

            betweenness: Dict[Any, float] = {node: 0.0 for node in nodes}
            for v_idx, bc_val in zip(
                bc_df["vertex"].to_pandas().tolist(),
                bc_df["betweenness_centrality"].to_pandas().tolist(),
            ):
                betweenness[nodes[int(v_idx)]] = float(bc_val)

            return clusters, betweenness
        except Exception as exc:
            logger.warning(
                "cuGraph GPU clustering/centrality failed (%s); falling back to NetworkX CPU.",
                exc,
            )

    # CPU fallback
    try:
        communities = nx.community.louvain_communities(G, weight="weight", seed=seed)
    except Exception as exc:
        logger.warning(
            "Louvain community detection failed (%s); falling back to greedy modularity.",
            exc,
        )
        communities = nx.community.greedy_modularity_communities(G, weight="weight")

    clusters = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            clusters[node] = cid

    if num_nodes > 500:
        raw_bc = nx.betweenness_centrality(
            G, k=min(256, num_nodes), weight="weight", normalized=True, seed=seed
        )
    else:
        raw_bc = nx.betweenness_centrality(G, weight="weight", normalized=True)

    betweenness = {node: float(raw_bc.get(node, 0.0)) for node in G.nodes()}
    return clusters, betweenness
