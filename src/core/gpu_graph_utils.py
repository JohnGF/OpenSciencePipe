import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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


SUPPORTED_COMMUNITY_ALGORITHMS = (
    "louvain",
    "leiden",
    "infomap",
    "sbm",
    "girvan_newman",
    "spectral",
    "greedy_modularity",
    "label_propagation",
)

SUPPORTED_CENTRALITIES = (
    "degree",
    "betweenness",
    "closeness",
    "eigenvector",
    "pagerank",
    "in_degree",
    "out_degree",
)


def _isolated_partition(G: nx.Graph) -> Dict[Any, int]:
    """Assign each node a deterministic cluster ID when no edges exist."""
    try:
        ordered = sorted(G.nodes())
    except TypeError:
        ordered = list(G.nodes())
    return {node: idx for idx, node in enumerate(ordered)}


def _communities_to_map(communities: Iterable[Iterable[Any]], all_nodes: Iterable[Any]) -> Dict[Any, int]:
    """Convert an iterable of node sets into a complete node -> cluster_id map."""
    clusters: Dict[Any, int] = {}
    max_cid = -1
    for cid, comm in enumerate(communities):
        max_cid = cid
        for node in comm:
            clusters[node] = cid
    for node in all_nodes:
        if node not in clusters:
            max_cid += 1
            clusters[node] = max_cid
    return clusters


def _nx_to_igraph(undirected: nx.Graph):
    """Convert an undirected NetworkX graph to an igraph Graph with node list and edge weights."""
    import igraph as ig

    nodes = list(undirected.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    edge_list = [(node_to_idx[u], node_to_idx[v]) for u, v in undirected.edges()]
    weights = [float(d.get("weight", 1.0)) for _, _, d in undirected.edges(data=True)]
    ig_graph = ig.Graph(n=len(nodes), edges=edge_list, directed=False)
    return ig_graph, nodes, weights


def _fit_degree_corrected_sbm(
    undirected: nx.Graph,
    k: int,
    seed: int = 42,
    max_iter: int = 15,
) -> Dict[Any, int]:
    """Fit a degree-corrected Stochastic Block Model via spectral init + coordinate ascent."""
    from sklearn.cluster import SpectralClustering

    nodes = list(undirected.nodes())
    n = len(nodes)
    k = max(2, min(k, n - 1))
    adj = nx.to_numpy_array(undirected, nodelist=nodes, weight="weight")

    labels = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        random_state=seed,
        assign_labels="kmeans",
    ).fit_predict(adj)

    deg = adj.sum(axis=1)
    eps = 1e-6

    def _dcsbm_ll(lbls: np.ndarray) -> float:
        kappa = np.bincount(lbls, weights=deg, minlength=k) + eps
        ll = 0.0
        for r in range(k):
            mask_r = lbls == r
            if not np.any(mask_r):
                continue
            sub_r = adj[mask_r]
            for s in range(r, k):
                mask_s = lbls == s
                if not np.any(mask_s):
                    continue
                m_rs = float(sub_r[:, mask_s].sum())
                if m_rs > 0:
                    factor = 1.0 if r == s else 2.0
                    ll += factor * m_rs * np.log(m_rs / (kappa[r] * kappa[s]))
        return ll

    best_ll = _dcsbm_ll(labels)
    for _ in range(max_iter):
        improved = False
        for i in range(n):
            cur = int(labels[i])
            best_c = cur
            for cand in range(k):
                if cand == cur:
                    continue
                labels[i] = cand
                cand_ll = _dcsbm_ll(labels)
                if cand_ll > best_ll + 1e-9:
                    best_ll = cand_ll
                    best_c = cand
                    improved = True
            labels[i] = best_c
        if not improved:
            break

    return {node: int(lbl) for node, lbl in zip(nodes, labels)}


def detect_communities(
    G: nx.Graph,
    algorithm: str = "louvain",
    seed: int = 42,
    n_clusters: Optional[int] = None,
    use_gpu: bool = True,
) -> Dict[Any, int]:
    """Detect communities using one of several standard graph-partitioning algorithms.

    Supports ``louvain``, ``leiden``, ``infomap``, ``sbm``, ``girvan_newman``,
    ``spectral``, ``greedy_modularity``, and ``label_propagation``. Requires
    ``igraph`` for ``leiden``/``infomap`` and ``scikit-learn`` for ``sbm``/``spectral``.
    """
    num_nodes = G.number_of_nodes()
    if num_nodes == 0:
        return {}
    if G.number_of_edges() == 0:
        return _isolated_partition(G)

    algo = algorithm.lower().strip()
    if algo not in SUPPORTED_COMMUNITY_ALGORITHMS:
        raise ValueError(
            f"Unsupported community algorithm '{algorithm}'. Choose from: {SUPPORTED_COMMUNITY_ALGORITHMS}"
        )

    undirected = G.to_undirected() if G.is_directed() else G

    if algo == "louvain" and use_gpu and is_cugraph_available():
        clusters, _ = _cugraph_louvain_and_betweenness(undirected, compute_betweenness=False)
        if clusters is not None:
            return clusters

    if algo == "leiden":
        ig_graph, nodes, weights = _nx_to_igraph(undirected)
        part = ig_graph.community_leiden(objective_function="modularity", weights=weights)
        return {nodes[idx]: int(cid) for idx, cid in enumerate(part.membership)}

    if algo == "infomap":
        ig_graph, nodes, weights = _nx_to_igraph(undirected)
        part = ig_graph.community_infomap(edge_weights=weights)
        return {nodes[idx]: int(cid) for idx, cid in enumerate(part.membership)}

    if algo == "sbm":
        target_k = n_clusters or max(2, min(10, int(np.sqrt(num_nodes))))
        return _fit_degree_corrected_sbm(undirected, k=target_k, seed=seed)

    if algo == "girvan_newman":
        target_k = n_clusters or max(2, min(10, int(np.sqrt(num_nodes))))
        comp_gen = nx.community.girvan_newman(undirected)
        chosen = None
        for comm_tuple in comp_gen:
            chosen = comm_tuple
            if len(comm_tuple) >= target_k:
                break
        if chosen is not None:
            return _communities_to_map(chosen, undirected.nodes())

    if algo == "spectral":
        from sklearn.cluster import SpectralClustering

        nodes = list(undirected.nodes())
        k = max(2, min(n_clusters or max(2, min(10, int(np.sqrt(num_nodes)))), num_nodes - 1))
        adj = nx.to_numpy_array(undirected, nodelist=nodes, weight="weight")
        labels = SpectralClustering(
            n_clusters=k,
            affinity="precomputed",
            random_state=seed,
            assign_labels="kmeans",
        ).fit_predict(adj)
        return {node: int(lbl) for node, lbl in zip(nodes, labels)}

    if algo == "label_propagation":
        comms = nx.community.asyn_lpa_communities(undirected, weight="weight", seed=seed)
        return _communities_to_map(comms, undirected.nodes())

    if algo == "greedy_modularity":
        comms = nx.community.greedy_modularity_communities(undirected, weight="weight")
        return _communities_to_map(comms, undirected.nodes())

    # Default: CPU Louvain with greedy modularity fallback
    try:
        comms = nx.community.louvain_communities(undirected, weight="weight", seed=seed)
    except Exception as exc:
        logger.warning("Louvain failed (%s); falling back to greedy modularity.", exc)
        comms = nx.community.greedy_modularity_communities(undirected, weight="weight")
    return _communities_to_map(comms, undirected.nodes())


def compute_node_centralities(
    G: nx.Graph,
    metrics: Optional[Sequence[str]] = None,
    seed: int = 42,
    use_gpu: bool = True,
) -> Dict[str, Dict[Any, float]]:
    """Compute a suite of node centrality measures on a NetworkX graph.

    Supported metrics: ``degree``, ``betweenness``, ``closeness``,
    ``eigenvector``, ``pagerank``, and (for directed graphs) ``in_degree``,
    ``out_degree``.
    """
    nodes = list(G.nodes())
    if not nodes:
        return {}

    requested = [m.lower().strip() for m in metrics] if metrics is not None else [
        "degree",
        "betweenness",
        "closeness",
        "eigenvector",
        "pagerank",
    ]
    for m in requested:
        if m not in SUPPORTED_CENTRALITIES:
            raise ValueError(f"Unsupported centrality metric '{m}'. Choose from: {SUPPORTED_CENTRALITIES}")
        if m in ("in_degree", "out_degree") and not G.is_directed():
            raise ValueError(f"Centrality metric '{m}' requires a directed graph.")

    results: Dict[str, Dict[Any, float]] = {}

    if G.number_of_edges() == 0:
        for m in requested:
            results[m] = {n: 0.0 for n in nodes}
        return results

    for m in requested:
        if m == "degree":
            raw = nx.degree_centrality(G)
        elif m == "in_degree":
            raw = nx.in_degree_centrality(G)
        elif m == "out_degree":
            raw = nx.out_degree_centrality(G)
        elif m == "betweenness":
            if use_gpu and is_cugraph_available() and not G.is_directed():
                _, gpu_bc = _cugraph_louvain_and_betweenness(G, compute_louvain=False)
                if gpu_bc is not None:
                    results[m] = gpu_bc
                    continue
            if len(nodes) > 500:
                raw = nx.betweenness_centrality(
                    G, k=min(256, len(nodes)), weight="weight", normalized=True, seed=seed
                )
            else:
                raw = nx.betweenness_centrality(G, weight="weight", normalized=True)
        elif m == "closeness":
            raw = nx.closeness_centrality(G)
        elif m == "eigenvector":
            try:
                raw = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
            except nx.PowerIterationFailedConvergence:
                raw = nx.eigenvector_centrality_numpy(G, weight="weight")
        else:  # pagerank
            raw = nx.pagerank(G, weight="weight")

        results[m] = {n: float(raw.get(n, 0.0)) for n in nodes}

    return results


def _cugraph_louvain_and_betweenness(
    G: nx.Graph,
    compute_louvain: bool = True,
    compute_betweenness: bool = True,
) -> Tuple[Optional[Dict[Any, int]], Optional[Dict[Any, float]]]:
    """Run cuGraph Louvain and/or betweenness centrality on an undirected NetworkX graph."""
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

        clusters: Optional[Dict[Any, int]] = None
        if compute_louvain:
            parts_df, _modularity = cugraph.louvain(cg)
            clusters = {}
            max_cid = -1
            for v_idx, part in zip(
                parts_df["vertex"].to_pandas().tolist(),
                parts_df["partition"].to_pandas().tolist(),
            ):
                cid = int(part)
                clusters[nodes[int(v_idx)]] = cid
                if cid > max_cid:
                    max_cid = cid
            for node in nodes:
                if node not in clusters:
                    max_cid += 1
                    clusters[node] = max_cid

        betweenness: Optional[Dict[Any, float]] = None
        if compute_betweenness:
            bc_df = cugraph.betweenness_centrality(
                cg, k=min(256, len(nodes)), normalized=True
            )
            betweenness = {node: 0.0 for node in nodes}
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
        return None, None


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
        return _isolated_partition(G), {node: 0.0 for node in G.nodes()}

    if use_gpu and is_cugraph_available():
        clusters, betweenness = _cugraph_louvain_and_betweenness(G)
        if clusters is not None and betweenness is not None:
            return clusters, betweenness

    clusters = detect_communities(G, algorithm="louvain", seed=seed, use_gpu=False)
    betweenness = compute_node_centralities(
        G, metrics=["betweenness"], seed=seed, use_gpu=False
    )["betweenness"]
    return clusters, betweenness
