import itertools
import random
from collections import Counter

import networkx as nx

from src.core.gpu_graph_utils import (
    cluster_and_centrality,
    is_cugraph_available,
    sparse_cooccurrence_pairs,
)


def _brute_force_cooccurrence(doc_items, min_freq: int = 1, min_cooccurrence: int = 1):
    freq_counter = Counter()
    pair_counter = Counter()
    for items in doc_items:
        unique = sorted(set(items))
        for item in unique:
            freq_counter[item] += 1
        for u, v in itertools.combinations(unique, 2):
            pair_counter[(u, v)] += 1

    freqs = {k: v for k, v in freq_counter.items() if v >= min_freq}
    pairs = [
        (u, v, c)
        for (u, v), c in sorted(pair_counter.items())
        if u in freqs and v in freqs and c >= min_cooccurrence
    ]
    return freqs, pairs


def test_is_cugraph_available_returns_bool():
    assert isinstance(is_cugraph_available(), bool)


def test_sparse_cooccurrence_pairs_empty_and_edge_cases():
    assert sparse_cooccurrence_pairs([]) == ({}, [])
    assert sparse_cooccurrence_pairs([[], []]) == ({}, [])
    freqs, pairs = sparse_cooccurrence_pairs([["a", "a"], ["b"]], min_freq=2)
    assert freqs == {}
    assert pairs == []


def test_sparse_cooccurrence_pairs_matches_bruteforce_random():
    rng = random.Random(12345)
    vocab = [f"term_{i:02d}" for i in range(25)]
    docs = []
    for _ in range(80):
        k = rng.randint(0, 10)
        # Sample with replacement to verify within-document deduplication
        docs.append([rng.choice(vocab) for _ in range(k)])

    for min_freq in (1, 3, 5):
        for min_cooc in (1, 2, 4):
            got_freqs, got_pairs = sparse_cooccurrence_pairs(
                docs, min_freq=min_freq, min_cooccurrence=min_cooc
            )
            exp_freqs, exp_pairs = _brute_force_cooccurrence(
                docs, min_freq=min_freq, min_cooccurrence=min_cooc
            )
            assert got_freqs == exp_freqs
            assert got_pairs == exp_pairs


def test_cluster_and_centrality_empty_graph():
    G = nx.Graph()
    clusters, betweenness = cluster_and_centrality(G, use_gpu=False)
    assert clusters == {}
    assert betweenness == {}


def test_cluster_and_centrality_disconnected_no_edges():
    G = nx.Graph()
    G.add_nodes_from(["a", "b", "c"])
    clusters, betweenness = cluster_and_centrality(G, use_gpu=False)
    assert set(clusters.keys()) == {"a", "b", "c"}
    assert len(set(clusters.values())) == 3
    assert betweenness == {"a": 0.0, "b": 0.0, "c": 0.0}


def test_cluster_and_centrality_multi_community_graph():
    G = nx.Graph()
    # Two dense cliques connected by a single weak bridge edge
    clique1 = ["a1", "a2", "a3", "a4"]
    clique2 = ["b1", "b2", "b3", "b4"]
    for u in clique1:
        for v in clique1:
            if u < v:
                G.add_edge(u, v, weight=5.0)
    for u in clique2:
        for v in clique2:
            if u < v:
                G.add_edge(u, v, weight=5.0)
    G.add_edge("a1", "b1", weight=0.1)

    clusters, betweenness = cluster_and_centrality(G, use_gpu=False, seed=42)
    assert set(clusters.keys()) == set(clique1 + clique2)
    assert len({clusters[n] for n in clique1}) == 1
    assert len({clusters[n] for n in clique2}) == 1
    assert clusters["a1"] != clusters["b1"]
    assert betweenness["a1"] > 0.0
    assert betweenness["b1"] > 0.0
    assert betweenness["a2"] == 0.0
