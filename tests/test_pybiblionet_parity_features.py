"""Tests for multi-algorithm community detection, full centralities, OpenAlex base-set expansion, and cluster pie-chart plots."""

import os
from unittest.mock import patch

import networkx as nx
import pandas as pd
import pytest

from src.core.collectors.openalex import OpenAlexCollector
from src.core.gpu_graph_utils import (
    SUPPORTED_COMMUNITY_ALGORITHMS,
    compute_node_centralities,
    detect_communities,
)
from src.core.viz import Visualizer


def _two_clique_graph() -> nx.Graph:
    G = nx.Graph()
    for u in range(4):
        for v in range(u + 1, 4):
            G.add_edge(f"A{u}", f"A{v}", weight=2.0)
    for u in range(4):
        for v in range(u + 1, 4):
            G.add_edge(f"B{u}", f"B{v}", weight=2.0)
    G.add_edge("A0", "B0", weight=0.5)
    return G


def test_detect_communities_all_algorithms_exact_two_cliques():
    G = _two_clique_graph()
    for algo in SUPPORTED_COMMUNITY_ALGORITHMS:
        part = detect_communities(G, algorithm=algo, n_clusters=2, use_gpu=False)
        assert set(part.keys()) == set(G.nodes()), f"Missing nodes for {algo}"
        clique_a = {part[f"A{i}"] for i in range(4)}
        clique_b = {part[f"B{i}"] for i in range(4)}
        assert len(clique_a) == 1, f"{algo} split clique A: {clique_a}"
        assert len(clique_b) == 1, f"{algo} split clique B: {clique_b}"
        assert clique_a != clique_b, f"{algo} merged both cliques"


def test_compute_node_centralities_values_and_validation():
    G = _two_clique_graph()
    res = compute_node_centralities(
        G,
        metrics=["degree", "betweenness", "closeness", "eigenvector", "pagerank"],
        use_gpu=False,
    )
    assert set(res.keys()) == {"degree", "betweenness", "closeness", "eigenvector", "pagerank"}
    for m, vals in res.items():
        assert set(vals.keys()) == set(G.nodes()), f"Missing nodes for {m}"
        # Bridge node A0 must strictly exceed non-bridge A1 across all 5 metrics
        assert vals["A0"] > vals["A1"], f"Expected A0 > A1 for {m}"
        # Symmetric nodes A1, A2, A3 must agree
        assert vals["A1"] == pytest.approx(vals["A2"], rel=1e-6)
        assert vals["A2"] == pytest.approx(vals["A3"], rel=1e-6)

    with pytest.raises(ValueError):
        compute_node_centralities(G, metrics=["unknown_metric"], use_gpu=False)
    with pytest.raises(ValueError):
        compute_node_centralities(G, metrics=["in_degree"], use_gpu=False)

    DG = nx.DiGraph([("p1", "p2"), ("p2", "p3"), ("p1", "p3")])
    d_res = compute_node_centralities(DG, metrics=["in_degree", "out_degree"], use_gpu=False)
    assert d_res["in_degree"]["p3"] == pytest.approx(1.0)
    assert d_res["in_degree"]["p1"] == pytest.approx(0.0)
    assert d_res["out_degree"]["p1"] == pytest.approx(1.0)
    assert d_res["out_degree"]["p3"] == pytest.approx(0.0)


def test_openalex_expand_base_set_root_base_and_budget_split():
    collector = OpenAlexCollector(email="test@example.com")
    many_refs = "; ".join(f"https://openalex.org/W{200 + i}" for i in range(10))
    root_df = pd.DataFrame(
        [
            {
                "Title": "Root Paper",
                "Abstract": "Root abstract",
                "Authors": "Alice",
                "Year": 2024,
                "Affiliations": "Univ A",
                "DOI": "10.1000/root",
                "EID": "https://openalex.org/W100",
                "Author Keywords": "science mapping",
                "Cite Count": 10,
                "References": many_refs,
                "Countries": ["PT"],
                "Partner_Institutions": ["Univ A|PT"],
                "Author_FCUL_Flags": [],
                "Source": "OpenAlex",
            }
        ]
    )

    def _work(wid: str, title: str, year: int):
        return {
            "title": title,
            "abstract_inverted_index": {"test": [0]},
            "authorships": [],
            "publication_year": year,
            "doi": f"10.1000/{wid}",
            "ids": {"openalex": f"https://openalex.org/{wid}"},
            "keywords": [],
            "cited_by_count": 1,
            "referenced_works": [],
        }

    def fake_request(params):
        flt = params.get("filter", "")
        if flt.startswith("cites:W100"):
            return {"results": [_work("W300", "Citing 1", 2025), _work("W301", "Citing 2", 2025)]}
        if flt.startswith("openalex_id:"):
            ids = flt.split("openalex_id:")[1].split("|")
            return {"results": [_work(wid, f"Cited {wid}", 2020) for wid in ids]}
        return {"results": []}

    with patch.object(collector, "_make_request", side_effect=fake_request):
        combined = collector.expand_base_set(root_df, max_per_paper=10, max_total_base=4)

    # 1 root + 4 base (2 citing + 2 cited) -> neither direction starved
    assert len(combined) == 5
    roles = combined["Set_Role"].value_counts().to_dict()
    assert roles == {"root": 1, "base": 4}
    titles = set(combined["Title"])
    assert "Citing 1" in titles and "Citing 2" in titles


def test_plot_clustered_pie_network_with_nan_weights(tmp_path):
    nodes_df = pd.DataFrame(
        [
            {"Id": "n1", "Cluster": 0, "Country": "PT"},
            {"Id": "n2", "Cluster": 0, "Country": "PT"},
            {"Id": "n3", "Cluster": 0, "Country": "US"},
            {"Id": "n4", "Cluster": 1, "Country": "DE"},
            {"Id": "n5", "Cluster": 1, "Country": "FR"},
        ]
    )
    edges_df = pd.DataFrame(
        [
            {"Source": "n1", "Target": "n4", "Weight": float("nan")},
            {"Source": "n2", "Target": "n5", "Weight": 2.0},
        ]
    )
    out = tmp_path / "cluster_pie.png"
    viz = Visualizer()
    viz.plot_clustered_pie_network(
        nodes_df,
        edges_df,
        composition_col="Country",
        save_path=str(out),
    )
    assert out.exists() and os.path.getsize(out) > 1000
