import math

import networkx as nx
import polars as pl
import pytest

from src.core.coword import (
    EDGES_COLUMNS,
    NODES_COLUMNS,
    THEMES_COLUMNS,
    CoWordAnalyzer,
    CoWordResult,
)


def test_invalid_normalization_raises():
    with pytest.raises(ValueError, match="Unknown normalization"):
        CoWordAnalyzer(normalization="unknown_metric")


def test_extract_keyword_lists_dedup_and_mapping():
    df = pl.DataFrame(
        {
            "Author Keywords": [
                "BCI; EEG; bci; Motor Imagery ",
                "deep learning, CNN, deep learning",
                None,
                "   ",
            ]
        }
    )
    analyzer = CoWordAnalyzer(
        term_mapping={"bci": "brain-computer interface", "cnn": "convolutional neural network"}
    )
    lists = analyzer.extract_keyword_lists(df)
    assert lists == [
        ["brain-computer interface", "eeg", "motor imagery"],
        ["deep learning", "convolutional neural network"],
        [],
        [],
    ]


def test_extract_keyword_lists_fallback_columns():
    df_kw = pl.DataFrame({"Keywords": ["alpha; beta", "beta; gamma"]})
    analyzer = CoWordAnalyzer()
    assert analyzer.extract_keyword_lists(df_kw) == [["alpha", "beta"], ["beta", "gamma"]]

    df_proc = pl.DataFrame(
        {
            "Author Keywords": [None, None],
            "Processed Keywords": ["delta; epsilon", "epsilon"],
        }
    )
    assert analyzer.extract_keyword_lists(df_proc) == [["delta", "epsilon"], ["epsilon"]]


def test_cooccurrence_counting_and_within_doc_dedup():
    # Doc 1: a, b (duplicate a within doc should only count once for freq and co-occ)
    # Doc 2: a, b
    # Doc 3: a, c
    df = pl.DataFrame(
        {
            "Author Keywords": [
                "alpha; beta; ALPHA",
                "alpha; beta",
                "alpha; gamma",
            ]
        }
    )
    analyzer = CoWordAnalyzer(min_freq=1, min_cooccurrence=1)
    result = analyzer.analyze(df)

    assert isinstance(result, CoWordResult)
    freq_map = dict(zip(result.nodes_df["keyword"], result.nodes_df["frequency"]))
    assert freq_map == {"alpha": 3, "beta": 2, "gamma": 1}

    edge_map = {
        (row["source"], row["target"]): row["co_occurrence"]
        for _, row in result.edges_df.iterrows()
    }
    assert edge_map == {("alpha", "beta"): 2, ("alpha", "gamma"): 1}


@pytest.mark.parametrize(
    "norm_name,expected_func",
    [
        ("association_strength", lambda c_i, c_j, c_ij: c_ij / (c_i * c_j)),
        ("salton_cosine", lambda c_i, c_j, c_ij: c_ij / math.sqrt(c_i * c_j)),
        ("jaccard", lambda c_i, c_j, c_ij: c_ij / (c_i + c_j - c_ij)),
        ("equivalence_index", lambda c_i, c_j, c_ij: (c_ij ** 2) / (c_i * c_j)),
    ],
)
def test_all_four_normalizations_hand_calculated(norm_name, expected_func):
    # alpha: 3 docs, beta: 2 docs, co-occurrence(alpha, beta): 2
    df = pl.DataFrame(
        {
            "Author Keywords": [
                "alpha; beta",
                "alpha; beta",
                "alpha; gamma",
            ]
        }
    )
    analyzer = CoWordAnalyzer(min_freq=2, normalization=norm_name)
    result = analyzer.analyze(df)

    assert len(result.edges_df) == 1
    row = result.edges_df.iloc[0]
    assert row["source"] == "alpha"
    assert row["target"] == "beta"
    assert row["co_occurrence"] == 2

    c_i, c_j, c_ij = 3, 2, 2
    assert row["association_strength"] == pytest.approx(c_ij / (c_i * c_j))
    assert row["salton_cosine"] == pytest.approx(c_ij / math.sqrt(c_i * c_j))
    assert row["jaccard"] == pytest.approx(c_ij / (c_i + c_j - c_ij))
    assert row["equivalence_index"] == pytest.approx((c_ij ** 2) / (c_i * c_j))
    assert row["weight"] == pytest.approx(expected_func(c_i, c_j, c_ij))


def test_clustering_callon_metrics_and_quadrants():
    # Two strong communities with a weak bridge so Louvain finds >= 2 clusters:
    # Cluster A: a1, a2, a3 (co-occur 4 times together)
    # Cluster B: b1, b2, b3 (co-occur 3 times together)
    # Bridge: a1, b1 co-occur once
    docs = (
        ["a1; a2; a3"] * 4
        + ["b1; b2; b3"] * 3
        + ["a1; b1"]
    )
    df = pl.DataFrame({"Author Keywords": docs})

    analyzer = CoWordAnalyzer(min_freq=2, normalization="association_strength")
    result = analyzer.analyze(df)

    assert list(result.nodes_df.columns) == NODES_COLUMNS
    assert list(result.edges_df.columns) == EDGES_COLUMNS
    assert list(result.themes_df.columns) == THEMES_COLUMNS

    assert result.summary["num_keywords"] == 6
    assert result.summary["num_themes"] >= 2
    assert set(result.themes_df["quadrant"]).issubset(
        {"Motor", "Niche", "Basic", "Emerging/Declining"}
    )

    # Verify graph node and edge attributes
    assert isinstance(result.graph, nx.Graph)
    for _, node_data in result.graph.nodes(data=True):
        assert {"frequency", "cluster", "theme_name"}.issubset(node_data.keys())
    for _, _, edge_data in result.graph.edges(data=True):
        assert {"weight", "co_occurrence"}.issubset(edge_data.keys())

    # Verify Callon centrality and density formulas directly from graph & node clusters
    node_to_cluster = {n: d["cluster"] for n, d in result.graph.nodes(data=True)}
    for _, theme_row in result.themes_df.iterrows():
        cid = theme_row["cluster"]
        n_k = theme_row["size"]
        ext_w = 0.0
        int_w = 0.0
        for u, v, d in result.graph.edges(data=True):
            cu, cv = node_to_cluster[u], node_to_cluster[v]
            if cu == cid and cv == cid:
                int_w += d["weight"]
            elif cu == cid or cv == cid:
                ext_w += d["weight"]
        assert theme_row["centrality"] == pytest.approx(10.0 * ext_w)
        assert theme_row["density"] == pytest.approx(100.0 * int_w / n_k)


def test_edge_cases_empty_missing_and_filtered():
    analyzer = CoWordAnalyzer(min_freq=2)

    # Empty DataFrame
    res_empty = analyzer.analyze(pl.DataFrame())
    assert res_empty.nodes_df.empty
    assert list(res_empty.nodes_df.columns) == NODES_COLUMNS
    assert res_empty.edges_df.empty
    assert list(res_empty.edges_df.columns) == EDGES_COLUMNS
    assert res_empty.themes_df.empty
    assert list(res_empty.themes_df.columns) == THEMES_COLUMNS
    assert res_empty.graph.number_of_nodes() == 0

    # Missing column
    res_missing = analyzer.analyze(pl.DataFrame({"Title": ["Paper 1", "Paper 2"]}))
    assert res_missing.nodes_df.empty
    assert res_missing.edges_df.empty
    assert res_missing.themes_df.empty
    assert res_missing.graph.number_of_nodes() == 0

    # min_freq filters out all keywords
    df_low = pl.DataFrame({"Author Keywords": ["k1; k2", "k3; k4"]})
    res_filtered = CoWordAnalyzer(min_freq=5).analyze(df_low)
    assert res_filtered.nodes_df.empty
    assert res_filtered.edges_df.empty
    assert res_filtered.themes_df.empty
    assert res_filtered.summary["num_documents"] == 2
    assert res_filtered.summary["num_keywords"] == 0

    # min_cooccurrence filters out all edges while preserving nodes
    df_no_edges = pl.DataFrame(
        {"Author Keywords": ["k1; k2", "k1; k3", "k2; k4", "k3; k4"]}
    )
    res_no_edges = CoWordAnalyzer(min_freq=2, min_cooccurrence=3).analyze(df_no_edges)
    assert len(res_no_edges.nodes_df) == 4
    assert res_no_edges.edges_df.empty
    assert list(res_no_edges.edges_df.columns) == EDGES_COLUMNS
    assert len(res_no_edges.themes_df) == 4
