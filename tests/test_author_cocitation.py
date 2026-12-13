import math
import os

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.core.author_cocitation import (
    AuthorCoCitationAnalyzer,
    AuthorCoCitationResult,
    CLUSTERS_COLUMNS,
    EDGES_COLUMNS,
    NODES_COLUMNS,
    plot_author_cocitation_network,
)
from src.core.exporters.author_cocitation_exporter import (
    escape_latex,
    export_author_cocitation_table,
)


def test_invalid_normalization_raises():
    with pytest.raises(ValueError, match="Unknown normalization"):
        AuthorCoCitationAnalyzer(normalization="cosine_sim")


def test_extract_cited_author_styles():
    analyzer = AuthorCoCitationAnalyzer()

    assert analyzer.extract_cited_author("Smith, J. (2020). A study on AI. Nature.") == "Smith J"
    assert analyzer.extract_cited_author("Smith J, 2020, Nature, V1, P10") == "Smith J"
    assert analyzer.extract_cited_author("Smith J., 2020, Scientometrics") == "Smith J"
    assert analyzer.extract_cited_author("Smith, John (2020). Deep Learning.") == "Smith John"
    assert analyzer.extract_cited_author("Smith et al. (2020). Survey.") == "Smith"
    assert analyzer.extract_cited_author("Smith, J., & Doe, A. (2020). Title.") == "Smith J"
    assert analyzer.extract_cited_author("[1] Waltman, L. (2010). Clustering.") == "Waltman L"

    # Bare IDs / URIs cannot yield an author without ref_author_map
    assert analyzer.extract_cited_author("https://openalex.org/W2134567890") is None
    assert analyzer.extract_cited_author("10.1016/j.joi.2017.08.007") is None
    assert analyzer.extract_cited_author("https://doi.org/10.1016/j.joi.2017.08.007") is None
    assert analyzer.extract_cited_author("") is None
    assert analyzer.extract_cited_author(None) is None


def test_per_document_deduplication_and_ref_author_map():
    df = pd.DataFrame(
        [
            {
                "DOI": "10.1/doc1",
                "References": (
                    "Smith, J. (2019). Paper A.; "
                    "Smith, J. (2020). Paper B.; "
                    "https://openalex.org/W111"
                ),
            },
            {
                "DOI": "10.1/doc2",
                "References": (
                    "Smith J, 2020, Journal; "
                    "https://openalex.org/W111; "
                    "https://openalex.org/W999"
                ),
            },
        ]
    )
    ref_map = {
        "https://openalex.org/W111": "Doe A",
    }
    analyzer = AuthorCoCitationAnalyzer(min_citations=2, min_co_citations=1)
    result = analyzer.analyze(df, ref_author_map=ref_map)

    assert isinstance(result, AuthorCoCitationResult)
    # Smith J cited in doc1 (twice -> deduplicated to 1) and doc2 (1) => 2 total
    # Doe A mapped from W111 in doc1 and doc2 => 2 total
    # W999 unmapped => ignored
    counts = dict(zip(result.nodes_df["author"], result.nodes_df["citations"]))
    assert counts == {"Doe A": 2, "Smith J": 2}
    assert len(result.edges_df) == 1
    assert int(result.edges_df.iloc[0]["co_citations"]) == 2


@pytest.mark.parametrize(
    "norm,expected_weight",
    [
        ("salton_cosine", 2.0 / math.sqrt(3 * 2)),
        ("jaccard", 2.0 / (3 + 2 - 2)),
        ("association_strength", 2.0 / (3 * 2)),
        ("raw", 2.0),
    ],
)
def test_normalization_formulas(norm, expected_weight):
    # Author A cited in doc1, doc2, doc3 (c_A = 3)
    # Author B cited in doc1, doc2 (c_B = 2)
    # Co-cited in doc1, doc2 (c_AB = 2)
    df = pd.DataFrame(
        [
            {"DOI": "d1", "References": "Alpha, A. (2020); Beta, B. (2020)"},
            {"DOI": "d2", "References": "Alpha, A. (2021); Beta, B. (2021)"},
            {"DOI": "d3", "References": "Alpha, A. (2022)"},
        ]
    )
    analyzer = AuthorCoCitationAnalyzer(
        min_citations=2, min_co_citations=1, normalization=norm
    )
    result = analyzer.analyze(df)

    assert list(result.nodes_df.columns) == NODES_COLUMNS
    assert list(result.edges_df.columns) == EDGES_COLUMNS
    assert list(result.clusters_df.columns) == CLUSTERS_COLUMNS

    edge = result.edges_df.iloc[0]
    assert edge["co_citations"] == 2
    assert edge["weight"] == pytest.approx(expected_weight)
    assert edge["salton_cosine"] == pytest.approx(2.0 / math.sqrt(6))
    assert edge["jaccard"] == pytest.approx(2.0 / 3.0)
    assert edge["association_strength"] == pytest.approx(2.0 / 6.0)


def test_clustering_and_preextracted_input():
    # Two clear clusters: (A, B) and (C, D)
    rows = [
        {"source": "p1", "cited_author": "Author A"},
        {"source": "p1", "cited_author": "Author B"},
        {"source": "p2", "cited_author": "Author A"},
        {"source": "p2", "cited_author": "Author B"},
        {"source": "p3", "cited_author": "Author A"},
        {"source": "p4", "cited_author": "Author C"},
        {"source": "p4", "cited_author": "Author D"},
        {"source": "p5", "cited_author": "Author C"},
        {"source": "p5", "cited_author": "Author D"},
    ]
    df = pd.DataFrame(rows)
    analyzer = AuthorCoCitationAnalyzer(min_citations=2, min_co_citations=1)
    result = analyzer.analyze(df)

    assert len(result.nodes_df) == 4
    assert len(result.edges_df) == 2
    assert len(result.clusters_df) == 2
    assert result.summary["num_clusters"] == 2

    cluster_map = dict(zip(result.nodes_df["author"], result.nodes_df["cluster"]))
    assert cluster_map["Author A"] == cluster_map["Author B"]
    assert cluster_map["Author C"] == cluster_map["Author D"]
    assert cluster_map["Author A"] != cluster_map["Author C"]

    # Cluster 0 has Author A (3) + Author B (2) = 5 total citations, label = Author A
    assert result.clusters_df.iloc[0]["label"] == "Author A"
    assert result.clusters_df.iloc[0]["total_citations"] == 5


def test_empty_and_insufficient_data():
    analyzer = AuthorCoCitationAnalyzer(min_citations=5)
    empty_res = analyzer.analyze(pd.DataFrame())
    assert empty_res.nodes_df.empty
    assert empty_res.edges_df.empty
    assert empty_res.clusters_df.empty
    assert empty_res.graph.number_of_nodes() == 0

    small_df = pd.DataFrame([{"DOI": "d1", "References": "Smith, J. (2020)"}])
    insuff_res = analyzer.analyze(small_df)
    assert insuff_res.nodes_df.empty
    assert insuff_res.summary["num_authors"] == 0


def test_plot_author_cocitation_network(tmp_path):
    df = pd.DataFrame(
        [
            {"DOI": "d1", "References": "Alpha, A. (2020); Beta, B. (2020); Gamma, G. (2020)"},
            {"DOI": "d2", "References": "Alpha, A. (2021); Beta, B. (2021)"},
            {"DOI": "d3", "References": "Beta, B. (2022); Gamma, G. (2022)"},
        ]
    )
    analyzer = AuthorCoCitationAnalyzer(min_citations=2, min_co_citations=1)
    result = analyzer.analyze(df)

    pdf_path = str(tmp_path / "figures" / "Figure_author_cocit.pdf")
    fig = plot_author_cocitation_network(result, save_path=pdf_path, top_n=10)
    assert fig is not None
    assert os.path.exists(pdf_path)
    assert os.path.exists(pdf_path.replace(".pdf", ".png"))

    empty_res = analyzer.analyze(pd.DataFrame())
    empty_path = str(tmp_path / "empty.pdf")
    assert plot_author_cocitation_network(empty_res, save_path=empty_path) is None
    assert not os.path.exists(empty_path)


def test_export_author_cocitation_table(tmp_path):
    nodes_df = pd.DataFrame(
        [
            {
                "author": "O'Connor_100% & Co",
                "citations": 12,
                "cluster": 0,
                "degree": 3,
                "weighted_degree": 1.75,
                "betweenness": 0.25,
            }
        ]
    )
    clusters_df = pd.DataFrame(
        [
            {
                "cluster": 0,
                "label": "O'Connor_100% & Co",
                "size": 1,
                "total_citations": 12,
                "top_authors": "O'Connor_100% & Co",
            }
        ]
    )

    assert escape_latex("a_b & 10%") == r"a\_b \& 10\%"

    out_path = export_author_cocitation_table(
        str(tmp_path), nodes_df=nodes_df, clusters_df=clusters_df
    )
    assert out_path == str(tmp_path / "tables" / "tab_author_cocitation.tex")
    assert os.path.exists(out_path)

    content = open(out_path, encoding="utf-8").read()
    assert r"\begin{table}[htbp]" in content
    assert r"O'Connor\_100\% \& Co" in content
    assert r"\label{tab:author_cocitation}" in content
    assert r"\label{tab:author_cocitation_clusters}" in content

    empty_out = export_author_cocitation_table(str(tmp_path / "empty_out"))
    assert empty_out == ""
