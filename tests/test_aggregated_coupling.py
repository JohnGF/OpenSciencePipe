import math

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.core.aggregated_coupling import (
    AggregatedCouplingAnalyzer,
    AggregatedCouplingResult,
    plot_aggregated_coupling_network,
)
from src.core.exporters.aggregated_coupling_exporter import (
    escape_latex,
    export_aggregated_coupling_table,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Title": "Paper 1",
                "Authors": "Alice Smith; Bob Jones",
                "Source Title": "Journal A",
                "Affiliations": "MIT, USA; Oxford, UK",
                "References": "Ref1; Ref2; Ref3",
            },
            {
                "Title": "Paper 2",
                "Authors": "Alice Smith; Carol Lee",
                "Source Title": "Journal A",
                "Affiliations": "MIT, USA; CNRS, France",
                "References": "Ref3; Ref4",
            },
            {
                "Title": "Paper 3",
                "Authors": "Dave Kim",
                "Source Title": "Journal B",
                "Affiliations": "ETH Zurich, Switzerland",
                "References": "Ref2; Ref3; Ref5",
            },
            {
                "Title": "Paper 4",
                "Authors": "Eve Chen",
                "Source Title": "Journal C",
                "Affiliations": "Tsinghua Univ, China",
                "References": "Ref6; Ref7",
            },
        ]
    )


def test_source_coupling_and_all_four_normalizations():
    df = _sample_df()
    # Journal A has refs: {ref1, ref2, ref3, ref4} -> |R_A| = 4, papers = 2
    # Journal B has refs: {ref2, ref3, ref5}       -> |R_B| = 3, papers = 1
    # Journal C has refs: {ref6, ref7}             -> |R_C| = 2, papers = 1
    # Shared(A, B) = {ref2, ref3} -> 2
    # Union(A, B) = 4 + 3 - 2 = 5
    expected_salton = 2.0 / math.sqrt(4 * 3)
    expected_jaccard = 2.0 / 5.0
    expected_assoc = 2.0 / (4 * 3)
    expected_raw = 2.0

    for norm, expected_weight in [
        ("salton_cosine", expected_salton),
        ("jaccard", expected_jaccard),
        ("association_strength", expected_assoc),
        ("raw", expected_raw),
    ]:
        analyzer = AggregatedCouplingAnalyzer(
            entity_type="source",
            min_papers=1,
            min_shared_refs=1,
            normalization=norm,
        )
        res = analyzer.analyze(df)
        assert isinstance(res, AggregatedCouplingResult)
        assert res.entity_type == "source"
        assert len(res.nodes_df) == 3
        assert len(res.edges_df) == 1

        edge = res.edges_df.iloc[0]
        assert {edge["source"], edge["target"]} == {"Journal A", "Journal B"}
        assert edge["shared_references"] == 2
        assert edge["salton_cosine"] == pytest.approx(expected_salton)
        assert edge["jaccard"] == pytest.approx(expected_jaccard)
        assert edge["association_strength"] == pytest.approx(expected_assoc)
        assert edge["weight"] == pytest.approx(expected_weight)


def test_source_fallback_columns():
    df = pd.DataFrame(
        [
            {"Journal": "Venue X", "References": "R1; R2"},
            {"Venue": "Venue Y", "References": "R2\nR3"},
            {"Source": "Venue Z", "References": "R1|R3"},
        ]
    )
    res = AggregatedCouplingAnalyzer(entity_type="source").analyze(df)
    assert set(res.nodes_df["entity"]) == {"Venue X", "Venue Y", "Venue Z"}
    assert len(res.edges_df) == 3


def test_author_coupling():
    df = _sample_df()
    res = AggregatedCouplingAnalyzer(entity_type="author", min_papers=1, min_shared_refs=1).analyze(df)
    entities = set(res.nodes_df["entity"])
    assert {"Alice Smith", "Bob Jones", "Carol Lee", "Dave Kim", "Eve Chen"} == entities

    alice_row = res.nodes_df[res.nodes_df["entity"] == "Alice Smith"].iloc[0]
    assert alice_row["papers"] == 2
    assert alice_row["unique_references"] == 4

    # Dave Kim (refs: ref2, ref3, ref5) couples with Alice Smith (ref1..4) via ref2, ref3 -> 2
    pair = res.edges_df[
        ((res.edges_df["source"] == "Alice Smith") & (res.edges_df["target"] == "Dave Kim"))
        | ((res.edges_df["source"] == "Dave Kim") & (res.edges_df["target"] == "Alice Smith"))
    ]
    assert len(pair) == 1
    assert pair.iloc[0]["shared_references"] == 2


def test_country_coupling_affiliations_and_countries_column():
    df_affil = _sample_df()
    res_affil = AggregatedCouplingAnalyzer(entity_type="country").analyze(df_affil)
    assert {"United States", "United Kingdom", "France", "Switzerland", "China"}.issubset(
        set(res_affil.nodes_df["entity"])
    )

    df_countries = pd.DataFrame(
        [
            {"Countries": "Portugal; Spain", "References": "R1; R2"},
            {"Countries": "Brazil", "References": "R2; R3"},
        ]
    )
    res_countries = AggregatedCouplingAnalyzer(entity_type="country").analyze(df_countries)
    assert set(res_countries.nodes_df["entity"]) == {"Portugal", "Spain", "Brazil"}
    assert len(res_countries.edges_df) == 3


def test_louvain_clustering_two_communities():
    df = pd.DataFrame(
        [
            {"Source Title": "S1", "References": "A1; A2; A3"},
            {"Source Title": "S2", "References": "A1; A2; A3"},
            {"Source Title": "S3", "References": "A1; A2; A3"},
            {"Source Title": "T1", "References": "B1; B2; B3"},
            {"Source Title": "T2", "References": "B1; B2; B3"},
            {"Source Title": "T3", "References": "B1; B2; B3"},
        ]
    )
    res = AggregatedCouplingAnalyzer(entity_type="source").analyze(df)
    assert len(res.clusters_df) == 2
    assert res.summary["num_clusters"] == 2

    cluster_s = set(res.nodes_df[res.nodes_df["entity"].isin(["S1", "S2", "S3"])]["cluster"])
    cluster_t = set(res.nodes_df[res.nodes_df["entity"].isin(["T1", "T2", "T3"])]["cluster"])
    assert len(cluster_s) == 1
    assert len(cluster_t) == 1
    assert cluster_s != cluster_t
    assert res.clusters_df["size"].sum() == 6
    assert res.clusters_df["total_papers"].sum() == 6


def test_plotting_creates_pdf_and_png(tmp_path):
    df = _sample_df()
    res = AggregatedCouplingAnalyzer(entity_type="source").analyze(df)
    pdf_path = tmp_path / "figures" / "agg_coupling.pdf"
    fig = plot_aggregated_coupling_network(res, save_path=str(pdf_path), top_n=10)
    assert fig is not None
    assert pdf_path.exists()
    assert pdf_path.with_suffix(".png").exists()

    empty_res = AggregatedCouplingAnalyzer(entity_type="source").analyze(pd.DataFrame())
    assert plot_aggregated_coupling_network(empty_res) is None


def test_latex_export_and_escaping(tmp_path):
    nodes_df = pd.DataFrame(
        [
            {
                "entity": "Journal of AI & ML_2025 %1",
                "papers": 5,
                "unique_references": 42,
                "cluster": 0,
                "degree": 2,
                "weighted_degree": 1.25,
                "betweenness": 0.5,
            }
        ]
    )
    out_path = export_aggregated_coupling_table(str(tmp_path), nodes_df=nodes_df, entity_type="source")
    assert out_path.replace("\\", "/").endswith("tables/tab_aggregated_coupling.tex")
    with open(out_path, "r", encoding="utf-8") as f:
        tex = f.read()

    assert r"\begin{table}[htbp]" in tex
    assert r"\label{tab:aggregated_coupling}" in tex
    assert r"Journal of AI \& ML\_2025 \%1" in tex
    assert "5 & 42 & 0 & 1.250" in tex
    assert escape_latex("a_b&c%d$e#f{g}") == r"a\_b\&c\%d\$e\#f\{g\}"

    empty_out = export_aggregated_coupling_table(str(tmp_path / "empty_out"), nodes_df=pd.DataFrame())
    assert empty_out == ""


def test_invalid_and_edge_cases():
    with pytest.raises(ValueError):
        AggregatedCouplingAnalyzer(entity_type="institution")

    with pytest.raises(ValueError):
        AggregatedCouplingAnalyzer(normalization="cosine_sim")

    analyzer = AggregatedCouplingAnalyzer(entity_type="source", min_papers=2, min_shared_refs=2)

    # Empty DataFrame
    res_empty = analyzer.analyze(pd.DataFrame())
    assert res_empty.nodes_df.empty
    assert res_empty.edges_df.empty
    assert res_empty.clusters_df.empty
    assert res_empty.summary["num_entities"] == 0

    # Missing References column
    res_no_refs = analyzer.analyze(pd.DataFrame([{"Source Title": "J1"}]))
    assert res_no_refs.nodes_df.empty
    assert res_no_refs.summary["num_documents"] == 1
    assert res_no_refs.summary["num_documents_with_refs"] == 0

    # Filtered out by min_papers=2
    res_filtered = analyzer.analyze(_sample_df())
    assert list(res_filtered.nodes_df["entity"]) == ["Journal A"]
    assert res_filtered.edges_df.empty
