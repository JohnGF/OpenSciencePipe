import math
import os

import matplotlib

matplotlib.use("Agg")

import networkx as nx
import pandas as pd
import pytest

from src.core.scientometrics import (
    BradfordAnalyzer,
    BradfordResult,
    LotkaAnalyzer,
    LotkaResult,
    SourceCoCitationAnalyzer,
    SourceCoCitationResult,
    plot_bradford_law,
    plot_lotka_law,
    plot_source_cocitation_network,
    split_authors,
)
from src.core.exporters.scientometrics_exporter import (
    escape_latex,
    export_author_impact_table,
    export_bradford_table,
)


# ----------------------------------------------------------------------
# Bradford's Law
# ----------------------------------------------------------------------


def test_bradford_zones_and_multiplier_hand_calculated():
    # 7 sources, total 34 articles; targets at 34/3 and 68/3
    counts = {"A": 10, "B": 8, "C": 6, "D": 4, "E": 3, "F": 2, "G": 1}
    df = pd.DataFrame(
        {
            "Source Title": [
                s
                for s, n in counts.items()
                for _ in range(n)
            ]
        }
    )
    result = BradfordAnalyzer().analyze(df)

    assert isinstance(result, BradfordResult)
    assert list(result.sources_df.columns) == [
        "source",
        "articles",
        "cum_articles",
        "rank",
        "zone",
    ]
    assert list(result.zones_df.columns) == [
        "zone",
        "label",
        "n_sources",
        "n_articles",
        "pct_sources",
        "pct_articles",
    ]

    # Sorted descending with cumulative counts
    assert result.sources_df["source"].tolist() == ["A", "B", "C", "D", "E", "F", "G"]
    assert result.sources_df["articles"].tolist() == [10, 8, 6, 4, 3, 2, 1]
    assert result.sources_df["cum_articles"].tolist() == [10, 18, 24, 28, 31, 33, 34]
    assert result.sources_df["rank"].tolist() == [1, 2, 3, 4, 5, 6, 7]

    # Zone partition: cum targets 11.33 / 22.67
    # A(10) z1, B(18) z1, C(24) z2, D..G z3
    assert result.sources_df["zone"].tolist() == [1, 1, 2, 3, 3, 3, 3]

    zones = result.zones_df.set_index("zone")
    assert zones.loc[1, "label"] == "Zone 1: Core"
    assert zones.loc[2, "label"] == "Zone 2: Moderate"
    assert zones.loc[3, "label"] == "Zone 3: Peripheral"
    assert zones.loc[1, "n_sources"] == 2
    assert zones.loc[1, "n_articles"] == 18
    assert zones.loc[2, "n_sources"] == 1
    assert zones.loc[2, "n_articles"] == 6
    assert zones.loc[3, "n_sources"] == 4
    assert zones.loc[3, "n_articles"] == 10
    assert zones.loc[1, "pct_sources"] == pytest.approx(100.0 * 2 / 7)
    assert zones.loc[3, "pct_articles"] == pytest.approx(100.0 * 10 / 34)

    # k = sqrt((n2/n1) * (n3/n2)) = sqrt((1/2) * (4/1)) = sqrt(2)
    assert result.bradford_multiplier == pytest.approx(math.sqrt(2.0))
    assert result.summary["num_sources"] == 7
    assert result.summary["num_articles"] == 34
    assert result.summary["bradford_multiplier"] == pytest.approx(math.sqrt(2.0))


def test_bradford_source_col_fallbacks():
    df = pd.DataFrame({"Journal": ["X", "X", "Y"]})
    result = BradfordAnalyzer().analyze(df, source_col="Source Title")
    assert result.summary["source_col"] == "Journal"
    assert result.sources_df["source"].tolist() == ["X", "Y"]

    df2 = pd.DataFrame({"Venue": ["P", "Q", "Q", "Q"]})
    result2 = BradfordAnalyzer().analyze(df2)
    assert result2.summary["source_col"] == "Venue"
    assert result2.sources_df.iloc[0]["source"] == "Q"

    df3 = pd.DataFrame({"Source": ["S1", "S1", "S1"]})
    result3 = BradfordAnalyzer().analyze(df3)
    assert result3.summary["source_col"] == "Source"
    # Single source: all articles in zone 1, multiplier 0.0 (zones 2/3 empty)
    assert result3.sources_df["zone"].tolist() == [1]
    assert result3.bradford_multiplier == 0.0


def test_bradford_empty_inputs():
    analyzer = BradfordAnalyzer()
    for empty in (pd.DataFrame(), pd.DataFrame({"Title": ["t1"]}), None):
        result = analyzer.analyze(empty)
        assert result.sources_df.empty
        assert result.zones_df.empty
        assert result.bradford_multiplier == 0.0
        assert result.summary["num_sources"] == 0


def test_plot_bradford_law_saves_pdf_and_png(tmp_path):
    counts = {"A": 10, "B": 8, "C": 6, "D": 4, "E": 3, "F": 2, "G": 1}
    df = pd.DataFrame({"Source Title": [s for s, n in counts.items() for _ in range(n)]})
    result = BradfordAnalyzer().analyze(df)
    save_path = str(tmp_path / "bradford.pdf")
    fig = plot_bradford_law(result, save_path=save_path)
    assert fig is not None
    assert os.path.exists(str(tmp_path / "bradford.pdf"))
    assert os.path.exists(str(tmp_path / "bradford.png"))

    empty = BradfordAnalyzer().analyze(pd.DataFrame())
    assert plot_bradford_law(empty, save_path=str(tmp_path / "empty.pdf")) is None


# ----------------------------------------------------------------------
# Lotka's Law & Author Impact Metrics
# ----------------------------------------------------------------------


def test_split_authors_styles():
    assert split_authors("Smith J; Doe A") == ["Smith J", "Doe A"]
    assert split_authors("Smith, J.") == ["Smith, J."]
    assert split_authors("Smith, J., Doe, A.") == ["Smith, J.", "Doe, A."]
    assert split_authors("John Smith, Jane Doe") == ["John Smith", "Jane Doe"]
    assert split_authors("Solo Author") == ["Solo Author"]
    assert split_authors("") == []
    assert split_authors(None) == []
    assert split_authors(float("nan")) == []


def _metrics_df():
    return pd.DataFrame(
        [
            {"Authors": "Alice; Bob", "Year": 2020, "Cite Count": 10},
            {"Authors": "Alice; Carol", "Year": 2021, "Cite Count": 6},
            {"Authors": "Alice", "Year": 2022, "Cite Count": 4},
            {"Authors": "Bob", "Year": 2023, "Cite Count": 1},
            {"Authors": "Carol; Dave; Bob", "Year": 2023, "Cite Count": 8},
        ]
    )


def test_author_impact_metrics_hand_calculated():
    result = LotkaAnalyzer().analyze(_metrics_df())
    assert isinstance(result, LotkaResult)
    assert list(result.author_metrics_df.columns) == [
        "author",
        "papers",
        "total_citations",
        "h_index",
        "g_index",
        "m_index",
        "dominance_factor",
        "first_year",
        "last_year",
    ]
    metrics = result.author_metrics_df.set_index("author")

    # max_year = 2023
    # Alice: cites [10, 6, 4] -> h = 3, g = 3, m = 3 / (2023-2020+1) = 0.75
    assert metrics.loc["Alice", "papers"] == 3
    assert metrics.loc["Alice", "total_citations"] == 20
    assert metrics.loc["Alice", "h_index"] == 3
    assert metrics.loc["Alice", "g_index"] == 3
    assert metrics.loc["Alice", "m_index"] == pytest.approx(0.75)
    assert metrics.loc["Alice", "dominance_factor"] == pytest.approx(1.0)
    assert metrics.loc["Alice", "first_year"] == 2020
    assert metrics.loc["Alice", "last_year"] == 2022

    # Bob: cites [10, 8, 1] -> h = 2, g = 3 (10+8+1 = 19 >= 9), m = 2/4 = 0.5
    assert metrics.loc["Bob", "papers"] == 3
    assert metrics.loc["Bob", "total_citations"] == 19
    assert metrics.loc["Bob", "h_index"] == 2
    assert metrics.loc["Bob", "g_index"] == 3
    assert metrics.loc["Bob", "m_index"] == pytest.approx(0.5)
    assert metrics.loc["Bob", "dominance_factor"] == pytest.approx(0.0)

    # Carol: cites [8, 6] -> h = 2, g = 2, m = 2 / (2023-2021+1) = 2/3
    assert metrics.loc["Carol", "papers"] == 2
    assert metrics.loc["Carol", "h_index"] == 2
    assert metrics.loc["Carol", "g_index"] == 2
    assert metrics.loc["Carol", "m_index"] == pytest.approx(2.0 / 3.0)
    # Carol is first author in "Carol; Dave; Bob" -> 1 of 2 multi-authored papers
    assert metrics.loc["Carol", "dominance_factor"] == pytest.approx(0.5)

    # Dave: single paper, cites [8] -> h = 1, g = 1, m = 1/1 = 1.0
    assert metrics.loc["Dave", "papers"] == 1
    assert metrics.loc["Dave", "h_index"] == 1
    assert metrics.loc["Dave", "g_index"] == 1
    assert metrics.loc["Dave", "m_index"] == pytest.approx(1.0)
    assert metrics.loc["Dave", "dominance_factor"] == pytest.approx(0.0)


def test_lotka_power_law_fit_and_ks_hand_calculated():
    # Distribution: 7 authors with 1 paper, 2 authors with 2 papers (total 9).
    # Exact power law y = 7 / x^beta with two points -> beta = ln(7/2)/ln(2)
    df = pd.DataFrame(
        [
            {"Authors": "A1; B1", "Year": 2020, "Cite Count": 5},
            {"Authors": "A2; B1", "Year": 2020, "Cite Count": 4},
            {"Authors": "A3", "Year": 2021, "Cite Count": 3},
            {"Authors": "A4", "Year": 2021, "Cite Count": 2},
            {"Authors": "A5; C1", "Year": 2022, "Cite Count": 7},
            {"Authors": "A6; C1", "Year": 2022, "Cite Count": 1},
            {"Authors": "A7", "Year": 2023, "Cite Count": 6},
        ]
    )
    result = LotkaAnalyzer().analyze(df)

    assert list(result.distribution_df.columns) == [
        "n_papers",
        "n_authors",
        "observed_prop",
        "theoretical_prop",
    ]
    assert result.distribution_df["n_papers"].tolist() == [1, 2]
    assert result.distribution_df["n_authors"].tolist() == [7, 2]
    assert result.distribution_df["observed_prop"].tolist() == pytest.approx(
        [7.0 / 9.0, 2.0 / 9.0]
    )

    expected_beta = math.log(7.0 / 2.0) / math.log(2.0)
    assert result.beta == pytest.approx(expected_beta, abs=1e-6)
    assert result.c_constant == pytest.approx(7.0, abs=1e-6)
    # Theoretical distribution reproduces the observed one (exact power law)
    assert result.distribution_df["theoretical_prop"].tolist() == pytest.approx(
        [7.0 / 9.0, 2.0 / 9.0]
    )
    assert 0.0 <= result.ks_statistic <= 1.0
    assert 0.0 <= result.ks_pvalue <= 1.0
    assert result.summary["num_authors"] == 9
    assert result.summary["num_papers"] == 7


def test_lotka_empty_inputs():
    analyzer = LotkaAnalyzer()
    for empty in (pd.DataFrame(), pd.DataFrame({"Title": ["t1"]}), None):
        result = analyzer.analyze(empty)
        assert result.distribution_df.empty
        assert result.author_metrics_df.empty
        assert result.beta == 0.0
        assert result.ks_pvalue == 1.0
        assert result.summary["num_authors"] == 0


def test_plot_lotka_law_saves_pdf_and_png(tmp_path):
    result = LotkaAnalyzer().analyze(_metrics_df())
    save_path = str(tmp_path / "lotka.pdf")
    fig = plot_lotka_law(result, save_path=save_path)
    assert fig is not None
    assert os.path.exists(str(tmp_path / "lotka.pdf"))
    assert os.path.exists(str(tmp_path / "lotka.png"))

    empty = LotkaAnalyzer().analyze(pd.DataFrame())
    assert plot_lotka_law(empty, save_path=str(tmp_path / "empty.pdf")) is None


# ----------------------------------------------------------------------
# Source Co-Citation
# ----------------------------------------------------------------------


def test_extract_cited_source_styles():
    analyzer = SourceCoCitationAnalyzer()
    assert analyzer.extract_cited_source("Smith J, 2020, Nature, V12, P34") == "Nature"
    assert analyzer.extract_cited_source("Waltman L, 2010, Scientometrics, V83, P607") == "Scientometrics"
    assert (
        analyzer.extract_cited_source(
            "Smith, J. (2020). Deep learning review. Nature Machine Intelligence, 3, 12"
        )
        == "Nature Machine Intelligence"
    )
    assert analyzer.extract_cited_source("[3] Doe A (2019) Survey. Cell, 179, 1") == "Cell"
    assert analyzer.extract_cited_source("10.1016/j.joi.2017.08.007") is None
    assert analyzer.extract_cited_source("https://openalex.org/W2134567890") is None
    assert analyzer.extract_cited_source("") is None
    assert analyzer.extract_cited_source(None) is None


def test_invalid_normalization_raises():
    with pytest.raises(ValueError, match="Unknown normalization"):
        SourceCoCitationAnalyzer(normalization="cosine_sim")


def _cocitation_df():
    return pd.DataFrame(
        [
            {
                "DOI": "d1",
                "References": (
                    "Smith J, 2020, Nature, V1, P1; "
                    "Doe A, 2021, Science, V2, P2"
                ),
            },
            {
                "DOI": "d2",
                "References": (
                    "Smith, J. (2019). Title here. Nature, 12, 34; "
                    "Roe R, 2022, Cell, V3"
                ),
            },
            {
                "DOI": "d3",
                "References": (
                    "Smith J, 2018, Nature, V5; "
                    "Doe A, 2021, Science, V2, P2; "
                    "https://doi.org/10.1/x"
                ),
            },
        ]
    )


def test_source_cocitation_hand_calculated():
    analyzer = SourceCoCitationAnalyzer(min_citations=2, min_co_citations=1)
    result = analyzer.analyze(_cocitation_df())

    assert isinstance(result, SourceCoCitationResult)
    assert isinstance(result.graph, nx.Graph)
    # Nature cited in d1,d2,d3 (3); Science in d1,d3 (2); Cell in d2 only (1, filtered)
    counts = dict(zip(result.nodes_df["source"], result.nodes_df["citations"]))
    assert counts == {"Nature": 3, "Science": 2}

    assert len(result.edges_df) == 1
    edge = result.edges_df.iloc[0]
    assert {edge["source"], edge["target"]} == {"Nature", "Science"}
    assert edge["co_citations"] == 2
    assert edge["salton_cosine"] == pytest.approx(2.0 / math.sqrt(6))
    assert edge["jaccard"] == pytest.approx(2.0 / 3.0)
    assert edge["association_strength"] == pytest.approx(2.0 / 6.0)
    assert edge["weight"] == pytest.approx(2.0 / math.sqrt(6))  # default salton_cosine

    assert len(result.clusters_df) == 1
    assert result.clusters_df.iloc[0]["size"] == 2
    assert result.summary["num_sources"] == 2
    assert result.summary["num_edges"] == 1
    assert result.summary["num_documents"] == 3


@pytest.mark.parametrize(
    "norm,expected_weight",
    [
        ("salton_cosine", 2.0 / math.sqrt(3 * 2)),
        ("jaccard", 2.0 / (3 + 2 - 2)),
        ("association_strength", 2.0 / (3 * 2)),
        ("raw", 2.0),
    ],
)
def test_source_cocitation_normalizations(norm, expected_weight):
    analyzer = SourceCoCitationAnalyzer(
        min_citations=2, min_co_citations=1, normalization=norm
    )
    result = analyzer.analyze(_cocitation_df())
    assert result.edges_df.iloc[0]["weight"] == pytest.approx(expected_weight)


def test_source_cocitation_ref_source_map_and_dedup():
    df = _cocitation_df()
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [{"DOI": "d4", "References": "https://doi.org/10.1/x; https://doi.org/10.1/x"}]
            ),
        ],
        ignore_index=True,
    )
    ref_map = {"https://doi.org/10.1/x": "Nature"}
    analyzer = SourceCoCitationAnalyzer(min_citations=2, min_co_citations=1)
    result = analyzer.analyze(df, ref_source_map=ref_map)

    counts = dict(zip(result.nodes_df["source"], result.nodes_df["citations"]))
    # d4 cites the mapped DOI twice but deduplicated per document -> Nature = 4
    assert counts["Nature"] == 4
    assert counts["Science"] == 2
    assert result.summary["num_mapped_references"] >= 3


def test_source_cocitation_empty_inputs():
    analyzer = SourceCoCitationAnalyzer()
    for empty in (pd.DataFrame(), pd.DataFrame({"Title": ["t1"]}), None):
        result = analyzer.analyze(empty)
        assert result.nodes_df.empty
        assert result.edges_df.empty
        assert result.clusters_df.empty
        assert result.graph.number_of_nodes() == 0
        assert result.summary["num_sources"] == 0


def test_plot_source_cocitation_network_saves_pdf_and_png(tmp_path):
    result = SourceCoCitationAnalyzer().analyze(_cocitation_df())
    save_path = str(tmp_path / "src_cocit.pdf")
    fig = plot_source_cocitation_network(result, save_path=save_path, top_n=10)
    assert fig is not None
    assert os.path.exists(str(tmp_path / "src_cocit.pdf"))
    assert os.path.exists(str(tmp_path / "src_cocit.png"))

    empty = SourceCoCitationAnalyzer().analyze(pd.DataFrame())
    assert plot_source_cocitation_network(empty, save_path=str(tmp_path / "e.pdf")) is None


# ----------------------------------------------------------------------
# LaTeX exporters
# ----------------------------------------------------------------------


def test_escape_latex():
    assert escape_latex("A&B_C%D") == r"A\&B\_C\%D"
    assert escape_latex("100% {x} ~y^z") == r"100\% \{x\} \textasciitilde{}y\textasciicircum{}z"
    assert escape_latex(None) == ""
    assert escape_latex(float("nan")) == ""


def test_export_bradford_table(tmp_path):
    counts = {"A_1": 10, "B&2": 8, "C": 6, "D": 4, "E": 3, "F": 2, "G": 1}
    df = pd.DataFrame({"Source Title": [s for s, n in counts.items() for _ in range(n)]})
    result = BradfordAnalyzer().analyze(df)

    out = export_bradford_table(
        str(tmp_path), result.zones_df, sources_df=result.sources_df
    )
    assert out == os.path.join(str(tmp_path), "tables", "tab_bradford_zones.tex")
    assert os.path.exists(out)
    with open(out, encoding="utf-8") as f:
        content = f.read()
    assert r"\begin{table}[htbp]" in content
    assert r"\label{tab:bradford_zones}" in content
    assert "Zone 1: Core" in content
    assert "Zone 3: Peripheral" in content
    # LaTeX escaping applied to source names in the top-sources table
    assert r"A\_1" in content
    assert r"B\&2" in content
    assert r"\toprule" in content and r"\bottomrule" in content


def test_export_author_impact_table(tmp_path):
    result = LotkaAnalyzer().analyze(_metrics_df())
    out = export_author_impact_table(str(tmp_path), result.author_metrics_df, top_n=3)
    assert out == os.path.join(str(tmp_path), "tables", "tab_author_impact.tex")
    assert os.path.exists(out)
    with open(out, encoding="utf-8") as f:
        content = f.read()
    assert r"\label{tab:author_impact}" in content
    assert "Alice" in content
    assert "Bob" in content
    # top_n=3 -> exactly 3 data rows between midrule and bottomrule
    body = content.split(r"\midrule")[1].split(r"\bottomrule")[0]
    assert body.count("\\\\") == 3


def test_exporters_empty_inputs_return_empty_string(tmp_path):
    assert export_bradford_table(str(tmp_path), pd.DataFrame()) == ""
    assert export_author_impact_table(str(tmp_path), pd.DataFrame()) == ""
