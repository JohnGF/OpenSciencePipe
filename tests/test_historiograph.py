import os
import networkx as nx
import pandas as pd

from src.core.exporters.historiograph_exporter import export_historiograph_table
from src.core.historiograph import (
    HistoriographAnalyzer,
    HistoriographResult,
    plot_historiograph,
)


def _sample_corpus() -> pd.DataFrame:
    """
    Diamond + side-branch citation DAG:
      2018 p1 (root) <- cited by 2019 p2, 2019 p3
      2019 p2        <- cited by 2021 p4
      2019 p3        <- cited by 2021 p4, 2021 p5
      2021 p4        <- cited by 2023 p6
    Chronological edges (cited -> citing):
      p1 -> p2, p1 -> p3, p2 -> p4, p3 -> p4, p3 -> p5, p4 -> p6
    Sources: {p1}; Sinks: {p5, p6}
    N-(p1)=1, N-(p2)=1, N-(p3)=1, N-(p4)=2, N-(p5)=1, N-(p6)=2
    N+(p6)=1, N+(p5)=1, N+(p4)=1, N+(p2)=1, N+(p3)=2, N+(p1)=3
    SPC(p1->p3) = 1*2 = 2; SPC(p3->p4) = 1*1 = 1; SPC(p4->p6) = 2*1 = 2
    """
    return pd.DataFrame(
        [
            {
                "DOI": "10.1000/p1",
                "Title": "Foundational Neural Interfaces for Communication",
                "Authors": "Garfield, E.; Small, H.",
                "Year": 2018,
                "Cite Count": 120,
                "References": "",
            },
            {
                "DOI": "10.1000/p2",
                "Title": "Motor Imagery Decoding with Riemannian Geometry",
                "Authors": "Smith, A.",
                "Year": 2019,
                "Cite Count": 60,
                "References": "https://doi.org/10.1000/p1",
            },
            {
                "DOI": "10.1000/p3",
                "Title": "Deep Learning Architectures for EEG Classification",
                "Authors": "Lee, B. & Chen, C.",
                "Year": 2019,
                "Cite Count": 95,
                "References": "Garfield (2018). Foundational Neural Interfaces for Communication. doi:10.1000/p1",
            },
            {
                "DOI": "10.1000/p4",
                "Title": "Transfer Learning Across Subjects in BCI",
                "Authors": "Doe, J.",
                "Year": 2021,
                "Cite Count": 40,
                "References": "Motor Imagery Decoding with Riemannian Geometry; 10.1000/p3",
            },
            {
                "DOI": "10.1000/p5",
                "Title": "Self-Supervised EEG Representations",
                "Authors": "Patel, R.",
                "Year": 2021,
                "Cite Count": 25,
                "References": "Lee, B. (2019). Deep Learning Architectures for EEG Classification. J. Neural Eng.",
            },
            {
                "DOI": "10.1000/p6",
                "Title": "Clinical Translation of Non-Invasive BCIs",
                "Authors": "",
                "Year": 2023,
                "Cite Count": 15,
                "References": "10.1000/p4",
            },
        ]
    )


def test_doi_and_title_matching_and_spc_metrics():
    df = _sample_corpus()
    analyzer = HistoriographAnalyzer(top_n_nodes=30, max_paths=3)
    res = analyzer.analyze(df)

    assert isinstance(res, HistoriographResult)
    assert nx.is_directed_acyclic_graph(res.graph)
    assert res.summary["total_papers"] == 6
    assert res.summary["total_internal_edges"] == 6
    assert len(res.nodes_df) == 6
    assert len(res.edges_df) == 6

    # Chronological direction: cited (older) -> citing (newer)
    for _, erow in res.edges_df.iterrows():
        assert erow["source_year"] <= erow["target_year"]

    # Check LCS and GCS
    nodes_by_id = res.nodes_df.set_index("paper_id")
    assert nodes_by_id.loc["10.1000/p1", "lcs"] == 2
    assert nodes_by_id.loc["10.1000/p3", "lcs"] == 2
    assert nodes_by_id.loc["10.1000/p6", "lcs"] == 0
    assert nodes_by_id.loc["10.1000/p1", "gcs"] == 120

    # Missing author falls back to title snippet
    assert "Clinical Translation" in nodes_by_id.loc["10.1000/p6", "label"]
    assert "(2023)" in nodes_by_id.loc["10.1000/p6", "label"]

    # Check exact SPC weights on key edges
    edge_spc = {
        (r["source"], r["target"]): r["spc_weight"]
        for _, r in res.edges_df.iterrows()
    }
    assert edge_spc[("10.1000/p1", "10.1000/p3")] == 2.0
    assert edge_spc[("10.1000/p4", "10.1000/p6")] == 2.0
    assert edge_spc[("10.1000/p1", "10.1000/p2")] == 1.0

    # Top main path should go through p1 -> p3 -> p4 -> p6 (SPC sum 2+1+2 = 5)
    assert len(res.paths) >= 1
    assert res.paths[0] == ["10.1000/p1", "10.1000/p3", "10.1000/p4", "10.1000/p6"]
    assert bool(nodes_by_id.loc["10.1000/p1", "is_main_path"]) is True
    assert bool(nodes_by_id.loc["10.1000/p6", "is_main_path"]) is True


def test_same_year_cycle_breaking_preserves_dag():
    df = pd.DataFrame(
        [
            {"DOI": "10.1000/a", "Title": "Paper A", "Authors": "Alpha, A.", "Year": 2020, "References": "10.1000/b"},
            {"DOI": "10.1000/b", "Title": "Paper B", "Authors": "Beta, B.", "Year": 2020, "References": "10.1000/a"},
            {"DOI": "10.1000/c", "Title": "Paper C", "Authors": "Gamma, C.", "Year": 2022, "References": "10.1000/a; 10.1000/b"},
        ]
    )
    res = HistoriographAnalyzer().analyze(df)
    assert nx.is_directed_acyclic_graph(res.graph)
    # Without Cite Count column, gcs falls back to lcs
    assert (res.nodes_df["gcs"] == res.nodes_df["lcs"]).all()


def test_directed_edges_df_input_and_top_n_truncation():
    df = _sample_corpus().drop(columns=["References"])
    # Provide edges in network.py citing -> destination (cited) convention
    directed_edges = pd.DataFrame(
        [
            {"source": "10.1000/p2", "destination": "10.1000/p1"},
            {"source": "10.1000/p3", "destination": "10.1000/p1"},
            {"source": "10.1000/p4", "destination": "10.1000/p3"},
            {"source": "10.1000/p6", "destination": "10.1000/p4"},
        ]
    )
    res = HistoriographAnalyzer(top_n_nodes=4, max_paths=2).analyze(df, directed_edges_df=directed_edges)
    assert len(res.nodes_df) == 4
    assert res.paths[0] == ["10.1000/p1", "10.1000/p3", "10.1000/p4", "10.1000/p6"]


def test_empty_and_no_internal_citations_graceful(tmp_path):
    empty_res = HistoriographAnalyzer().analyze(pd.DataFrame())
    assert empty_res.nodes_df.empty
    assert empty_res.edges_df.empty
    assert empty_res.paths == []
    assert empty_res.summary["selected_nodes"] == 0

    disconnected_df = pd.DataFrame(
        [
            {"DOI": "10.1000/x1", "Title": "Isolated One", "Authors": "One, A.", "Year": 2020, "References": "10.9999/external"},
            {"DOI": "10.1000/x2", "Title": "Isolated Two", "Authors": "Two, B.", "Year": 2021, "References": ""},
        ]
    )
    disc_res = HistoriographAnalyzer().analyze(disconnected_df)
    assert disc_res.nodes_df.empty
    assert disc_res.edges_df.empty

    empty_pdf = tmp_path / "empty_historiograph.pdf"
    plot_historiograph(empty_res, save_path=str(empty_pdf))
    assert empty_pdf.exists()
    assert (tmp_path / "empty_historiograph.png").exists()

    tex_path = export_historiograph_table(str(tmp_path), nodes_df=empty_res.nodes_df, paths=empty_res.paths)
    assert os.path.exists(tex_path)
    assert "No internal citation paths" in open(tex_path, encoding="utf-8").read()


def test_plot_and_latex_export(tmp_path):
    df = _sample_corpus()
    # Add LaTeX special characters in an author name to verify escaping
    df.loc[df["DOI"] == "10.1000/p3", "Authors"] = "Lee_Test & Co, B."
    res = HistoriographAnalyzer().analyze(df)

    pdf_path = tmp_path / "figures" / "historiograph.pdf"
    plot_historiograph(res, save_path=str(pdf_path))
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 1000
    assert (tmp_path / "figures" / "historiograph.png").exists()

    tex_path = export_historiograph_table(str(tmp_path), nodes_df=res.nodes_df, paths=res.paths)
    assert tex_path == str(tmp_path / "tables" / "tab_historiograph.tex")
    assert os.path.exists(tex_path)
    tex = open(tex_path, encoding="utf-8").read()
    assert r"\begin{table}" in tex
    assert r"\label{tab:historiograph}" in tex
    assert r"\&" in tex
    assert "Yes" in tex
