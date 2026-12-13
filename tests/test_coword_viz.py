import os

import matplotlib

matplotlib.use("Agg")

import networkx as nx
import pandas as pd
import pytest

from src.core.viz import Visualization
from src.core.exporters.coword_exporter import (
    escape_latex,
    export_coword_themes_table,
    render_coword_themes_tex,
)


class MockCoWordResult:
    """Stub matching the agreed src/core/coword.py CoWordResult interface."""

    def __init__(self, nodes_df, edges_df, themes_df, graph=None, summary=None):
        self.nodes_df = nodes_df
        self.edges_df = edges_df
        self.themes_df = themes_df
        self.graph = graph if graph is not None else nx.Graph()
        self.summary = summary or {}


def _sample_result():
    nodes_df = pd.DataFrame(
        [
            {"keyword": "machine learning", "frequency": 30, "cluster": 0, "theme_name": "ML Methods", "degree": 3, "weighted_degree": 12.0, "betweenness": 0.4},
            {"keyword": "deep learning", "frequency": 25, "cluster": 0, "theme_name": "ML Methods", "degree": 3, "weighted_degree": 10.0, "betweenness": 0.3},
            {"keyword": "neural networks", "frequency": 20, "cluster": 0, "theme_name": "ML Methods", "degree": 2, "weighted_degree": 8.0, "betweenness": 0.1},
            {"keyword": "climate change", "frequency": 18, "cluster": 1, "theme_name": "Climate", "degree": 2, "weighted_degree": 6.0, "betweenness": 0.2},
            {"keyword": "global warming", "frequency": 12, "cluster": 1, "theme_name": "Climate", "degree": 1, "weighted_degree": 3.0, "betweenness": 0.0},
        ]
    )
    edges_df = pd.DataFrame(
        [
            {"source": "machine learning", "target": "deep learning", "co_occurrence": 10, "weight": 10.0, "association_strength": 0.8, "salton_cosine": 0.5, "jaccard": 0.4, "equivalence_index": 0.3},
            {"source": "machine learning", "target": "neural networks", "co_occurrence": 6, "weight": 6.0, "association_strength": 0.6, "salton_cosine": 0.4, "jaccard": 0.3, "equivalence_index": 0.2},
            {"source": "deep learning", "target": "neural networks", "co_occurrence": 4, "weight": 4.0, "association_strength": 0.5, "salton_cosine": 0.3, "jaccard": 0.2, "equivalence_index": 0.1},
            {"source": "climate change", "target": "global warming", "co_occurrence": 3, "weight": 3.0, "association_strength": 0.4, "salton_cosine": 0.2, "jaccard": 0.1, "equivalence_index": 0.1},
        ]
    )
    themes_df = pd.DataFrame(
        [
            {"cluster": 0, "theme_name": "ML Methods", "size": 3, "total_frequency": 75, "centrality": 0.9, "density": 0.8, "quadrant": "Motor", "top_keywords": "machine learning, deep learning, neural networks"},
            {"cluster": 1, "theme_name": "Climate & 100% Warming", "size": 2, "total_frequency": 30, "centrality": 0.3, "density": 0.2, "quadrant": "Emerging/Declining", "top_keywords": ["climate change", "global warming"]},
        ]
    )
    graph = nx.Graph()
    for _, row in nodes_df.iterrows():
        graph.add_node(row["keyword"], frequency=row["frequency"], cluster=row["cluster"])
    for _, row in edges_df.iterrows():
        graph.add_edge(row["source"], row["target"], weight=row["weight"])
    return MockCoWordResult(nodes_df, edges_df, themes_df, graph=graph)


@pytest.fixture()
def viz():
    return Visualization()


def test_plot_coword_network_creates_files(viz, tmp_path):
    result = _sample_result()
    save_path = str(tmp_path / "Figure_coword_network.pdf")
    fig = viz.plot_coword_network(result, save_path=save_path, top_n=60)
    assert fig is not None
    assert os.path.exists(save_path)
    assert os.path.exists(save_path.replace(".pdf", ".png"))


def test_plot_coword_network_top_n_limit(viz, tmp_path):
    result = _sample_result()
    save_path = str(tmp_path / "coword_top.pdf")
    fig = viz.plot_coword_network(result, save_path=save_path, top_n=2)
    assert fig is not None
    assert os.path.exists(save_path)


def test_plot_coword_network_empty_result(viz, tmp_path):
    empty = MockCoWordResult(
        pd.DataFrame(columns=["keyword", "frequency", "cluster", "theme_name"]),
        pd.DataFrame(columns=["source", "target", "weight"]),
        pd.DataFrame(),
    )
    save_path = str(tmp_path / "empty.pdf")
    assert viz.plot_coword_network(empty, save_path=save_path) is None
    assert not os.path.exists(save_path)


def test_plot_strategic_diagram_creates_files(viz, tmp_path):
    themes_df = _sample_result().themes_df
    save_path = str(tmp_path / "Figure_strategic_diagram.pdf")
    fig = viz.plot_strategic_diagram(themes_df, save_path=save_path)
    assert fig is not None
    assert os.path.exists(save_path)
    assert os.path.exists(save_path.replace(".pdf", ".png"))


def test_plot_strategic_diagram_empty(viz, tmp_path):
    save_path = str(tmp_path / "empty_diagram.pdf")
    assert viz.plot_strategic_diagram(pd.DataFrame(), save_path=save_path) is None
    assert viz.plot_strategic_diagram(
        pd.DataFrame(columns=["centrality", "density"]), save_path=save_path
    ) is None
    assert not os.path.exists(save_path)


def test_escape_latex():
    assert escape_latex("R&D 100% a_b") == r"R\&D 100\% a\_b"
    assert escape_latex(None) == ""


def test_coword_exporter_writes_table(tmp_path):
    themes_df = _sample_result().themes_df
    out_dir = str(tmp_path)
    fpath = export_coword_themes_table(out_dir, themes_df=themes_df, force=True)
    assert fpath is not None
    assert os.path.exists(os.path.join(out_dir, "tables", "tab_coword_themes.tex"))
    assert os.path.exists(os.path.join(out_dir, "tab_coword_themes.tex"))

    with open(fpath, "r", encoding="utf-8") as f:
        tex = f.read()
    assert r"\begin{table}" in tex
    assert r"\label{tab:coword_themes}" in tex
    # LaTeX special characters from the sample theme name must be escaped
    assert r"Climate \& 100\% Warming" in tex
    assert "Climate & 100% Warming" not in tex
    assert "ML Methods" in tex


def test_coword_exporter_from_csv(tmp_path):
    out_dir = str(tmp_path)
    data_dir = os.path.join(out_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    _sample_result().themes_df.to_csv(os.path.join(data_dir, "coword_themes.csv"), index=False)
    fpath = export_coword_themes_table(out_dir, force=True)
    assert fpath is not None
    assert os.path.exists(fpath)


def test_coword_exporter_empty_themes(tmp_path):
    assert export_coword_themes_table(str(tmp_path), themes_df=pd.DataFrame(), force=True) is None
    assert not os.path.exists(os.path.join(str(tmp_path), "tables", "tab_coword_themes.tex"))


def test_render_coword_themes_tex_structure():
    tex = render_coword_themes_tex(_sample_result().themes_df)
    assert r"\toprule" in tex and r"\bottomrule" in tex
    assert tex.count(r"\\") >= 4  # at least one row terminator per theme plus header
