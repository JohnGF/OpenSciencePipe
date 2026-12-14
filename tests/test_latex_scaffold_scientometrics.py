import pandas as pd
import pytest

from src.core.latex_exporter import LaTeXExporter


NEW_FIGURES = [
    "Figure_coword_network.pdf",
    "Figure_strategic_diagram.pdf",
    "Figure_thematic_evolution.pdf",
    "Figure_author_cocitation.pdf",
    "Figure_historiograph.pdf",
    "Figure_rpys.pdf",
    "Figure_three_field.pdf",
    "Figure_bradford_law.pdf",
    "Figure_lotka_law.pdf",
    "Figure_source_cocitation.pdf",
    "Figure_aggregated_coupling_source.pdf",
]

GENERATED_TABLES = [
    "tab_coword_themes.tex",
    "tab_thematic_evolution.tex",
    "tab_author_cocitation.tex",
    "tab_historiograph.tex",
    "tab_rpys.tex",
    "tab_bradford_zones.tex",
    "tab_author_impact.tex",
    "tab_aggregated_coupling.tex",
]

ALL_REFERENCED_TABLES = GENERATED_TABLES + [
    "tab_tool_comparison.tex",
    "tab_science_mapping_benchmark.tex",
]


def _populate_sample_data(data_dir):
    pd.DataFrame(
        [
            {
                "cluster": 1,
                "theme_name": "Deep Learning",
                "quadrant": "Motor",
                "size": 12,
                "total_frequency": 85,
                "centrality": 0.82,
                "density": 0.74,
                "top_keywords": "deep learning; neural networks; classification",
            }
        ]
    ).to_csv(data_dir / "coword_themes.csv", index=False)

    pd.DataFrame(
        [
            {
                "source_period": "2015-2019",
                "target_period": "2020-2024",
                "source_theme": "EEG",
                "target_theme": "Transformer BCI",
                "shared_keywords": "eeg; motor imagery",
                "inclusion_index": 0.67,
                "jaccard": 0.45,
                "transition_type": "evolve",
            }
        ]
    ).to_csv(data_dir / "thematic_evolution_transitions.csv", index=False)

    pd.DataFrame(
        [
            {
                "period_label": "2020-2024",
                "theme_name": "Transformer BCI",
                "status": "persisting",
                "related_themes": "EEG",
            }
        ]
    ).to_csv(data_dir / "thematic_evolution_lifecycle.csv", index=False)

    pd.DataFrame(
        [
            {
                "author": "Wolpaw J",
                "citations": 120,
                "cluster": 0,
                "degree": 15,
                "weighted_degree": 42.5,
                "betweenness": 0.31,
            }
        ]
    ).to_csv(data_dir / "author_cocitation_nodes.csv", index=False)

    pd.DataFrame(
        [
            {
                "cluster": 0,
                "label": "Wolpaw J",
                "size": 8,
                "total_citations": 350,
                "top_authors": "Wolpaw J; Pfurtscheller G",
            }
        ]
    ).to_csv(data_dir / "author_cocitation_clusters.csv", index=False)

    pd.DataFrame(
        [
            {
                "paper_id": "W1",
                "year": 2002,
                "label": "Wolpaw et al. (2002)",
                "lcs": 45,
                "gcs": 4200,
                "main_path_score": 12.0,
                "is_main_path": True,
            }
        ]
    ).to_csv(data_dir / "historiograph_nodes.csv", index=False)

    pd.DataFrame(
        [
            {
                "year": 2002,
                "ref_count": 38,
                "deviation": 24.5,
                "top_references": "Wolpaw et al. (2002) Clinical Neurophysiology",
            }
        ]
    ).to_csv(data_dir / "rpys_peaks.csv", index=False)

    pd.DataFrame(
        [
            {
                "zone": 1,
                "label": "Zone 1 (Core)",
                "n_sources": 3,
                "n_articles": 40,
                "pct_sources": 10.0,
                "pct_articles": 33.3,
            }
        ]
    ).to_csv(data_dir / "bradford_zones.csv", index=False)

    pd.DataFrame(
        [
            {
                "rank": 1,
                "source": "Journal of Neural Engineering",
                "articles": 20,
                "cum_articles": 20,
                "zone": 1,
            }
        ]
    ).to_csv(data_dir / "bradford_sources.csv", index=False)

    pd.DataFrame(
        [
            {
                "author": "Wolpaw J",
                "papers": 14,
                "total_citations": 5000,
                "h_index": 12,
                "g_index": 14,
                "m_index": 0.545,
                "dominance_factor": 0.5,
                "first_year": 2002,
                "last_year": 2024,
            }
        ]
    ).to_csv(data_dir / "author_impact_metrics.csv", index=False)

    pd.DataFrame(
        [
            {
                "entity": "Journal of Neural Engineering",
                "papers": 20,
                "unique_references": 450,
                "cluster": 1,
                "weighted_degree": 31.2,
            }
        ]
    ).to_csv(data_dir / "aggregated_coupling_source_nodes.csv", index=False)


def _populate_dummy_figures(figures_dir):
    for fig_name in NEW_FIGURES:
        (figures_dir / fig_name).write_bytes(b"%PDF-1.4\n%%EOF\n")


def test_export_all_generates_scientometrics_tables_and_scaffold_links(tmp_path):
    exporter = LaTeXExporter(output_dir=str(tmp_path))
    _populate_sample_data(tmp_path / "data")
    _populate_dummy_figures(tmp_path / "figures")

    exporter.export_all(title="Science Mapping Test", force=True)

    for table_name in GENERATED_TABLES:
        tex_path = tmp_path / "tables" / table_name
        assert tex_path.exists(), f"Missing generated table: {table_name}"
        content = tex_path.read_text(encoding="utf-8")
        assert r"\begin{table}" in content

    for scaffold_name in ("paper_scaffold.tex", "elsevier_paper_scaffold.tex"):
        scaffold_text = (tmp_path / scaffold_name).read_text(encoding="utf-8")
        assert r"\subsection{Science Mapping and Scientometric Structure}" in scaffold_text
        for fig_name in NEW_FIGURES:
            assert rf"\IfFileExists{{figures/{fig_name}}}" in scaffold_text
        for table_name in ALL_REFERENCED_TABLES:
            assert rf"\IfFileExists{{tables/{table_name}}}{{\input{{tables/{table_name}}}}}" in scaffold_text


def test_export_tables_respects_force_and_handles_missing_data(tmp_path):
    exporter = LaTeXExporter(output_dir=str(tmp_path))
    # Should not raise when data/ has no CSVs.
    exporter.export_tables(force=True)

    _populate_sample_data(tmp_path / "data")
    sentinel = "% sentinel"
    (tmp_path / "tables" / "tab_rpys.tex").write_text(sentinel, encoding="utf-8")

    exporter.export_tables(force=False)
    assert (tmp_path / "tables" / "tab_rpys.tex").read_text(encoding="utf-8") == sentinel

    exporter.export_tables(force=True)
    assert r"\begin{table}" in (tmp_path / "tables" / "tab_rpys.tex").read_text(encoding="utf-8")


def test_export_tables_handles_non_source_aggregated_coupling_glob(tmp_path):
    exporter = LaTeXExporter(output_dir=str(tmp_path))
    pd.DataFrame(
        [
            {
                "entity": "Author A",
                "papers": 5,
                "unique_references": 80,
                "cluster": 0,
                "weighted_degree": 7.5,
            }
        ]
    ).to_csv(tmp_path / "data" / "aggregated_coupling_author_nodes.csv", index=False)

    exporter.export_tables(force=True)
    tex_path = tmp_path / "tables" / "tab_aggregated_coupling.tex"
    assert tex_path.exists()
    content = tex_path.read_text(encoding="utf-8")
    assert "Top Authors in Aggregated Bibliographic Coupling Network" in content
