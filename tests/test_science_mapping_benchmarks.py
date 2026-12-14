"""Tests for the Scientometric Tool Comparison Matrix and Science-Mapping Benchmark suite."""

import json
import os

import pandas as pd
import pytest

from src.core.benchmark_eval import (
    BENCHMARK_COLUMNS,
    PUBLISHED_BENCHMARK_COLUMNS,
    export_benchmark_summary_table,
    inspect_published_tool_benchmarks,
    run_synthetic_scientometric_benchmark,
)
from src.core.exporters.tool_comparison_exporter import (
    CAPABILITY_MATRIX,
    TOOLS,
    export_tool_comparison_table,
    render_tool_comparison_tex,
)


class TestToolComparisonExporter:
    def test_export_writes_ieee_table(self, tmp_path):
        fpath = export_tool_comparison_table(str(tmp_path), force=True)
        assert fpath == os.path.join(str(tmp_path), "tables", "tab_tool_comparison.tex")
        assert os.path.isfile(fpath)
        content = open(fpath, encoding="utf-8").read()
        assert r"\begin{table}" in content
        assert r"\label{tab:tool_comparison}" in content
        assert r"\checkmark" in content
        for tool in TOOLS:
            assert tool in content
        # Every capability row is rendered (LaTeX-escaped)
        from src.core.exporters.tool_comparison_exporter import escape_latex
        for capability, _ in CAPABILITY_MATRIX:
            assert escape_latex(capability.split("(")[0].strip()[:20]) in content

    def test_force_false_keeps_existing(self, tmp_path):
        fpath = export_tool_comparison_table(str(tmp_path), force=True)
        sentinel = "sentinel " * 20
        with open(fpath, "w", encoding="utf-8") as fh:
            fh.write(sentinel)
        again = export_tool_comparison_table(str(tmp_path), force=False)
        assert again == fpath
        assert open(fpath, encoding="utf-8").read() == sentinel

    def test_matrix_covers_required_capabilities(self):
        capabilities = [c for c, _ in CAPABILITY_MATRIX]
        assert len(capabilities) == 11
        joined = " | ".join(capabilities).lower()
        for needle in (
            "multi-source",
            "co-word",
            "thematic evolution",
            "co-citation",
            "historiograph",
            "rpys",
            "three-field",
            "bertopic",
            "gpu",
            "screening",
            "latex",
        ):
            assert needle in joined
        # OpenSciencePipe column is fully supported
        for _, values in CAPABILITY_MATRIX:
            assert values["OpenSciencePipe"] == "Yes"

    def test_render_is_deterministic(self):
        assert render_tool_comparison_tex() == render_tool_comparison_tex()


class TestSyntheticBenchmark:
    def test_runs_all_analyzers(self):
        df = run_synthetic_scientometric_benchmark()
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == BENCHMARK_COLUMNS
        assert len(df) == 10
        expected = {
            "CoWordAnalyzer",
            "AuthorCoCitationAnalyzer",
            "ThematicEvolutionAnalyzer",
            "HistoriographAnalyzer",
            "RPYSAnalyzer",
            "ThreeFieldAnalyzer",
            "BradfordAnalyzer",
            "LotkaAnalyzer",
            "SourceCoCitationAnalyzer",
            "AggregatedCouplingAnalyzer",
        }
        assert set(df["method"]) == expected

    def test_metrics_and_runtimes(self):
        df = run_synthetic_scientometric_benchmark()
        assert (df["runtime_ms"] >= 0).all()
        assert (df["items_or_nodes"] >= 0).all()
        assert (df["edges_or_links"] >= 0).all()
        assert df["metric_name"].notna().all()
        assert df["metric_value"].astype(str).ne("").all()
        # Non-trivial outputs on a 120-record corpus
        by_method = df.set_index("method")
        assert by_method.loc["CoWordAnalyzer", "items_or_nodes"] > 0
        assert by_method.loc["HistoriographAnalyzer", "edges_or_links"] > 0
        assert by_method.loc["BradfordAnalyzer", "items_or_nodes"] > 0
        beta = float(by_method.loc["LotkaAnalyzer", "metric_value"])
        assert beta > 0

    def test_deterministic_across_runs(self):
        df1 = run_synthetic_scientometric_benchmark()
        df2 = run_synthetic_scientometric_benchmark()
        pd.testing.assert_frame_equal(
            df1.drop(columns=["runtime_ms"]), df2.drop(columns=["runtime_ms"])
        )


class TestPublishedToolBenchmarks:
    def _write_benchmark(self, path, tool_key):
        data = {
            "benchmark_title": f"Benchmark study using {tool_key}",
            "tool_cohort": tool_key,
            "search_query": "test query",
            "scientometrics": {
                "top_keywords": ["alpha", "beta"],
                "top_countries": [{"country": "United States", "rank": 1}, "China"],
                "top_authors": [{"author": "Smith J", "rank": 1}],
                "clusters": [{"keywords": ["alpha"]}],
            },
            "corpus_provenance": {"total_records": 123},
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)

    def test_inspect_synthetic_dir(self, tmp_path):
        self._write_benchmark(str(tmp_path / "benchmark_x_vosviewer.json"), "VOSviewer")
        self._write_benchmark(str(tmp_path / "benchmark_y_citespace.json"), "CiteSpace")
        # Non-matching files are ignored
        self._write_benchmark(str(tmp_path / "benchmark_other.json"), "Other")
        df = inspect_published_tool_benchmarks(str(tmp_path))
        assert list(df.columns) == PUBLISHED_BENCHMARK_COLUMNS
        assert len(df) == 2
        row = df[df["target_tool"] == "VOSviewer"].iloc[0]
        assert row["total_records"] == 123
        assert row["num_top_keywords"] == 2
        assert row["num_top_countries"] == 2
        assert row["num_top_authors"] == 1
        assert row["num_clusters"] == 1
        assert "United States" in row["top_countries"]

    def test_inspect_repo_benchmarks(self):
        df = inspect_published_tool_benchmarks("data/benchmarks")
        assert len(df) >= 6
        tools = set(df["target_tool"].str.lower())
        assert any("vosviewer" in t for t in tools)
        assert any("citespace" in t for t in tools)
        assert any("citnetexplorer" in t for t in tools)
        assert any("bibliometrix" in t for t in tools)
        assert (df["total_records"] > 0).any()


class TestBenchmarkSummaryTable:
    def test_export_writes_ieee_table(self, tmp_path):
        bench_df = run_synthetic_scientometric_benchmark()
        fpath = export_benchmark_summary_table(str(tmp_path), bench_df, force=True)
        assert fpath == os.path.join(str(tmp_path), "tables", "tab_science_mapping_benchmark.tex")
        content = open(fpath, encoding="utf-8").read()
        assert r"\begin{table}" in content
        assert r"\label{tab:science_mapping_benchmark}" in content
        assert "CoWordAnalyzer" in content
        assert "Bradford" in content
        # One row per analyzer method
        for method in bench_df["method"]:
            assert method in content
