"""Tests for the 50k-250k+ paper scale benchmark (scripts/benchmark_scale_gpu.py)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "benchmark_scale_gpu", ROOT / "scripts" / "benchmark_scale_gpu.py"
)
benchmark_scale_gpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark_scale_gpu)


class TestCorpusGeneration:
    def test_deterministic_with_seed(self):
        a = benchmark_scale_gpu.generate_synthetic_corpus(200, seed=42)
        b = benchmark_scale_gpu.generate_synthetic_corpus(200, seed=42)
        for key in ("keywords", "authors", "references"):
            assert len(a[key]) == len(b[key])
            for arr_a, arr_b in zip(a[key], b[key]):
                assert np.array_equal(arr_a, arr_b)

    def test_shapes_and_ranges(self):
        corpus = benchmark_scale_gpu.generate_synthetic_corpus(200, seed=42)
        assert len(corpus["keywords"]) == 200
        assert len(corpus["authors"]) == 200
        assert len(corpus["references"]) == 200
        for kws in corpus["keywords"]:
            assert len(kws) == benchmark_scale_gpu.KEYWORDS_PER_PAPER
            assert len(set(kws.tolist())) == len(kws)  # distinct per paper
            assert kws.min() >= 0 and kws.max() < benchmark_scale_gpu.VOCAB_SIZE
        for aus in corpus["authors"]:
            assert len(aus) == benchmark_scale_gpu.AUTHORS_PER_PAPER
            assert aus.max() < benchmark_scale_gpu.AUTHOR_POOL_SIZE
        for refs in corpus["references"]:
            assert len(refs) == benchmark_scale_gpu.REFERENCES_PER_PAPER
            assert refs.max() < benchmark_scale_gpu.AUTHOR_POOL_SIZE

    def test_zipfian_skew(self):
        corpus = benchmark_scale_gpu.generate_synthetic_corpus(500, seed=42)
        counts = np.bincount(np.concatenate(corpus["keywords"]), minlength=benchmark_scale_gpu.VOCAB_SIZE)
        # Lotka-like tail: the head term is far more frequent than the tail term.
        assert counts[0] > counts[-1]
        assert counts[0] > 10 * counts[benchmark_scale_gpu.VOCAB_SIZE // 2]


class TestBackendEquivalence:
    @pytest.mark.parametrize("task", ["coword", "author_cocitation"])
    def test_naive_matches_sparse_node_edge_counts(self, task):
        corpus = benchmark_scale_gpu.generate_synthetic_corpus(200, seed=42)
        paper_terms, n_terms = benchmark_scale_gpu._task_terms(corpus, task)
        naive = benchmark_scale_gpu.naive_python_nx(paper_terms, n_terms)
        sparse = benchmark_scale_gpu.sparse_scipy_nx(paper_terms, n_terms)
        assert naive["status"] == "ok"
        assert sparse["status"] == "ok"
        assert naive["n_nodes"] == sparse["n_nodes"]
        assert naive["n_edges"] == sparse["n_edges"]
        assert naive["n_edges"] > 0
        assert naive["total_sec"] > 0 and sparse["total_sec"] > 0

    def test_cugraph_skips_gracefully_without_rapids(self, monkeypatch):
        monkeypatch.setattr(benchmark_scale_gpu, "cugraph_available", lambda: False)
        corpus = benchmark_scale_gpu.generate_synthetic_corpus(50, seed=42)
        result = benchmark_scale_gpu.sparse_cugraph_gpu(corpus["keywords"], benchmark_scale_gpu.VOCAB_SIZE)
        assert result["status"] == "skipped"

    def test_naive_skipped_above_threshold(self):
        corpus = benchmark_scale_gpu.generate_synthetic_corpus(200, seed=42)
        row = benchmark_scale_gpu.run_benchmark(200, "coword", "naive_python_nx", corpus, naive_max_papers=100)
        assert row["status"] == "skipped"
        assert row["n_papers"] == 200 and row["backend"] == "naive_python_nx" and row["task"] == "coword"


class TestOutputs:
    def test_csv_latex_and_figures_written(self, tmp_path):
        df = benchmark_scale_gpu.benchmark_all(
            sizes=[100, 200], output_dir=tmp_path, mode="cpu", naive_max_papers=50_000
        )
        # 2 sizes x 2 tasks x 3 cpu backends (naive, scipy+nx, scipy+igraph)
        assert len(df) == 12
        assert "sparse_scipy_igraph" in set(df["backend"])
        for col in benchmark_scale_gpu.RESULT_COLUMNS:
            assert col in df.columns
        assert set(df["status"]) == {"ok"}

        csv_path = tmp_path / "data" / "scale_benchmark_results.csv"
        assert csv_path.is_file()
        loaded = pd.read_csv(csv_path)
        assert list(loaded.columns) == benchmark_scale_gpu.RESULT_COLUMNS
        assert len(loaded) == 12

        tex_path = tmp_path / "tables" / "tab_scale_benchmark.tex"
        assert tex_path.is_file()
        tex = tex_path.read_text(encoding="utf-8")
        assert r"\begin{table}" in tex
        assert r"\label{tab:scale_benchmark}" in tex
        assert r"\toprule" in tex and r"\bottomrule" in tex
        assert "coword" in tex and "author co-citation" in tex
        assert "100" in tex and "200" in tex  # rows for the requested sizes

        pdf_path = tmp_path / "figures" / "Figure_scale_benchmark.pdf"
        png_path = tmp_path / "figures" / "Figure_scale_benchmark.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 1000
        assert png_path.is_file() and png_path.stat().st_size > 1000
        assert pdf_path.read_bytes()[:5] == b"%PDF-"

    def test_latex_marks_skipped_rows(self, tmp_path):
        df = benchmark_scale_gpu.benchmark_all(
            sizes=[200], output_dir=tmp_path, mode="cpu", naive_max_papers=100
        )
        naive_rows = df[df["backend"] == "naive_python_nx"]
        assert (naive_rows["status"] == "skipped").all()
        tex = (tmp_path / "tables" / "tab_scale_benchmark.tex").read_text(encoding="utf-8")
        assert "--" in tex
