#!/usr/bin/env python3
"""Time full weighted co-citation construction on the frozen B09 corpus."""

import argparse
import gc
import json
import platform
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
BLOCK_ROWS = 8192


def cpu_projection(incidence):
    import scipy.sparse as sparse

    start = perf_counter()
    graph = sparse.triu(incidence.T @ incidence, k=1, format="csr")
    return graph, perf_counter() - start


def compare_pipeline(refs, cited, graph):
    from src.core.citations import CitationsAnalysis

    print("Constructing full co-citation edge DataFrame via the pipeline", flush=True)
    start = perf_counter()
    edges, _ = CitationsAnalysis().calculate_co_citation(refs)
    elapsed = perf_counter() - start
    if len(edges) != graph.nnz:
        raise ValueError(f"Pipeline produced {len(edges):,} edges, expected {graph.nnz:,}")
    for start in range(0, len(edges), 500_000):
        batch = edges.iloc[start:start + 500_000]
        rows = cited.get_indexer(batch["cited_1"])
        cols = cited.get_indexer(batch["cited_2"])
        if (rows < 0).any() or (cols < 0).any():
            raise ValueError("The pipeline returned a cited ID outside the reference corpus")
        expected = graph[rows, cols].A1
        if not (expected == batch["co_citation_count"].to_numpy()).all():
            raise ValueError("Pipeline weights differ from the SciPy projection")
    return elapsed


def gpu_projection(incidence, expected):
    import cupy as cp
    from cupyx.scipy import sparse

    runtime = cp.cuda.runtime
    sync = runtime.deviceSynchronize
    sync()
    # Float64 represents these integer counts exactly and is supported by GPU sparse matmul.
    host_matrix = incidence.astype("float64")
    start = perf_counter()
    device_matrix = sparse.csr_matrix(host_matrix)
    sync()
    upload = perf_counter() - start
    start = perf_counter()
    transpose = device_matrix.T.tocsr()
    sync()
    compute = perf_counter() - start
    download = 0.0
    edge_count = 0
    print("Constructing and checking the full GPU projection in row blocks", flush=True)
    for first in range(0, incidence.shape[1], BLOCK_ROWS):
        last = min(first + BLOCK_ROWS, incidence.shape[1])
        start = perf_counter()
        block = (transpose[first:last] @ device_matrix).tocoo()
        keep = block.col > block.row + first
        projected = sparse.coo_matrix(
            (block.data[keep], (block.row[keep], block.col[keep])), shape=block.shape
        ).tocsr()
        sync()
        compute += perf_counter() - start
        start = perf_counter()
        host = projected.get()
        download += perf_counter() - start
        if (host != expected[first:last]).nnz:
            raise ValueError(f"GPU co-citation edges differ from SciPy in rows {first}:{last}")
        edge_count += host.nnz

    return {
        "edges": edge_count,
        "projection_seconds": compute,
        "upload_seconds": upload,
        "download_seconds": download,
        "block_rows": BLOCK_ROWS,
        "cupy": cp.__version__,
        "cuda": runtime.runtimeGetVersion(),
        "device": runtime.getDeviceProperties(runtime.getDevice())["name"].decode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/paper3_clean_corpus.csv")
    parser.add_argument("--json", type=Path, default=ROOT / "tables/b09_cocitation_benchmark.json")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    args.json.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import sparse
    from src.core.citations import CitationsAnalysis

    with tempfile.TemporaryDirectory(dir=args.json.parent) as directory:
        start = perf_counter()
        papers = pd.read_csv(
            args.corpus, usecols=["DOI", "Title", "Authors", "Year", "References"], low_memory=False
        )
        load_seconds = perf_counter() - start
        start = perf_counter()
        refs = CitationsAnalysis().extract_references_df(papers)
        parsing_seconds = perf_counter() - start
        start = perf_counter()
        pairs = refs.dropna(subset=["source", "destination"]).drop_duplicates(["source", "destination"])
        rows, sources = pd.factorize(pairs["source"])
        cols, cited = pd.factorize(pairs["destination"])
        matrix = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=(len(sources), len(cited))
        )
        incidence_seconds = perf_counter() - start
        del pairs, rows, cols
        sizes = np.diff(matrix.indptr).astype(np.int64)
        print(f"Projecting {matrix.nnz:,} reference links among {len(cited):,} cited IDs", flush=True)

        graph, scipy_seconds = cpu_projection(matrix)
        pipeline_seconds = compare_pipeline(refs, cited, graph)
        del refs
        gc.collect()
        report = {
            "corpus": str(args.corpus.relative_to(ROOT) if args.corpus.is_relative_to(ROOT) else args.corpus),
            "documents": len(papers),
            "citing_ids": len(sources),
            "cited_ids": len(cited),
            "cited_ids_with_edges": int(np.count_nonzero(graph.getnnz(axis=0) + graph.getnnz(axis=1))),
            "reference_links": matrix.nnz,
            "co_citation_edges": graph.nnz,
            "pair_contributions": int((sizes * (sizes - 1) // 2).sum()),
            "csv_load_seconds": load_seconds,
            "reference_extraction_seconds": parsing_seconds,
            "scipy_incidence_construction_seconds": incidence_seconds,
            "scipy_projection_seconds": scipy_seconds,
            "pipeline_edge_dataframe_seconds": pipeline_seconds,
            "gpu": None if args.cpu_only else gpu_projection(matrix, graph),
            "python": platform.python_version(),
            "scipy": scipy.__version__,
            "os": platform.platform(),
            "timing_scope": (
                "One full run per path. Every positive-weight unordered pair is kept. "
                "CSV edge export, graph analytics, layout, and output validation are outside the timed phases. "
                "The pipeline edge DataFrame includes metadata. Direct library outputs use numeric sparse matrices."
            ),
        }
        temp = Path(directory) / args.json.name
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.json)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
