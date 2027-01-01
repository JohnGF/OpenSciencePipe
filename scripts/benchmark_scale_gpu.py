#!/usr/bin/env python3
"""Scale benchmark: 50k-250k+ paper corpora across Python/NetworkX, Sparse-CPU, and cuGraph GPU.

Generates a realistic synthetic scientometric corpus (Zipfian keyword, author, and
cited-reference distributions) and benchmarks three backends on Co-Word Network and
Author Co-Citation construction + Louvain clustering + degree centrality:

  1. naive_python_nx    -- itertools.combinations + nx.community.louvain_communities
  2. sparse_scipy_nx    -- scipy.sparse csr_matrix (X.T @ X) + NetworkX Louvain
  3. sparse_scipy_igraph -- scipy.sparse csr_matrix (X.T @ X) + python-igraph Louvain
                            + degree centrality, all resident on the CPU
  4. sparse_cugraph_gpu -- scipy.sparse csr_matrix (X.T @ X) + cudf + cugraph.louvain
                           + cugraph.degree_centrality (skipped gracefully without RAPIDS)

Outputs (under --output-dir):
  data/scale_benchmark_results.csv
  tables/tab_scale_benchmark.tex       (IEEEtran-compatible summary table)
  figures/Figure_scale_benchmark.pdf/.png (log-scale runtime vs corpus size)
"""

import argparse
import itertools
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("scale_benchmark")

SEED = 42
VOCAB_SIZE = 5_000          # keyword vocabulary
AUTHOR_POOL_SIZE = 20_000   # author pool (paper authors and cited references)
KEYWORDS_PER_PAPER = 5
AUTHORS_PER_PAPER = 3
REFERENCES_PER_PAPER = 8    # cited-author ids per paper (drives author co-citation)
ZIPF_KEYWORD_S = 1.5
ZIPF_AUTHOR_S = 1.25

TASKS = ("coword", "author_cocitation")
BACKENDS = ("naive_python_nx", "sparse_scipy_nx", "sparse_scipy_igraph", "sparse_cugraph_gpu")

RESULT_COLUMNS = [
    "n_papers", "task", "backend", "n_nodes", "n_edges",
    "build_sec", "cluster_sec", "total_sec", "peak_rss_mb", "status",
]


# ---------------------------------------------------------------------------
# Synthetic corpus
# ---------------------------------------------------------------------------

def _zipf_probs(n: int, s: float) -> np.ndarray:
    probs = 1.0 / (np.arange(1, n + 1, dtype=np.float64) ** s)
    return probs / probs.sum()


def _zipf_cdf(n: int, s: float) -> np.ndarray:
    return np.cumsum(_zipf_probs(n, s))


def _sample_zipf_unique(rng: np.random.Generator, cdf: np.ndarray, size: int, max_draws: int = 64) -> np.ndarray:
    """Draw `size` distinct ids from a Zipf distribution via inverse-CDF sampling."""
    n = len(cdf)
    drawn = np.empty(size, dtype=np.int64)
    filled = 0
    while filled < size:
        candidates = np.searchsorted(cdf, rng.random(max_draws), side="right")
        candidates = np.clip(candidates, 0, n - 1)
        seen = set()
        for candidate in candidates:
            key = int(candidate)
            if key not in seen:
                seen.add(key)
                drawn[filled] = key
                filled += 1
                if filled == size:
                    break
    return drawn


def generate_synthetic_corpus(n_papers: int, seed: int = SEED) -> dict:
    """Generate a deterministic synthetic corpus of `n_papers` papers.

    Returns a dict with per-paper keyword ids, author ids, and cited-reference
    (cited-author) ids, all drawn from Zipfian distributions so term/author
    frequencies follow a Lotka-like inverse-power tail.
    """
    rng = np.random.default_rng(seed)
    kw_cdf = _zipf_cdf(VOCAB_SIZE, ZIPF_KEYWORD_S)
    au_cdf = _zipf_cdf(AUTHOR_POOL_SIZE, ZIPF_AUTHOR_S)
    keywords = [_sample_zipf_unique(rng, kw_cdf, KEYWORDS_PER_PAPER) for _ in range(n_papers)]
    authors = [_sample_zipf_unique(rng, au_cdf, AUTHORS_PER_PAPER) for _ in range(n_papers)]
    references = [_sample_zipf_unique(rng, au_cdf, REFERENCES_PER_PAPER) for _ in range(n_papers)]
    return {"keywords": keywords, "authors": authors, "references": references}


def _task_terms(corpus: dict, task: str):
    if task == "coword":
        return corpus["keywords"], VOCAB_SIZE
    if task == "author_cocitation":
        return corpus["references"], AUTHOR_POOL_SIZE
    raise ValueError(f"unknown task: {task}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _peak_rss_mb() -> float:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    if sys.platform == "darwin":
        peak /= 1024.0  # bytes on macOS
    return round(peak / 1024.0, 1)


def _build_csr(paper_terms, n_terms: int):
    from scipy.sparse import csr_matrix
    indptr = np.zeros(len(paper_terms) + 1, dtype=np.int64)
    for i, terms in enumerate(paper_terms):
        indptr[i + 1] = indptr[i] + len(terms)
    indices = np.fromiter((t for terms in paper_terms for t in terms), dtype=np.int64, count=indptr[-1])
    data = np.ones(len(indices), dtype=np.float64)
    return csr_matrix((data, indices, indptr), shape=(len(paper_terms), n_terms))


def _coo_upper_edges(cooccurrence) -> pd.DataFrame:
    coo = cooccurrence.tocoo()
    mask = coo.row < coo.col
    return pd.DataFrame({
        "source": coo.row[mask].astype(np.int64),
        "destination": coo.col[mask].astype(np.int64),
        "weight": coo.data[mask].astype(np.float64),
    })


def _skipped_row() -> dict:
    return {"n_nodes": 0, "n_edges": 0, "build_sec": 0.0, "cluster_sec": 0.0, "total_sec": 0.0, "status": "skipped"}


def cugraph_available() -> bool:
    try:
        import cudf  # noqa: F401
        import cugraph  # noqa: F401
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Backends. Each returns n_nodes, n_edges, build_sec, cluster_sec, total_sec, status.
# ---------------------------------------------------------------------------

def naive_python_nx(paper_terms, n_terms: int) -> dict:
    import networkx as nx
    from collections import Counter

    start = time.perf_counter()
    counter = Counter()
    for terms in paper_terms:
        for a, b in itertools.combinations(sorted(int(t) for t in terms), 2):
            counter[(a, b)] += 1
    graph = nx.Graph()
    graph.add_nodes_from(range(n_terms))
    graph.add_weighted_edges_from((a, b, w) for (a, b), w in counter.items())
    # Drop isolated nodes so node count reflects the co-occurrence graph only.
    graph.remove_nodes_from(list(nx.isolates(graph)))
    build_sec = time.perf_counter() - start

    start = time.perf_counter()
    if graph.number_of_edges() > 0:
        nx.community.louvain_communities(graph, weight="weight", seed=SEED)
    cluster_sec = time.perf_counter() - start

    start = time.perf_counter()
    nx.degree_centrality(graph)
    total_sec = build_sec + cluster_sec + (time.perf_counter() - start)
    return {
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "build_sec": round(build_sec, 4),
        "cluster_sec": round(cluster_sec, 4),
        "total_sec": round(total_sec, 4),
        "status": "ok",
    }


def sparse_scipy_nx(paper_terms, n_terms: int) -> dict:
    import networkx as nx

    start = time.perf_counter()
    X = _build_csr(paper_terms, n_terms)
    edges = _coo_upper_edges(X.T @ X)
    graph = nx.from_pandas_edgelist(edges, source="source", target="destination", edge_attr="weight")
    build_sec = time.perf_counter() - start

    start = time.perf_counter()
    if graph.number_of_edges() > 0:
        nx.community.louvain_communities(graph, weight="weight", seed=SEED)
    cluster_sec = time.perf_counter() - start

    start = time.perf_counter()
    nx.degree_centrality(graph)
    total_sec = build_sec + cluster_sec + (time.perf_counter() - start)
    return {
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "build_sec": round(build_sec, 4),
        "cluster_sec": round(cluster_sec, 4),
        "total_sec": round(total_sec, 4),
        "status": "ok",
    }


def sparse_scipy_igraph(paper_terms, n_terms: int) -> dict:
    """Sparse SciPy construction + igraph Louvain, the pipeline's CPU default."""
    import igraph as ig
    import numpy as np

    start = time.perf_counter()
    X = _build_csr(paper_terms, n_terms)
    edges = _coo_upper_edges(X.T @ X)
    sources = edges["source"].to_numpy()
    targets = edges["destination"].to_numpy()
    weights = edges["weight"].to_numpy(dtype=float)
    if len(sources):
        # Mirror the NetworkX backends, whose node set is the edge endpoints only.
        node_ids, compact = np.unique(np.concatenate([sources, targets]), return_inverse=True)
        n_nodes = len(node_ids)
        pairs = list(zip(compact[: len(sources)].tolist(), compact[len(sources):].tolist()))
    else:
        n_nodes = 0
        pairs = []
    graph = ig.Graph(n=n_nodes, edges=pairs, directed=False)
    if pairs:
        graph.es["weight"] = weights.tolist()
    build_sec = time.perf_counter() - start

    start = time.perf_counter()
    if graph.ecount() > 0:
        graph.community_multilevel(weights="weight")
    cluster_sec = time.perf_counter() - start

    start = time.perf_counter()
    degree = np.asarray(graph.degree(), dtype=float)
    if len(degree) > 1:  # nx.degree_centrality normalises by n - 1
        degree = degree / (len(degree) - 1)
    total_sec = build_sec + cluster_sec + (time.perf_counter() - start)
    return {
        "n_nodes": graph.vcount(),
        "n_edges": graph.ecount(),
        "build_sec": round(build_sec, 4),
        "cluster_sec": round(cluster_sec, 4),
        "total_sec": round(total_sec, 4),
        "status": "ok",
    }


def sparse_cugraph_gpu(paper_terms, n_terms: int) -> dict:
    if not cugraph_available():
        logger.info("cuGraph/cuDF/CUDA not available; skipping sparse_cugraph_gpu")
        return _skipped_row()
    import cudf
    import cugraph
    import cupy as cp

    sync = cp.cuda.runtime.deviceSynchronize
    start = time.perf_counter()
    X = _build_csr(paper_terms, n_terms)
    edges = _coo_upper_edges(X.T @ X)
    gpu_edges = cudf.from_pandas(edges)
    graph = cugraph.Graph(directed=False)
    graph.from_cudf_edgelist(
        gpu_edges, source="source", destination="destination", edge_attr="weight", renumber=True
    )
    sync()
    build_sec = time.perf_counter() - start

    start = time.perf_counter()
    if graph.number_of_edges() > 0:
        cugraph.louvain(graph)
    sync()
    cluster_sec = time.perf_counter() - start

    start = time.perf_counter()
    cugraph.degree_centrality(graph)
    sync()
    total_sec = build_sec + cluster_sec + (time.perf_counter() - start)
    return {
        "n_nodes": graph.number_of_vertices(),
        "n_edges": graph.number_of_edges(),
        "build_sec": round(build_sec, 4),
        "cluster_sec": round(cluster_sec, 4),
        "total_sec": round(total_sec, 4),
        "status": "ok",
    }


_BACKEND_FNS = {
    "naive_python_nx": naive_python_nx,
    "sparse_scipy_nx": sparse_scipy_nx,
    "sparse_scipy_igraph": sparse_scipy_igraph,
    "sparse_cugraph_gpu": sparse_cugraph_gpu,
}


# ---------------------------------------------------------------------------
# Benchmark driver
# ---------------------------------------------------------------------------

def select_backends(mode: str) -> list:
    if mode == "cpu":
        return ["naive_python_nx", "sparse_scipy_nx", "sparse_scipy_igraph"]
    if mode == "gpu":
        return ["sparse_cugraph_gpu"]
    if mode == "both":
        return list(BACKENDS)
    if mode == "auto":
        return (
            list(BACKENDS)
            if cugraph_available()
            else ["naive_python_nx", "sparse_scipy_nx", "sparse_scipy_igraph"]
        )
    raise ValueError(f"unknown mode: {mode}")


def run_benchmark(n_papers: int, task: str, backend: str, corpus: dict, naive_max_papers: int) -> dict:
    paper_terms, n_terms = _task_terms(corpus, task)
    row = {"n_papers": n_papers, "task": task, "backend": backend, "peak_rss_mb": _peak_rss_mb()}
    if backend == "naive_python_nx" and n_papers > naive_max_papers:
        logger.info("skipping naive_python_nx for n_papers=%d (> --naive-max-papers=%d)", n_papers, naive_max_papers)
        row.update(_skipped_row())
        return row
    try:
        result = _BACKEND_FNS[backend](paper_terms, n_terms)
    except Exception as exc:  # record failures as skipped so large runs finish cleanly
        logger.warning("backend %s failed on n_papers=%d task=%s: %s", backend, n_papers, task, exc)
        result = _skipped_row()
    row.update(result)
    row["peak_rss_mb"] = _peak_rss_mb()
    logger.info(
        "n=%d task=%s backend=%s nodes=%d edges=%d build=%.3fs cluster=%.3fs total=%.3fs status=%s",
        n_papers, task, backend, row["n_nodes"], row["n_edges"],
        row["build_sec"], row["cluster_sec"], row["total_sec"], row["status"],
    )
    return row


def benchmark_all(sizes, output_dir, mode="auto", naive_max_papers=50_000) -> pd.DataFrame:
    output_dir = Path(output_dir)
    backends = select_backends(mode)
    rows = []
    for n_papers in sizes:
        logger.info("=== corpus size: %d papers (backends: %s) ===", n_papers, ", ".join(backends))
        corpus = generate_synthetic_corpus(n_papers)
        for task in TASKS:
            for backend in backends:
                rows.append(run_benchmark(n_papers, task, backend, corpus, naive_max_papers))
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    write_outputs(df, output_dir)
    return df


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def write_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    data_dir = output_dir / "data"
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    for d in (data_dir, tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "scale_benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info("wrote %s", csv_path)
    tex_path = tables_dir / "tab_scale_benchmark.tex"
    tex_path.write_text(render_latex_table(df), encoding="utf-8")
    logger.info("wrote %s", tex_path)
    fig_pdf, fig_png = figures_dir / "Figure_scale_benchmark.pdf", figures_dir / "Figure_scale_benchmark.png"
    render_figure(df, fig_pdf, fig_png)
    logger.info("wrote %s and %s", fig_pdf, fig_png)


def _fmt_sec(value, status) -> str:
    return f"{value:.3f}" if status == "ok" and value > 0 else "--"


def render_latex_table(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Scale benchmark of co-word and author co-citation construction + Louvain clustering "
        r"+ degree centrality on synthetic corpora from 10k to 250k+ papers. Naive pure-Python "
        r"(\texttt{itertools.combinations} + NetworkX) is skipped above the 50k-paper threshold; "
        r"GPU rows are skipped when RAPIDS cuGraph is unavailable. Speedup is relative to "
        r"\texttt{naive\_python\_nx} total time at the same corpus size.}",
        r"\label{tab:scale_benchmark}",
        r"\begin{tabular}{llrrlrrr}",
        r"\toprule",
        r"Task & Backend & Papers & Nodes & Edges & Total (s) & Speedup \\",
        r"\midrule",
    ]
    for (task, n_papers), group in df.groupby(["task", "n_papers"], sort=False):
        naive_total = group.loc[
            (group["backend"] == "naive_python_nx") & (group["status"] == "ok"), "total_sec"
        ]
        ref = float(naive_total.iloc[0]) if len(naive_total) else None
        for _, r in group.iterrows():
            backend = r["backend"].replace("_", r"\_")
            total = _fmt_sec(r["total_sec"], r["status"])
            if r["status"] == "ok" and ref and r["total_sec"] > 0 and r["backend"] != "naive_python_nx":
                speedup = f"{ref / r['total_sec']:.1f}$\\times$"
            elif r["backend"] == "naive_python_nx" and r["status"] == "ok":
                speedup = "1.0$\\times$"
            else:
                speedup = "--"
            lines.append(
                f"{task.replace('_', ' ')} & \\texttt{{{backend}}} & {int(r['n_papers']):,} & "
                f"{int(r['n_nodes']):,} & {int(r['n_edges']):,} & {total} & {speedup} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def render_figure(df: pd.DataFrame, pdf_path: Path, png_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backend_labels = {
        "naive_python_nx": "Naive Python + NetworkX",
        "sparse_scipy_nx": "Sparse SciPy + NetworkX",
        "sparse_cugraph_gpu": "Sparse + cuGraph GPU",
    }
    markers = {"naive_python_nx": "o", "sparse_scipy_nx": "s", "sparse_cugraph_gpu": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, task in zip(axes, TASKS):
        sub = df[df["task"] == task]
        for backend, label in backend_labels.items():
            b = sub[(sub["backend"] == backend) & (sub["status"] == "ok")]
            if b.empty:
                continue
            b = b.sort_values("n_papers")
            ax.loglog(b["n_papers"], b["total_sec"], marker=markers[backend], label=label, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of papers")
        ax.set_ylabel("Total time (s)")
        ax.set_title(task.replace("_", " "))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Scale benchmark: construction + Louvain + degree centrality (log-log)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_sizes(value: str) -> list:
    sizes = [int(v) for v in value.split(",") if v.strip()]
    if not sizes or any(s <= 0 for s in sizes):
        raise argparse.ArgumentTypeError("--sizes must be a comma-separated list of positive integers")
    return sizes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=parse_sizes, default="10000,50000,100000,250000",
                        help="comma-separated paper counts (default: 10000,50000,100000,250000)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/scale_benchmark"),
                        help="output directory (default: outputs/scale_benchmark)")
    parser.add_argument("--mode", choices=("auto", "cpu", "gpu", "both"), default="auto",
                        help="backends to run; auto uses cuGraph GPU when available (default: auto)")
    parser.add_argument("--naive-max-papers", type=int, default=50_000,
                        help="skip pure-Python naive backend above this paper count (default: 50000)")
    args = parser.parse_args(argv)

    df = benchmark_all(args.sizes, args.output_dir, mode=args.mode, naive_max_papers=args.naive_max_papers)
    ok = df[df["status"] == "ok"]
    logger.info("done: %d/%d benchmark rows ok", len(ok), len(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
