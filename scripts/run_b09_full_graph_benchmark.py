#!/usr/bin/env python3
"""Benchmark weighted Louvain on the frozen B09 corpus.

Run from the repository root in an environment with the pipeline dependencies
and RAPIDS (cuDF, cuGraph, CuPy). Use --cpu-only for a clearly marked partial run.
"""

import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
FROZEN_IDS_SHA256 = "52e6978dc9b6dac6d8867bc6d8ed52c3e98e66fc7422bb1273e1ea1ce1116553"
REPEATS = 10
SEED = 42


def load_graph(corpus_path):
    import pandas as pd
    import polars as pl

    from src.core.network import NetworkAnalysis

    corpus = pl.read_csv(
        corpus_path, columns=["DOI", "Title", "Authors", "Affiliations"], infer_schema_length=0
    )
    ids = sorted(
        ("doi", doi) if doi else ("title", title)
        for doi, title in corpus.select("DOI", "Title").iter_rows()
    )
    serialized_ids = json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()
    id_hash = hashlib.sha256(serialized_ids).hexdigest()
    if len(corpus) != 57_601 or id_hash != FROZEN_IDS_SHA256:
        raise ValueError(f"{corpus_path} does not match the frozen B09 records ({len(corpus)=}, {id_hash=})")

    start = perf_counter()
    edges, _ = NetworkAnalysis(use_gpu=False).prepare_co_authorship_graph(corpus)
    nodes = sorted(set(edges["source"]) | set(edges["destination"])) if not edges.empty else []
    if (len(nodes), len(edges)) != (118_338, 569_295):
        raise ValueError(f"Expected 118,338 nodes and 569,295 edges, got {len(nodes):,} and {len(edges):,}")
    node_ids = {name: index for index, name in enumerate(nodes)}
    indexed = pd.DataFrame({
        "source": edges["source"].map(node_ids).astype("int32"),
        "destination": edges["destination"].map(node_ids).astype("int32"),
        "weight": edges["weight"].astype("float64"),
    }).sort_values(["source", "destination"], ignore_index=True)
    construction_seconds = perf_counter() - start
    metadata = {
        "documents": len(corpus),
        "nodes": len(nodes),
        "edges": len(edges),
        "record_ids_sha256": id_hash,
        "weighted_edges_sha256": hashlib.sha256(indexed.to_csv(index=False).encode()).hexdigest(),
        "coauthorship_construction_seconds": construction_seconds,
    }
    return indexed, metadata


def benchmark(name, run, decode, graph, reference, prepare=lambda: None, sync=lambda: None):
    import networkx as nx
    import numpy as np
    from sklearn.metrics import normalized_mutual_info_score

    print(f"Running {name}", flush=True)
    prepare()
    run()
    sync()
    samples = []
    for _ in range(REPEATS):
        prepare()
        start = perf_counter()
        partition = run()
        sync()
        elapsed = perf_counter() - start
        start = perf_counter()
        labels = decode(partition)
        decoding_seconds = perf_counter() - start
        if set(labels) != set(graph):
            raise ValueError(f"{name} returned a partition that does not cover the graph")
        if reference is None:
            reference = labels
        communities = {}
        for node, label in labels.items():
            communities.setdefault(label, set()).add(node)
        order = range(len(graph))
        samples.append({
            "louvain_seconds": elapsed,
            "partition_decode_seconds": decoding_seconds,
            "communities": len(communities),
            "modularity": nx.community.modularity(graph, communities.values(), weight="weight"),
            "nmi": normalized_mutual_info_score(
                np.fromiter((reference[node] for node in order), dtype=np.int64),
                np.fromiter((labels[node] for node in order), dtype=np.int64),
            ),
        })
    times = [sample["louvain_seconds"] for sample in samples]
    mean_seconds = statistics.mean(times)
    print(f"{name}: {mean_seconds:.4f} s mean over {REPEATS} runs", flush=True)
    return {
        "mean_seconds": mean_seconds,
        "sd_seconds": statistics.stdev(times),
        "mean_modularity": statistics.mean(sample["modularity"] for sample in samples),
        "mean_nmi": statistics.mean(sample["nmi"] for sample in samples),
        "samples": samples,
    }, reference


def benchmark_gpu(edges, graph, reference):
    import cudf
    import cugraph
    import cupy as cp

    runtime = cp.cuda.runtime
    sync = runtime.deviceSynchronize
    sync()

    def used_device_bytes():
        free, total = runtime.memGetInfo()
        return total - free

    before = used_device_bytes()
    start = perf_counter()
    gpu_edges = cudf.from_pandas(edges)
    sync()
    upload_seconds = perf_counter() - start
    start = perf_counter()
    gpu_graph = cugraph.Graph(directed=False)
    gpu_graph.from_cudf_edgelist(
        gpu_edges, source="source", destination="destination", edge_attr="weight", renumber=False
    )
    sync()
    construction_seconds = perf_counter() - start
    after_construction = used_device_bytes()
    if (gpu_graph.number_of_vertices(), gpu_graph.number_of_edges()) != (
        graph.number_of_nodes(), graph.number_of_edges()
    ):
        raise ValueError("cuGraph graph size differs from the host graph")

    def decode(result):
        partition, _ = result
        host = partition.to_pandas()
        if len(host) != len(graph):
            raise ValueError("cuGraph returned an unexpected partition size")
        return dict(zip(host["vertex"], host["partition"]))

    result, _ = benchmark(
        "cugraph.louvain", lambda: cugraph.louvain(gpu_graph, resolution=1.0),
        decode, graph, reference, sync=sync,
    )
    result.update({
        "edge_upload_seconds": upload_seconds,
        "graph_construction_seconds": construction_seconds,
        "device_wide_used_vram_bytes": {
            "before_upload": before,
            "after_construction": after_construction,
            "after_benchmark": used_device_bytes(),
        },
        "cudf_version": cudf.__version__,
        "cugraph_version": cugraph.__version__,
        "cupy_version": cp.__version__,
        "cuda_runtime_version": runtime.runtimeGetVersion(),
        "cuda_driver_api_version": runtime.driverGetVersion(),
        "gpu_model": runtime.getDeviceProperties(runtime.getDevice())["name"].decode(),
        "driver_inventory": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines(),
    })
    return result


def write_results(report, json_path, table_path):
    rows = []
    for name, result in report["backends"].items():
        if result.get("status") == "skipped":
            rows.append(fr"\texttt{{{name}}} & \multicolumn{{4}}{{l}}{{GPU run pending}} " + r"\\")
            continue
        tex_name = name.replace("_", r"\_")
        rows.append(
            fr"\texttt{{{tex_name}}} & "
            fr"{result['mean_seconds']:.4f} $\pm$ {result['sd_seconds']:.4f} & "
            f"{result['mean_modularity']:.4f} & {result['mean_nmi']:.4f} & "
            + (f"{result['edge_upload_seconds']:.4f}" if "edge_upload_seconds" in result else "--")
            + r" \\"
        )
    table = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Weighted Louvain on B09 (118,338 nodes and 569,295 edges). "
        r"Times exclude graph construction and partition decoding. Means and sample standard deviations "
        r"use ten runs after one warm-up. NMI uses the first timed NetworkX partition as reference.}",
        r"\label{tab:b09-scalability}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Implementation & Louvain (s) & Mean $Q$ & Mean NMI & Upload (s) \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\end{table}",
    ]
    for path, content in (
        (json_path, json.dumps(report, indent=2, allow_nan=False)),
        (table_path, "\n".join(table)),
    ):
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary_path = Path(directory) / path.name
            temporary_path.write_text(content + "\n", encoding="utf-8")
            temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/paper3_clean_corpus.csv")
    parser.add_argument("--json", type=Path, default=ROOT / "tables/b09_full_graph_benchmark.json")
    parser.add_argument("--table", type=Path, default=ROOT / "tables/tab_b09_scalability.tex")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.json.resolve() == args.table.resolve():
        parser.error("--json and --table must point to separate files")
    for path in (args.json, args.table):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent):
            pass

    sys.path.insert(0, str(ROOT))
    import community
    import igraph
    import networkx as nx

    if not args.cpu_only:
        import cudf
        import cugraph
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            parser.error("CUDA device unavailable. Use --cpu-only to generate partial results.")

    edges, metadata = load_graph(args.corpus)
    print(f"Graph verified: {metadata['nodes']:,} nodes, {metadata['edges']:,} edges", flush=True)
    start = perf_counter()
    graph = nx.from_pandas_edgelist(
        edges, source="source", target="destination", edge_attr="weight"
    )
    metadata["networkx_construction_seconds"] = perf_counter() - start

    def decode_networkx(groups):
        return {node: label for label, group in enumerate(groups) for node in group}

    backends = {}
    backends["networkx.community.louvain_communities"], reference = benchmark(
        "networkx.community.louvain_communities",
        lambda: nx.community.louvain_communities(graph, weight="weight", seed=SEED, backend="networkx"),
        decode_networkx, graph, None,
    )
    backends["community.best_partition"], _ = benchmark(
        "community.best_partition",
        lambda: community.best_partition(graph, weight="weight", random_state=SEED),
        lambda partition: partition, graph, reference,
    )

    start = perf_counter()
    ig_graph = igraph.Graph(
        n=len(graph), edges=list(edges[["source", "destination"]].itertuples(index=False, name=None)),
        directed=False, edge_attrs={"weight": edges["weight"].tolist()},
    )
    metadata["igraph_construction_seconds"] = perf_counter() - start
    backends["igraph.community_multilevel"], _ = benchmark(
        "igraph.community_multilevel",
        lambda: ig_graph.community_multilevel(weights="weight", resolution=1.0),
        lambda partition: dict(enumerate(partition.membership)),
        graph, reference, prepare=lambda: igraph.set_random_number_generator(random.Random(SEED)),
    )
    backends["cugraph.louvain"] = (
        {"status": "skipped", "reason": "--cpu-only"}
        if args.cpu_only else benchmark_gpu(edges, graph, reference)
    )
    write_results({
        "graph": metadata,
        "protocol": {
            "warmups_per_backend": 1,
            "repetitions": REPEATS,
            "cpu_seed": SEED,
            "gpu_seed": "cuGraph default",
            "resolution": 1.0,
            "nmi_reference": "first timed networkx.community.louvain_communities partition",
            "timing_scope": "Louvain on a resident graph, excluding construction and partition decoding",
            "vram_scope": "Device-wide snapshots including allocator caches and other processes",
        },
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "networkx": nx.__version__,
            "python_louvain": community.__version__,
            "igraph": igraph.__version__,
        },
        "backends": backends,
    }, args.json, args.table)


if __name__ == "__main__":
    main()
