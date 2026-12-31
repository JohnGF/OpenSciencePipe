#!/usr/bin/env python3
"""Fair real-graph Louvain benchmark: VOSviewer CWTS Java vs igraph vs NetworkX on B09.

Enforces:
- Exact frozen B09 co-authorship graph (57,601 records, 118,338 nodes, 569,295 edges, SHA-256 checked)
- Same quality function (Newman-Girvan Modularity), algorithm (Louvain), and resolution (1.0)
- Same modularity evaluator (nx.community.modularity on the identical weighted graph) for ALL tools
- Measured no-op JVM startup baseline reported alongside VOSviewer subprocess times
- 1 warm-up + N timed repeats per backend (default: 10)
"""

import argparse
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_b09_full_graph_benchmark import load_graph, FROZEN_IDS_SHA256

EXPECTED_EDGES_SHA256 = "8250aea389261c1e500c88046823914dd87ad1d0a45f0b5815f9ef292f0686eb"
VOSVIEWER_JAR = ROOT / "tools" / "vosviewer" / "VOSviewer.jar"
SEED = 42
REPEATS = 10


def measure_jvm_startup(repeats: int) -> list[float]:
    cmd = ["java", "-cp", str(VOSVIEWER_JAR), "-version"]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    times = []
    for _ in range(repeats):
        t0 = perf_counter()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        times.append(perf_counter() - t0)
    return times


def eval_partition(labels: dict[int, int], graph, reference_vec):
    import networkx as nx
    import numpy as np
    from sklearn.metrics import normalized_mutual_info_score

    if set(labels) != set(graph):
        raise ValueError(f"Partition covers {len(labels)} nodes, expected {len(graph)}")
    communities = {}
    for node, label in labels.items():
        communities.setdefault(label, set()).add(node)
    vec = np.fromiter((labels[n] for n in range(len(graph))), dtype=np.int64)
    q = nx.community.modularity(graph, communities.values(), weight="weight")
    nmi = float(normalized_mutual_info_score(reference_vec, vec))
    return len(communities), float(q), nmi


def run_vosviewer_once(edges_tsv: Path, out_tsv: Path, seed: int) -> tuple[float, dict[int, int], float | None, float | None]:
    cmd = [
        "java",
        "-cp",
        str(VOSVIEWER_JAR),
        "nl.cwts.networkanalysis.run.RunNetworkClustering",
        "-q", "Modularity",
        "-a", "Louvain",
        "-r", "1.0",
        "-s", "1",
        "-i", "10",
        "-w",
        "--seed", str(seed),
        "-o", str(out_tsv),
        str(edges_tsv),
    ]
    t0 = perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall = perf_counter() - t0

    # Parse any reported quality/timing from stdout if present
    stdout = proc.stdout + "\n" + proc.stderr
    m_q = re.search(r"Quality function value:\s*([0-9.eE+-]+)", stdout)
    cwts_q = float(m_q.group(1)) if m_q else None
    m_t = re.search(r"Running time:\s*([0-9.]+)\s*seconds", stdout)
    cwts_t = float(m_t.group(1)) if m_t else None

    labels = {}
    with out_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                labels[int(parts[0])] = int(parts[1])
    return wall, labels, cwts_q, cwts_t


def summarize(samples: list[dict], key: str) -> dict:
    vals = [s[key] for s in samples if s.get(key) is not None]
    if not vals:
        return {"mean": None, "sd": None}
    return {
        "mean": statistics.mean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "paper3_clean_corpus.csv")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--json", type=Path, default=ROOT / "tables" / "b09_vosviewer_benchmark.json")
    args = parser.parse_args()

    if not VOSVIEWER_JAR.is_file():
        raise FileNotFoundError(f"Missing {VOSVIEWER_JAR}")

    import igraph as ig
    import networkx as nx
    import numpy as np

    print("Loading frozen B09 co-authorship graph...", flush=True)
    indexed, graph_meta = load_graph(args.corpus)
    if graph_meta["weighted_edges_sha256"] != EXPECTED_EDGES_SHA256:
        raise ValueError(
            f"Edge hash mismatch: got {graph_meta['weighted_edges_sha256']}, "
            f"expected {EXPECTED_EDGES_SHA256}"
        )
    print(f"Verified B09: {graph_meta['nodes']:,} nodes, {graph_meta['edges']:,} edges", flush=True)

    # Build NetworkX graph
    g_nx = nx.Graph()
    g_nx.add_nodes_from(range(graph_meta["nodes"]))
    g_nx.add_weighted_edges_from(
        zip(indexed["source"].tolist(), indexed["destination"].tolist(), indexed["weight"].tolist())
    )

    # Build igraph graph
    g_ig = ig.Graph(
        n=graph_meta["nodes"],
        edges=list(zip(indexed["source"].tolist(), indexed["destination"].tolist())),
        directed=False,
    )
    g_ig.es["weight"] = indexed["weight"].tolist()

    # Measure JVM startup baseline
    print(f"Measuring JVM startup baseline ({args.repeats} runs)...", flush=True)
    jvm_times = measure_jvm_startup(args.repeats)
    jvm_mean = statistics.mean(jvm_times)
    jvm_sd = statistics.stdev(jvm_times) if len(jvm_times) > 1 else 0.0
    print(f"  JVM startup: {jvm_mean:.4f} +/- {jvm_sd:.4f} s", flush=True)

    # 1. NetworkX Louvain (reference partition)
    print(f"Running NetworkX Louvain (1 warm-up + {args.repeats} repeats)...", flush=True)
    nx.community.louvain_communities(g_nx, weight="weight", resolution=1.0, seed=SEED)
    nx_samples = []
    ref_vec = None
    for i in range(args.repeats):
        t0 = perf_counter()
        comms = nx.community.louvain_communities(g_nx, weight="weight", resolution=1.0, seed=SEED)
        elapsed = perf_counter() - t0
        labels = {n: cid for cid, c in enumerate(comms) for n in c}
        if ref_vec is None:
            ref_vec = np.fromiter((labels[n] for n in range(graph_meta["nodes"])), dtype=np.int64)
        k, q, nmi = eval_partition(labels, g_nx, ref_vec)
        nx_samples.append({"louvain_seconds": elapsed, "communities": k, "modularity": q, "nmi_vs_nx": nmi})
    print(f"  NetworkX: {statistics.mean(s['louvain_seconds'] for s in nx_samples):.4f} s, Q={statistics.mean(s['modularity'] for s in nx_samples):.4f}", flush=True)

    # 2. igraph Louvain
    print(f"Running igraph Louvain (1 warm-up + {args.repeats} repeats)...", flush=True)
    random.seed(SEED)
    g_ig.community_multilevel(weights="weight", resolution=1.0)
    ig_samples = []
    for i in range(args.repeats):
        random.seed(SEED)
        t0 = perf_counter()
        part = g_ig.community_multilevel(weights="weight", resolution=1.0)
        elapsed = perf_counter() - t0
        labels = {n: cid for n, cid in enumerate(part.membership)}
        k, q, nmi = eval_partition(labels, g_nx, ref_vec)
        ig_samples.append({"louvain_seconds": elapsed, "communities": k, "modularity": q, "nmi_vs_nx": nmi})
    print(f"  igraph:   {statistics.mean(s['louvain_seconds'] for s in ig_samples):.4f} s, Q={statistics.mean(s['modularity'] for s in ig_samples):.4f}, NMI={statistics.mean(s['nmi_vs_nx'] for s in ig_samples):.4f}", flush=True)

    # 3. VOSviewer CWTS Java (RunNetworkClustering -q Modularity -a Louvain -r 1.0 -w --seed 42)
    print(f"Running VOSviewer CWTS Java on B09 (1 warm-up + {args.repeats} repeats)...", flush=True)
    vos_samples = []
    with tempfile.TemporaryDirectory(prefix="b09_vosviewer_") as tmpdir:
        tmp = Path(tmpdir)
        edges_tsv = tmp / "b09_edges.tsv"
        out_tsv = tmp / "b09_clusters.tsv"
        with edges_tsv.open("w", encoding="utf-8") as f:
            for u, v, w in zip(indexed["source"].tolist(), indexed["destination"].tolist(), indexed["weight"].tolist()):
                f.write(f"{u}\t{v}\t{w}\n")

        # Warm-up
        run_vosviewer_once(edges_tsv, out_tsv, SEED)
        for i in range(args.repeats):
            wall, labels, cwts_q, cwts_t = run_vosviewer_once(edges_tsv, out_tsv, SEED)
            k, q, nmi = eval_partition(labels, g_nx, ref_vec)
            vos_samples.append({
                "subprocess_seconds": wall,
                "subprocess_minus_jvm_seconds": wall - jvm_mean,
                "cwts_reported_seconds": cwts_t,
                "cwts_reported_quality": cwts_q,
                "communities": k,
                "modularity": q,
                "nmi_vs_nx": nmi,
            })
    print(
        f"  VOSviewer subprocess: {statistics.mean(s['subprocess_seconds'] for s in vos_samples):.4f} s "
        f"(minus JVM: {statistics.mean(s['subprocess_minus_jvm_seconds'] for s in vos_samples):.4f} s), "
        f"Q={statistics.mean(s['modularity'] for s in vos_samples):.4f}, "
        f"NMI={statistics.mean(s['nmi_vs_nx'] for s in vos_samples):.4f}",
        flush=True,
    )

    # Record Java version
    java_ver = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[0]

    result = {
        "graph": graph_meta,
        "protocol": {
            "warmups_per_backend": 1,
            "repetitions": args.repeats,
            "seed": SEED,
            "quality_function": "Newman-Girvan Modularity (recomputed identically with nx.community.modularity)",
            "resolution": 1.0,
            "vosviewer_command": "RunNetworkClustering -q Modularity -a Louvain -r 1.0 -s 1 -i 10 -w --seed 42",
        },
        "environment": {
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
            "networkx": nx.__version__,
            "igraph": ig.__version__,
            "java": java_ver,
        },
        "jvm_startup_baseline": {
            "mean_seconds": jvm_mean,
            "sd_seconds": jvm_sd,
            "samples_seconds": jvm_times,
        },
        "backends": {
            "networkx.community.louvain_communities": {
                "mean_seconds": summarize(nx_samples, "louvain_seconds")["mean"],
                "sd_seconds": summarize(nx_samples, "louvain_seconds")["sd"],
                "mean_modularity": summarize(nx_samples, "modularity")["mean"],
                "mean_nmi_vs_nx": summarize(nx_samples, "nmi_vs_nx")["mean"],
                "samples": nx_samples,
            },
            "igraph.community_multilevel": {
                "mean_seconds": summarize(ig_samples, "louvain_seconds")["mean"],
                "sd_seconds": summarize(ig_samples, "louvain_seconds")["sd"],
                "mean_modularity": summarize(ig_samples, "modularity")["mean"],
                "mean_nmi_vs_nx": summarize(ig_samples, "nmi_vs_nx")["mean"],
                "samples": ig_samples,
            },
            "vosviewer_cwts_java_louvain": {
                "mean_subprocess_seconds": summarize(vos_samples, "subprocess_seconds")["mean"],
                "sd_subprocess_seconds": summarize(vos_samples, "subprocess_seconds")["sd"],
                "mean_minus_jvm_seconds": summarize(vos_samples, "subprocess_minus_jvm_seconds")["mean"],
                "mean_cwts_reported_seconds": summarize(vos_samples, "cwts_reported_seconds")["mean"],
                "mean_cwts_reported_quality": summarize(vos_samples, "cwts_reported_quality")["mean"],
                "mean_modularity": summarize(vos_samples, "modularity")["mean"],
                "mean_nmi_vs_nx": summarize(vos_samples, "nmi_vs_nx")["mean"],
                "samples": vos_samples,
            },
        },
    }

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
