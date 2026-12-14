"""Head-to-head benchmark: OpenSciencePipe (CPU & cuGraph GPU) vs. VOSviewer CWTS Java Engine.

Runs VOSviewer's official CWTS NetworkAnalysis clustering engine
(`nl.cwts.networkanalysis.run.RunNetworkClustering` from `tools/vosviewer/VOSviewer.jar`)
against OpenSciencePipe's NetworkX CPU and cuGraph GPU backends on the exact same
co-word and author co-citation networks across 10k-250k papers.

Outputs:
- <output_dir>/data/vosviewer_head_to_head.csv
- <output_dir>/tables/tab_vosviewer_head_to_head.tex
- <output_dir>/figures/Figure_vosviewer_head_to_head.pdf (+ .png)
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_scale_gpu import (
    _build_csr,
    _coo_upper_edges,
    _task_terms,
    generate_synthetic_corpus,
)
from src.core.gpu_graph_utils import is_cugraph_available

DEFAULT_VOSVIEWER_JAR = str(REPO_ROOT / "tools" / "vosviewer" / "VOSviewer.jar")


def _write_tsv_edgelist(edges: List[Tuple[int, int, float]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for u, v, w in edges:
            if u != v:
                a, b = (u, v) if u < v else (v, u)
                f.write(f"{a}\t{b}\t{w:.6f}\n")


def run_vosviewer_clustering(
    edges: List[Tuple[int, int, float]],
    n_nodes: int,
    jar_path: str = DEFAULT_VOSVIEWER_JAR,
    java_heap: str = "4000m",
    seed: int = 42,
) -> Tuple[Dict[int, int], float, float, int]:
    """Run VOSviewer's CWTS RunNetworkClustering (Louvain, Modularity) on an undirected edge list."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        _write_tsv_edgelist(edges, tmp_path)
        cmd = [
            "java",
            f"-Xmx{java_heap}",
            "-cp",
            jar_path,
            "nl.cwts.networkanalysis.run.RunNetworkClustering",
            "-q",
            "Modularity",
            "-a",
            "Louvain",
            "--seed",
            str(seed),
            tmp_path,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed = time.perf_counter() - t0

        labels: Dict[int, int] = {}
        for line in proc.stdout.splitlines():
            parts = line.strip().split("\t")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                labels[int(parts[0])] = int(parts[1])

        mod_match = re.search(r"Quality function equals ([0-9eE.+\-]+)\.", proc.stderr)
        modularity = float(mod_match.group(1)) if mod_match else float("nan")
        n_clusters = len(set(labels.values())) if labels else 0
        return labels, elapsed, modularity, n_clusters
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def run_nx_louvain(
    edges: List[Tuple[int, int, float]],
    n_nodes: int,
    seed: int = 42,
) -> Tuple[Dict[int, int], float, float, int]:
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_weighted_edges_from(edges, weight="weight")
    t0 = time.perf_counter()
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    elapsed = time.perf_counter() - t0
    labels = {int(n): cid for cid, comm in enumerate(comms) for n in comm}
    mod = float(nx.community.modularity(G, comms, weight="weight")) if G.number_of_edges() > 0 else 0.0
    return labels, elapsed, mod, len(comms)


def run_cugraph_louvain_via_container(
    edges: List[Tuple[int, int, float]],
    n_nodes: int,
    container_name: str = "biblio-dev",
) -> Optional[Tuple[Dict[int, int], float, float, int]]:
    """Run cuGraph Louvain either directly (if RAPIDS installed) or via biblio-dev container."""
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", dir="/tmp", delete=False) as tmp_in:
        in_path = tmp_in.name
    out_path = in_path + ".out.tsv"
    try:
        _write_tsv_edgelist(edges, in_path)
        py_code = (
            "import time, cudf, cugraph, pandas as pd\n"
            f"df = pd.read_csv('{in_path}', sep='\\t', header=None, names=['src','dst','w'])\n"
            "t0 = time.perf_counter()\n"
            "gdf = cudf.from_pandas(df)\n"
            "G = cugraph.Graph()\n"
            "G.from_cudf_edgelist(gdf, source='src', destination='dst', edge_attr='w')\n"
            "parts, mod = cugraph.louvain(G)\n"
            "dt = time.perf_counter() - t0\n"
            f"parts.to_pandas().to_csv('{out_path}', sep='\\t', index=False)\n"
            "print(f'RESULT\\t{dt:.6f}\\t{float(mod):.6f}')\n"
        )
        if is_cugraph_available():
            proc = subprocess.run([sys.executable, "-c", py_code], capture_output=True, text=True, check=True)
        else:
            # Check if container is running and can read /tmp via copy
            check = subprocess.run(["podman", "ps", "--format", "{{.Names}}"], capture_output=True, text=True)
            if container_name not in check.stdout.splitlines():
                return None
            subprocess.run(["podman", "cp", in_path, f"{container_name}:{in_path}"], check=True, capture_output=True)
            proc = subprocess.run(
                ["podman", "exec", container_name, "python", "-c", py_code],
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(["podman", "cp", f"{container_name}:{out_path}", out_path], check=True, capture_output=True)

        elapsed, mod = 0.0, float("nan")
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT\t"):
                _, dt_s, mod_s = line.split("\t")
                elapsed, mod = float(dt_s), float(mod_s)
        out_df = pd.read_csv(out_path, sep="\t")
        labels = {int(r["vertex"]): int(r["partition"]) for _, r in out_df.iterrows()}
        return labels, elapsed, mod, len(set(labels.values()))
    except Exception:
        return None
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)


def compute_agreement(ref_labels: Dict[int, int], other_labels: Dict[int, int]) -> Tuple[float, float]:
    common = sorted(set(ref_labels) & set(other_labels))
    if len(common) < 2:
        return float("nan"), float("nan")
    y_ref = [ref_labels[k] for k in common]
    y_oth = [other_labels[k] for k in common]
    return float(adjusted_rand_score(y_ref, y_oth)), float(normalized_mutual_info_score(y_ref, y_oth))


def run_benchmark(
    sizes: List[int],
    jar_path: str = DEFAULT_VOSVIEWER_JAR,
    output_dir: str = ".scratch/vosviewer_h2h",
) -> pd.DataFrame:
    if not os.path.exists(jar_path):
        raise FileNotFoundError(f"VOSviewer.jar not found at {jar_path}")

    rows = []
    for n_papers in sizes:
        corpus = generate_synthetic_corpus(n_papers)
        for task in ("coword", "author_cocitation"):
            paper_terms, n_terms = _task_terms(corpus, task)
            X = _build_csr(paper_terms, n_terms)
            cooc = (X.T @ X).tocoo()
            edges_df = _coo_upper_edges(cooc)
            # Re-index active vertices 0..n_nodes-1 for VOSviewer 0-indexed TSV requirement
            active = np.unique(np.concatenate([edges_df["source"].to_numpy(), edges_df["destination"].to_numpy()]))
            remap = np.full(n_terms, -1, dtype=np.int64)
            remap[active] = np.arange(len(active), dtype=np.int64)
            n_nodes = len(active)
            edges = list(zip(
                remap[edges_df["source"].to_numpy()].tolist(),
                remap[edges_df["destination"].to_numpy()].tolist(),
                edges_df["weight"].astype(float).tolist(),
            ))

            vos_labels, vos_t, vos_mod, vos_k = run_vosviewer_clustering(edges, n_nodes, jar_path=jar_path)
            nx_labels, nx_t, nx_mod, nx_k = run_nx_louvain(edges, n_nodes)
            nx_ari, nx_nmi = compute_agreement(vos_labels, nx_labels)

            rows.append({
                "n_papers": n_papers, "task": task, "backend": "VOSviewer (CWTS Java)",
                "n_nodes": n_nodes, "n_edges": len(edges), "cluster_sec": round(vos_t, 4),
                "modularity": round(vos_mod, 4), "n_clusters": vos_k,
                "ari_vs_vosviewer": 1.0, "nmi_vs_vosviewer": 1.0,
            })
            rows.append({
                "n_papers": n_papers, "task": task, "backend": "OpenSciencePipe (CPU NetworkX)",
                "n_nodes": n_nodes, "n_edges": len(edges), "cluster_sec": round(nx_t, 4),
                "modularity": round(nx_mod, 4), "n_clusters": nx_k,
                "ari_vs_vosviewer": round(nx_ari, 4), "nmi_vs_vosviewer": round(nx_nmi, 4),
            })

            gpu_res = run_cugraph_louvain_via_container(edges, n_nodes)
            if gpu_res is not None:
                gpu_labels, gpu_t, gpu_mod, gpu_k = gpu_res
                gpu_ari, gpu_nmi = compute_agreement(vos_labels, gpu_labels)
                rows.append({
                    "n_papers": n_papers, "task": task, "backend": "OpenSciencePipe (GPU cuGraph)",
                    "n_nodes": n_nodes, "n_edges": len(edges), "cluster_sec": round(gpu_t, 4),
                    "modularity": round(gpu_mod, 4), "n_clusters": gpu_k,
                    "ari_vs_vosviewer": round(gpu_ari, 4), "nmi_vs_vosviewer": round(gpu_nmi, 4),
                })

    res_df = pd.DataFrame(rows)
    write_outputs(res_df, output_dir)
    return res_df


def write_outputs(df: pd.DataFrame, output_dir: str) -> None:
    data_dir = Path(output_dir) / "data"
    tables_dir = Path(output_dir) / "tables"
    figs_dir = Path(output_dir) / "figures"
    for d in (data_dir, tables_dir, figs_dir):
        d.mkdir(parents=True, exist_ok=True)

    df.to_csv(data_dir / "vosviewer_head_to_head.csv", index=False)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Head-to-Head Clustering Benchmark: VOSviewer CWTS Java Engine vs.\ OpenSciencePipe (CPU \& GPU cuGraph)}",
        r"\label{tab:vosviewer_h2h}",
        r"\begin{tabular}{rlrrrrrr}",
        r"\toprule",
        r"Papers & Task & Nodes & Edges & Backend & Time (s) & Modularity & ARI / NMI vs.\ VOSviewer \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        task_lbl = "Co-Word" if r["task"] == "coword" else "Author Co-Cit."
        ari_nmi = "--" if "VOSviewer" in r["backend"] else f"{r['ari_vs_vosviewer']:.3f} / {r['nmi_vs_vosviewer']:.3f}"
        lines.append(
            f"{int(r['n_papers']):,} & {task_lbl} & {int(r['n_nodes']):,} & {int(r['n_edges']):,} & "
            f"{r['backend'].replace('&', r'\\&')} & {r['cluster_sec']:.3f} & {r['modularity']:.4f} & {ari_nmi} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (tables_dir / "tab_vosviewer_head_to_head.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, task, title in [(axes[0], "coword", "Co-Word Network"), (axes[1], "author_cocitation", "Author Co-Citation")]:
        sub = df[df["task"] == task]
        for backend, grp in sub.groupby("backend"):
            grp = grp.sort_values("n_papers")
            ax.plot(grp["n_papers"], grp["cluster_sec"], marker="o", linewidth=2, label=backend)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Corpus Size (Papers)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("Clustering Wall-Clock Time (s)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Head-to-Head Clustering Runtime: VOSviewer (CWTS Java) vs. OpenSciencePipe", fontsize=12)
    plt.tight_layout()
    fig.savefig(figs_dir / "Figure_vosviewer_head_to_head.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(figs_dir / "Figure_vosviewer_head_to_head.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Head-to-head benchmark against VOSviewer CWTS Java engine")
    parser.add_argument("--sizes", default="10000,50000,100000,250000")
    parser.add_argument("--jar", default=DEFAULT_VOSVIEWER_JAR)
    parser.add_argument("--output-dir", default=".scratch/vosviewer_h2h")
    args = parser.parse_args()
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    df = run_benchmark(sizes, jar_path=args.jar, output_dir=args.output_dir)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
