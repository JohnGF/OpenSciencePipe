#!/usr/bin/env python3
"""Add the `sparse_scipy_igraph` rows to the paper-4 scale benchmark table.

The synthetic scale table (`tab_scale_benchmark.tex`) reported naive Python,
sparse SciPy + NetworkX, and sparse SciPy + cuGraph. Since igraph is the
pipeline's CPU Louvain default (see `NetworkAnalysis._cpu_louvain_partition`),
the table needs an igraph row at the sizes where the GPU path is benchmarked,
otherwise Table 8 cannot be compared with the B09 table.

This script measures only the two large sizes, writes
`tables/scale_benchmark_igraph.json`, and patches the row into the manuscript
table in place (idempotent: previous igraph rows are removed first). It is a
supplement to `scripts/benchmark_scale_gpu.py`, which now also exposes the
`sparse_scipy_igraph` backend for full runs.

Usage:
    python scripts/benchmark_scale_igraph_rows.py \
        --sizes 100000,250000 \
        --table manuscripts/paper4_opensciencepipe_landmark/tables/tab_scale_benchmark.tex
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from benchmark_scale_gpu import (  # noqa: E402
    TASKS,
    _task_terms,
    generate_synthetic_corpus,
    run_benchmark,
)

BACKEND = "sparse_scipy_igraph"
TASK_LABELS = {"coword": "coword", "author_cocitation": "author cocitation"}
ROW_RE = r"^(?P<task>coword|author cocitation) & \\texttt\{(?P<backend>[^}]*)\} & (?P<papers>[\d,]+) &"


def _fmt_int(value: int) -> str:
    return f"{value:,}"


def _measure(sizes: list[int], naive_max_papers: int = 50_000) -> dict:
    results = {}
    for n_papers in sizes:
        corpus = generate_synthetic_corpus(n_papers)
        for task in TASKS:
            row = run_benchmark(n_papers, task, BACKEND, corpus, naive_max_papers)
            results.setdefault(str(n_papers), {})[task] = {
                key: row[key]
                for key in ("n_nodes", "n_edges", "build_sec", "cluster_sec", "total_sec", "status")
            }
    return results


def _existing_reference_rows(table_text: str) -> dict:
    """Nodes/edges/seconds reported for sparse_scipy_nx, for cross-checking."""
    refs = {}
    for line in table_text.splitlines():
        match = re.match(ROW_RE, line)
        if not match or match.group("backend") != "sparse\\_scipy\\_nx":
            continue
        cells = [cell.strip() for cell in line.rstrip(" \\").split("&")]
        refs[(match.group("task"), int(match.group("papers").replace(",", "")))] = {
            "nodes": int(cells[3].replace(",", "")),
            "edges": int(cells[4].replace(",", "")),
            "total": float(cells[5]),
        }
    return refs


def _row_line(task: str, papers: int, measured: dict) -> str:
    return (
        f"{TASK_LABELS[task]} & \\texttt{{{BACKEND.replace('_', chr(92) + '_')}}} & "
        f"{_fmt_int(papers)} & {_fmt_int(measured['n_nodes'])} & {_fmt_int(measured['n_edges'])} & "
        f"{measured['total_sec']:.3f} & -- \\\\"
    )


def _patch_table(table_path: Path, results: dict) -> None:
    lines = table_path.read_text(encoding="utf-8").splitlines()
    # Drop any previous igraph rows so the script can be re-run.
    lines = [line for line in lines if f"\\texttt{{{BACKEND.replace('_', chr(92) + '_')}}}" not in line]

    for size, tasks in results.items():
        papers = int(size)
        for task, measured in tasks.items():
            new_row = _row_line(task, papers, measured)
            # Insert after the sparse_scipy_nx row for the same task and size, so the
            # CPU backends stay adjacent and the GPU row follows.
            anchor = None
            for i, line in enumerate(lines):
                match = re.match(ROW_RE, line)
                if not match:
                    continue
                if (
                    match.group("task") == TASK_LABELS[task]
                    and match.group("backend") == "sparse\\_scipy\\_nx"
                    and int(match.group("papers").replace(",", "")) == papers
                ):
                    anchor = i
                    break
            if anchor is None:
                raise RuntimeError(f"anchor row not found for task={task} papers={papers}")
            lines.insert(anchor + 1, new_row)

    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="100000,250000")
    parser.add_argument(
        "--table",
        type=Path,
        default=Path("manuscripts/paper4_opensciencepipe_landmark/tables/tab_scale_benchmark.tex"),
    )
    parser.add_argument("--json", type=Path, default=Path("tables/scale_benchmark_igraph.json"))
    args = parser.parse_args(argv)

    sizes = [int(size) for size in args.sizes.split(",")]
    table_text = args.table.read_text(encoding="utf-8")
    references = _existing_reference_rows(table_text)

    results = _measure(sizes)

    # The synthetic corpus is seeded, so nodes and edges must match the published rows.
    for size, tasks in results.items():
        for task, measured in tasks.items():
            ref = references.get((TASK_LABELS[task], int(size)))
            if ref is None:
                continue
            if ref["nodes"] != measured["n_nodes"] or ref["edges"] != measured["n_edges"]:
                raise SystemExit(
                    f"corpus mismatch for {task} @ {size}: "
                    f"published {ref['nodes']}/{ref['edges']}, measured "
                    f"{measured['n_nodes']}/{measured['n_edges']}"
                )
            print(
                f"{task} @ {size}: nodes/edges match published row "
                f"({measured['n_nodes']:,}/{measured['n_edges']:,}); "
                f"nx {ref['total']:.3f}s vs igraph {measured['total_sec']:.3f}s"
            )

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(
            {"backend": BACKEND, "seed": 42, "results": results}, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    _patch_table(args.table, results)
    print(f"wrote {args.json} and patched {args.table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
