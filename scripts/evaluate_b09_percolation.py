#!/usr/bin/env python3
"""Measure connectivity retained at minimum co-citation weights on B09."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core.citations import CitationsAnalysis


def connectivity(label, rows, columns, node_count):
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=bool), (rows, columns)), shape=(node_count, node_count)
    )
    _, membership = connected_components(adjacency, directed=False)
    active = (np.bincount(rows, minlength=node_count) + np.bincount(columns, minlength=node_count)) > 0
    sizes = np.bincount(membership[active])
    largest = int(sizes.max(initial=0))
    return {
        "rule": label, "edges": len(rows), "active_nodes": int(active.sum()),
        "active_components": int(np.count_nonzero(sizes)), "largest_component": largest,
        "largest_component_pct_active": 100 * largest / max(1, int(active.sum())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/paper3_clean_corpus.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "tables/b09_cocitation_percolation.tsv")
    args = parser.parse_args()
    corpus = pd.read_csv(args.corpus, usecols=["Title", "DOI", "References", "Authors", "Year"])
    references = CitationsAnalysis().extract_references_df(corpus).drop_duplicates(["source", "destination"])
    sources, unique_sources = pd.factorize(references["source"])
    destinations, unique_destinations = pd.factorize(references["destination"])
    incidence = sparse.csr_matrix(
        (np.ones(len(sources), dtype=np.int64), (sources, destinations)),
        shape=(len(unique_sources), len(unique_destinations)),
    )
    graph = sparse.triu(incidence.T @ incidence, k=1, format="coo")
    if (len(corpus), len(unique_destinations), graph.nnz) != (57601, 492225, 42152839):
        raise ValueError("Expected the frozen B09 corpus and its full co-citation graph")
    results = []
    for threshold in (1, 2, 3, 5, 10, 20, 50):
        keep = graph.data >= threshold
        results.append(connectivity(
            f"min_weight_{threshold}", graph.row[keep], graph.col[keep], graph.shape[0]
        ))
    preview = pd.Series(graph.data).nlargest(60).index.to_numpy()
    results.append(connectivity("top_60_edges", graph.row[preview], graph.col[preview], graph.shape[0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
