"""Invoke one native graph constructor on anonymous bibliographic inputs."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter


def osp_constructor(mode):
    if mode == "references":
        import pandas as pd
        from src.core.citations import CitationsAnalysis

        analyzer = CitationsAnalysis()

        def prepare(rows):
            return pd.DataFrame(
                [(str(index), ref, "", 2020)
                 for index, row in enumerate(rows)
                 for ref in row["CR"].split(";") if ref],
                columns=["source", "destination", "authors", "year"],
            )

        def construct(references):
            edges, _ = analyzer.calculate_co_citation(references)
            columns = ["cited_1", "cited_2", "co_citation_count"]
            return edges[columns].itertuples(index=False, name=None)

        return prepare, construct

    import polars as pl
    from src.core.network import NetworkAnalysis

    network = NetworkAnalysis(use_gpu=False)

    def prepare(rows):
        return pl.DataFrame({
            "DOI": [str(index) for index in range(len(rows))],
            "Authors": [row["AU"] for row in rows],
        })

    def construct(papers):
        edges, _ = network.prepare_co_authorship_graph(papers)
        return ((a.upper(), b.upper(), weight) for a, b, weight in edges.itertuples(index=False, name=None))

    return prepare, construct


def pybiblionet_edges(rows, mode):
    from pybiblionet.openalex.core import create_citation_graph, create_coauthorship_graph

    if mode == "direct":
        articles = {
            f"SOURCE{index:04d}": {
                "outgoing_citations": [{"id": ref} for ref in row["CR"].split(";") if ref]
            }
            for index, row in enumerate(rows[:24])
        }
        graph = create_citation_graph(articles, base_set=True)
        return [(a, b, "") for a, b in graph.edges()]

    articles = {
        str(index): {
            "authorships": [{"author": {"id": author}} for author in row["AU"].split(";") if author]
        }
        for index, row in enumerate(rows)
    }
    graph = create_coauthorship_graph(articles, base_set=False)
    return [(a, b, attributes.get("weight", "")) for a, b, attributes in graph.edges(data=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("references", "authors", "direct"))
    parser.add_argument("--tool", choices=("osp", "pybiblionet"), required=True)
    args = parser.parse_args()
    if args.tool == "osp":
        prepare, construct = osp_constructor(args.mode)
    else:
        def prepare(rows):
            return rows

        def construct(rows):
            return pybiblionet_edges(rows, args.mode)

    start = perf_counter()
    with args.input.open(newline="") as file:
        data = prepare(list(csv.DictReader(file, delimiter="\t")))
    imported = perf_counter()
    edges = construct(data)
    constructed = perf_counter()
    if args.mode != "direct":
        edges = [(min(a, b), max(a, b), weight) for a, b, weight in edges]
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["source", "target", "weight"])
        writer.writerows(sorted(edges))
    finished = perf_counter()
    print(json.dumps({
        "import_s": imported - start,
        "construct_s": constructed - imported,
        "export_s": finished - constructed,
        "version": version("pybiblionet") if args.tool == "pybiblionet" else None,
    }))


if __name__ == "__main__":
    main()
