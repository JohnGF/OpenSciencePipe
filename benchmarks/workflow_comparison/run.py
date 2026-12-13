"""Reproduce the comparison using existing, isolated tool environments."""

import argparse
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_edges(path, weighted):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    edges = {(r["source"], r["target"]): int(r["weight"]) if weighted else r["weight"] for r in rows}
    if len(edges) != len(rows):
        raise RuntimeError(f"Duplicate edges in {path}")
    return edges


def input_lists(path, column):
    with path.open(newline="") as file:
        return [r[column].split(";") for r in csv.DictReader(file, delimiter="\t")]


def compare(args, directory):
    references = HERE / "references.tsv"
    authors = HERE / "authors.tsv"
    native = HERE / "construct_network.py"
    commands = {
        "OpenSciencePipe": [sys.executable, str(native)],
        "bibliometrix": [args.rscript, str(HERE / "construct_network.R")],
        "pyBiblioNet": [args.pybiblionet_python, str(native)],
    }
    environment = {
        **os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "LC_ALL": "C",
    }

    def run(name, fixture, mode):
        output = directory / f"{name}-{mode}.csv"
        command = [*commands[name], str(fixture), str(output), mode]
        if name != "bibliometrix":
            command += ["--tool", "osp" if name == "OpenSciencePipe" else "pybiblionet"]
        start = perf_counter()
        proc = subprocess.run(command, cwd=REPO, env=environment, capture_output=True, text=True)
        wall = perf_counter() - start
        if proc.returncode:
            raise RuntimeError(f"{name} exited with {proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        row["process_wall_s"] = wall
        return output, row

    timings = {name: [] for name in ("OpenSciencePipe", "bibliometrix")}
    hashes = set()
    for repeat in range(args.repeats + 1):
        order = list(timings)
        if repeat % 2:
            order.reverse()
        for name in order:
            output, measured = run(name, references, "references")
            hashes.add(digest(output))
            if repeat:
                timings[name].append(measured)
    ref_count = len(read_edges(output, weighted=True))
    if len(hashes) != 1 or ref_count != 395936:
        raise RuntimeError(f"Co-citation mismatch: {ref_count} edges and {len(hashes)} distinct output hashes")

    collab = {name: run(name, authors, "authors")[0] for name in commands}
    osp = read_edges(collab["OpenSciencePipe"], weighted=True)
    bib = read_edges(collab["bibliometrix"], weighted=True)
    py = read_edges(collab["pyBiblioNet"], weighted=False)
    if len(osp) != 3860 or osp != bib or osp.keys() != py.keys():
        raise RuntimeError(f"Co-authorship mismatch: {len(osp)}, {len(bib)}, {len(py)}")
    expected = {pair for group in input_lists(authors, "AU") for pair in combinations(sorted(set(group)), 2)}
    if osp.keys() != expected or any(py.values()):
        raise RuntimeError("Unexpected co-author pairs or pyBiblioNet weight fields")

    direct_path, direct_timing = run("pyBiblioNet", references, "direct")
    direct = read_edges(direct_path, weighted=False)
    expected_direct = {
        (f"SOURCE{index:04d}", ref)
        for index, refs in enumerate(input_lists(references, "CR")[:24]) for ref in refs if ref
    }
    if direct.keys() != expected_direct or len(direct) != 1178:
        raise RuntimeError("pyBiblioNet's direct citations differ from the input links")

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "inputs_sha256": {p.name: digest(p) for p in (references, authors)},
        "co_citation_edges": ref_count,
        "co_citation_output_sha256": hashes.pop(),
        "co_author_pairs": len(osp),
        "weighted_pairs_above_one": sum(weight > 1 for weight in osp.values()),
        "pybiblionet_weighted_coauthor_pairs": sum(bool(weight) for weight in py.values()),
        "pybiblionet_direct_edges": len(direct),
        "versions": {
            "bibliometrix": timings["bibliometrix"][0]["version"],
            "pybiblionet": direct_timing["version"],
        },
        "runs": timings,
        "median_seconds": {
            name: {key: median(r[key] for r in rows) for key in
                   ("import_s", "construct_s", "export_s", "process_wall_s")}
            for name, rows in timings.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default="Rscript", help="Rscript with bibliometrix installed")
    parser.add_argument("--pybiblionet-python", required=True, help="Python with pyBiblioNet installed")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    with tempfile.TemporaryDirectory(prefix="osp-workflow-") as work:
        report = compare(args, Path(work))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
