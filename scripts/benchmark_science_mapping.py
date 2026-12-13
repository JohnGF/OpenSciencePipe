#!/usr/bin/env python3
"""Science-Mapping Benchmark Evaluation CLI.

Runs the deterministic synthetic scientometric benchmark across all analyzers,
inspects the published per-tool benchmark JSONs, and writes:
  - data/science_mapping_benchmark_summary.csv
  - data/published_tool_benchmarks.csv
  - tables/tab_tool_comparison.tex
  - tables/tab_science_mapping_benchmark.tex
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.benchmark_eval import (
    export_benchmark_summary_table,
    inspect_published_tool_benchmarks,
    run_synthetic_scientometric_benchmark,
)
from src.core.exporters.tool_comparison_exporter import export_tool_comparison_table


def main() -> int:
    parser = argparse.ArgumentParser(description="Science-mapping benchmark evaluation suite")
    parser.add_argument("--output-dir", default=".", help="Base output directory (default: repo root)")
    parser.add_argument("--benchmarks-dir", default="data/benchmarks", help="Directory with published tool benchmark JSONs")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.output_dir, "data"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "tables"), exist_ok=True)

    bench_df = run_synthetic_scientometric_benchmark()
    summary_csv = os.path.join(args.output_dir, "data", "science_mapping_benchmark_summary.csv")
    bench_df.to_csv(summary_csv, index=False)
    print(bench_df.to_string(index=False))
    print(f"\nWrote {summary_csv}")

    pub_df = inspect_published_tool_benchmarks(args.benchmarks_dir)
    pub_csv = os.path.join(args.output_dir, "data", "published_tool_benchmarks.csv")
    pub_df.to_csv(pub_csv, index=False)
    print(f"Wrote {pub_csv} ({len(pub_df)} published tool benchmarks)")

    tool_tex = export_tool_comparison_table(args.output_dir, force=True)
    print(f"Wrote {tool_tex}")

    bench_tex = export_benchmark_summary_table(args.output_dir, bench_df, force=True)
    print(f"Wrote {bench_tex}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
