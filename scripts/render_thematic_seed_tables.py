#!/usr/bin/env python3
"""Render the paper's thematic comparison from saved five-seed results."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def mean_sd(values, digits=1):
    values = list(values)
    return rf"${mean(values):.{digits}f}\pm{stdev(values):.{digits}f}$"


def render(report, directory):
    benchmarks = report["benchmarks"]
    rows = []
    repeats = list(zip(*(bench["runs"] for bench in benchmarks.values()), strict=True))
    published = sum(bench["published_clusters"] for bench in benchmarks.values())
    for name, result in benchmarks.items():
        runs = result["runs"]
        line = [
            name, str(runs[0]["documents"]), str(result["published_clusters"]),
            mean_sd(run["topics"] for run in runs),
            mean_sd((run["td"] for run in runs), 3),
            mean_sd(run["outlier_pct"] for run in runs),
            mean_sd(run["recovered_clusters"] for run in runs),
            mean_sd(run["lda_published_k"]["recovered_clusters"] for run in runs),
        ]
        rows.append(" & ".join(line) + r" \\")
    table = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Five-seed thematic comparison on shared abstract inputs. Recovery counts "
        r"use one-to-one Jaccard matching at threshold $0.10$. Values are means and sample "
        r"standard deviations over seeds 42--46. LDA uses the published topic count.}",
        r"\label{tab:thematic-seed-rerun}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Benchmark & Abstracts & Published $K$ & BERTopic $K$ & BERTopic TD & Outliers (\%) "
        r"& BERTopic recovery & LDA recovery \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    total_rec = [sum(run["recovered_clusters"] for run in group) for group in repeats]
    total_lda = [sum(run["lda_published_k"]["recovered_clusters"] for run in group) for group in repeats]
    total_topics = [sum(run["topics"] for run in group) for group in repeats]
    ceiling = [
        sum(min(run["topics"], bench["published_clusters"]) for run, bench in zip(group, benchmarks.values(), strict=True))
        for group in repeats
    ]
    flat = [run for group in repeats for run in group]
    values = {
        "SeedRecovery": mean_sd(100 * count / published for count in total_rec),
        "LdaRecovery": mean_sd(100 * count / published for count in total_lda),
        "SeedPrecision": f"{mean(100 * n / k for n, k in zip(total_rec, total_topics, strict=True)):.1f}",
        "LdaPrecision": f"{100 * mean(total_lda) / published:.1f}",
        "SeedCeiling": f"{100 * mean(ceiling) / published:.1f}",
        "SeedDiversity": f"{mean(run['td'] for run in flat):.3f}",
        "LdaDiversity": f"{mean(run['lda_published_k']['td'] for run in flat):.3f}",
        "LdaMatchedDiversity": f"{mean(run['lda_matched_k']['td'] for run in flat if run['lda_matched_k']):.3f}",
        "SeedOverlapRecovery": f"{100 * sum(run['overlap_coefficient_recovered'] for run in flat) / (published * len(repeats)):.1f}",
        "LdaOverlapRecovery": f"{100 * sum(run['lda_published_k']['overlap_coefficient_recovered'] for run in flat) / (published * len(repeats)):.1f}",
        "SeedCoherence": f"{mean(run['npmi'] for run in flat):.3f}",
        "LdaCoherence": f"{mean(run['lda_published_k']['npmi'] for run in flat):.3f}",
        "AblationRecovery": f"{100 * sum(bench['mcl3_seed_42']['recovered_clusters'] for bench in benchmarks.values()) / published:.1f}",
        "AblationOutliers": f"{mean(bench['mcl3_seed_42']['outlier_pct'] for bench in benchmarks.values()):.1f}",
        "AblationDiversity": f"{mean(bench['mcl3_seed_42']['td'] for bench in benchmarks.values()):.3f}",
    }
    subsets = [run["lda_non_outliers"] for run in flat]
    if all(subsets):
        values["LdaNonOutlierRecovery"] = mean_sd(
            100 * sum(run["lda_non_outliers"]["recovered_clusters"] for run in group) / published
            for group in repeats
        )
    else:
        raise ValueError("A non-outlier LDA fit is missing; revise the comparison denominator")
    sensitivity = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Sensitivity of Hungarian recovery counts across similarity measures and minimum cluster sizes. "
        r"The overlap coefficient and Jaccard both use threshold $0.10$. Five-seed columns report means.}",
        r"\label{tab:thematic-seed-sensitivity}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Benchmark & Published $K$ & BERTopic Jaccard & BERTopic overlap & LDA overlap & BERTopic $m_{\mathrm{cl}}=3$ (seed 42) \\",
        r"\midrule",
    ]
    for name, result in benchmarks.items():
        runs = result["runs"]
        values_for_row = [
            name, str(result["published_clusters"]),
            f"{mean(run['recovered_clusters'] for run in runs):.1f}",
            f"{mean(run['overlap_coefficient_recovered'] for run in runs):.1f}",
            f"{mean(run['lda_published_k']['overlap_coefficient_recovered'] for run in runs):.1f}",
            str(result["mcl3_seed_42"]["recovered_clusters"]),
        ]
        sensitivity.append(" & ".join(values_for_row) + r" \\")
    sensitivity.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tab_thematic_seed_sensitivity.tex").write_text(
        "\n".join(sensitivity) + "\n", encoding="utf-8"
    )
    (directory / "tab_thematic_seed_rerun.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    (directory / "thematic_seed_results.tex").write_text(
        "\n".join(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("tables/thematic_seed_stability.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("tables"))
    args = parser.parse_args()
    render(json.loads(args.input.read_text(encoding="utf-8")), args.output_dir)
