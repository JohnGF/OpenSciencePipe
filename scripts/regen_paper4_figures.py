#!/usr/bin/env python3
"""Regenerate the paper-4 illustrative figures at publication size.

The manuscript is typeset in the single-column Springer Nature template, whose
text block is 131 mm (371 pt, 5.15 in) wide. Figures drawn on a 7.5 in or 16 in
canvas are therefore shrunk at inclusion, which pushes 8-11 pt labels below
Springer's 8-12 pt guidance at final size.

This script draws the three affected figures so that the *saved* page is 371 pt
wide -- i.e. 1:1 at a `width=\\textwidth` inclusion. The canvas size is found by
iteration because `savefig(bbox_inches="tight")` grows the page when long tick
labels or colour bars stick out beyond the canvas. Nothing about the plotted
quantities changes; only the canvas size, the co-citation label count and the
output paths differ from `src/core/viz.py`.

Usage:
    python scripts/regen_paper4_figures.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Callable

import pandas as pd

from src.core.temporal_delta import TemporalDeltaAnalysis
from src.core.viz import Visualization

OUT_DIR = "manuscripts/paper4_opensciencepipe_landmark/figures"
# Keyword abbreviations so the delta chart stays readable at 131 mm without
# truncating or collapsing distinct keywords onto the same label.
KEYWORD_LABELS = {
    "brain-computer interface": "BCI",
    "bci competition iv-2a": "BCI competition IV-2a",
    "eeg decoding": "EEG decoding",
    "motor imagery classification": "MI classification",
    "independent component analysis": "ICA",
    "linear discriminant analysis": "LDA",
    "near-infrared spectroscopy": "fNIRS spectroscopy",
}

TARGET_WIDTH_PT = 371.0  # 131 mm text block of the sn-jnl single-column setup
TOLERANCE_PT = 6.0


def _pdf_width_pt(path: str) -> float | None:
    try:
        out = subprocess.run(["pdfinfo", path], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    match = re.search(r"Page size:\s+([\d.]+)\s+x\s+([\d.]+)", out)
    return float(match.group(1)) if match else None


def _fit_width(
    draw: Callable[[tuple], None],
    name: str,
    start: tuple,
    max_iterations: int = 4,
) -> tuple:
    """Draw with successive canvas sizes until the saved page is TARGET_WIDTH_PT."""
    path = os.path.join(OUT_DIR, f"{name}.pdf")
    figsize = start
    for _ in range(max_iterations):
        draw(figsize)
        width = _pdf_width_pt(path)
        if width is None:
            break
        if abs(width - TARGET_WIDTH_PT) <= TOLERANCE_PT:
            break
        factor = TARGET_WIDTH_PT / width
        figsize = (figsize[0] * factor, figsize[1] * factor)
    width = _pdf_width_pt(path)
    print(f"{name}: canvas {figsize[0]:.2f}x{figsize[1]:.2f} in -> page {width:.0f} pt")
    return figsize


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    viz = Visualization()

    papers = pd.read_csv(
        "outputs/music_imagery_bci/data/publication_dataset.csv", low_memory=False
    )

    def draw_matrix(figsize: tuple) -> None:
        viz.plot_method_application_matrix(
            papers,
            save_path=os.path.join(OUT_DIR, "method_application_matrix.pdf"),
            figsize=figsize,
            abbreviate_labels=True,
            title="Method vs Application Field",
            title_fontsize=9,
            axis_fontsize=8,
            tick_fontsize=8,
            annot_fontsize=8,
            xtick_rotation=45,
        )

    _fit_width(draw_matrix, "method_application_matrix", (5.15, 3.5))

    records = []
    for idx, row in papers.dropna(subset=["Author Keywords", "Year"]).iterrows():
        paper_id = row.get("DOI", row.get("Title", idx))
        for keyword in str(row["Author Keywords"]).split(";"):
            keyword = re.sub(r"\s*\([^)]*\)", "", keyword.strip().lower()).strip()
            if keyword and keyword not in ["key", "lock", "nan", "none"]:
                records.append(
                    {"Keyword": keyword, "Year": int(row["Year"]), "Paper_ID": paper_id}
                )
    deltas = TemporalDeltaAnalysis().compute_temporal_deltas(
        pd.DataFrame(records),
        category_col="Keyword",
        year_col="Year",
        paper_id_col="Paper_ID",
    )

    def draw_delta(figsize: tuple) -> None:
        viz.plot_temporal_delta_shifts(
            deltas,
            title_suffix="Research Focus Areas",
            save_path=os.path.join(OUT_DIR, "temporal_delta_shifts.pdf"),
            figsize=figsize,
            top_k=6,
            label_map=KEYWORD_LABELS,
            title="Temporal Shift in Research Focus",
            title_fontsize=9,
            axis_fontsize=8,
            tick_fontsize=8,
            value_fontsize=8,
            xlim_padding=0.30,
        )

    _fit_width(draw_delta, "temporal_delta_shifts", (5.15, 3.6))

    results_dir = "outputs/pipeline_results_37k"
    cocitations = pd.read_csv(f"{results_dir}/data/network_cocitations.csv")
    title_map = json.load(open(f"{results_dir}/data/openalex_title_cache.json"))

    def draw_cocitation(figsize: tuple) -> None:
        # 12 co-cited references with 12 labels stay legible at 131 mm; the
        # previous top_n=30 / label-everything version is unreadable at that size.
        viz.plot_cocitation_network(
            cocitations,
            top_n=12,
            title_map=title_map,
            save_path=os.path.join(OUT_DIR, "cocitation_graph.pdf"),
            figsize=figsize,
            max_labels=12,
            title="Co-Citation Network (Top References)",
            title_fontsize=9,
            label_fontsize=8,
        )

    _fit_width(draw_cocitation, "cocitation_graph", (5.15, 4.0))

    print(f"Regenerated figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
