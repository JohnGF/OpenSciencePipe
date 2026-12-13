"""Reference Publication Year Spectroscopy (RPYS) analysis and plotting."""

from __future__ import annotations

import logging
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PAREN_YEAR_RE = re.compile(r"\(\s*(\d{4})[a-zA-Z]?\s*\)")
_TOKEN_YEAR_RE = re.compile(r"(?<![A-Za-z0-9\-/])(\d{4})(?![A-Za-z0-9\-/])")
_REF_SPLIT_RE = re.compile(r"[;\n|]+")


@dataclass
class RPYSResult:
    """Container for Reference Publication Year Spectroscopy outputs."""

    yearly_df: pd.DataFrame
    peaks_df: pd.DataFrame
    summary: Dict[str, Any] = field(default_factory=dict)


class RPYSAnalyzer:
    """Computes Reference Publication Year Spectroscopy (Marx et al., 2014)."""

    def __init__(
        self,
        min_year: int = 1800,
        max_year: Optional[int] = None,
        peak_zscore: float = 1.5,
    ):
        self.min_year = int(min_year)
        self.max_year = int(max_year) if max_year is not None else (date.today().year + 1)
        self.peak_zscore = float(peak_zscore)

    def _is_plausible_year(self, year: int) -> bool:
        return self.min_year <= year <= self.max_year

    def _extract_year_from_ref(self, ref_text: str) -> Optional[int]:
        for match in _PAREN_YEAR_RE.finditer(ref_text):
            year = int(match.group(1))
            if self._is_plausible_year(year):
                return year

        for match in _TOKEN_YEAR_RE.finditer(ref_text):
            year = int(match.group(1))
            if self._is_plausible_year(year):
                return year

        return None

    def extract_reference_years(
        self,
        df: pd.DataFrame,
        references_col: str = "References",
    ) -> List[Tuple[int, str]]:
        """Extracts (year, reference_text) pairs from a corpus DataFrame."""
        if df is None or df.empty or references_col not in df.columns:
            return []

        extracted: List[Tuple[int, str]] = []
        for raw_val in df[references_col].tolist():
            if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
                continue

            if isinstance(raw_val, (list, tuple, np.ndarray)):
                candidates = [str(item).strip() for item in raw_val]
            else:
                raw_str = str(raw_val).strip()
                if not raw_str or raw_str.lower() == "nan":
                    continue
                candidates = [part.strip() for part in _REF_SPLIT_RE.split(raw_str)]

            for ref_text in candidates:
                if not ref_text:
                    continue
                year = self._extract_year_from_ref(ref_text)
                if year is not None:
                    extracted.append((year, ref_text))

        return extracted

    def analyze(
        self,
        df: pd.DataFrame,
        references_col: str = "References",
        top_n_peaks: int = 10,
    ) -> RPYSResult:
        """Runs RPYS analysis: yearly counts, 5-yr centered median, deviation, and peaks."""
        yearly_cols = ["year", "ref_count", "median_5yr", "deviation", "is_peak"]
        peaks_cols = ["year", "ref_count", "deviation", "top_references"]

        extracted = self.extract_reference_years(df, references_col=references_col)
        if not extracted:
            return RPYSResult(
                yearly_df=pd.DataFrame(columns=yearly_cols),
                peaks_df=pd.DataFrame(columns=peaks_cols),
                summary={
                    "total_papers": 0 if df is None else int(len(df)),
                    "total_references": 0,
                    "unique_years": 0,
                    "year_min": None,
                    "year_max": None,
                    "num_peaks": 0,
                    "top_peak_year": None,
                    "top_peak_deviation": 0.0,
                },
            )

        year_counts: Counter[int] = Counter()
        refs_by_year: Dict[int, Counter[str]] = defaultdict(Counter)
        for year, ref_text in extracted:
            year_counts[year] += 1
            refs_by_year[year][ref_text] += 1

        min_found = min(year_counts)
        max_found = max(year_counts)
        all_years = list(range(min_found, max_found + 1))
        counts = [int(year_counts.get(y, 0)) for y in all_years]

        yearly_df = pd.DataFrame({"year": all_years, "ref_count": counts})
        yearly_df["median_5yr"] = (
            yearly_df["ref_count"]
            .rolling(window=5, center=True, min_periods=1)
            .median()
            .astype(float)
        )
        yearly_df["deviation"] = (
            yearly_df["ref_count"].astype(float) - yearly_df["median_5yr"]
        )

        devs = yearly_df["deviation"].to_numpy(dtype=float)
        n_years = len(devs)
        local_max = np.zeros(n_years, dtype=bool)
        for i in range(n_years):
            if devs[i] <= 0:
                continue
            left_ok = i == 0 or devs[i] >= devs[i - 1]
            right_ok = i == n_years - 1 or devs[i] >= devs[i + 1]
            strictly_above_neighbor = (
                n_years == 1
                or (i > 0 and devs[i] > devs[i - 1])
                or (i < n_years - 1 and devs[i] > devs[i + 1])
            )
            local_max[i] = left_ok and right_ok and strictly_above_neighbor

        pos_devs = devs[devs > 0]
        if len(pos_devs) > 0:
            mean_pos = float(np.mean(pos_devs))
            std_pos = float(np.std(pos_devs, ddof=0)) if len(pos_devs) > 1 else 0.0
            threshold = mean_pos + self.peak_zscore * std_pos
            z_peaks = (devs > 0) & (devs >= threshold)
            is_peak = (devs > 0) & (local_max | z_peaks)
            if not np.any(is_peak):
                top_idx = np.argsort(-devs)[: max(1, min(top_n_peaks, len(pos_devs)))]
                for idx in top_idx:
                    if devs[idx] > 0:
                        is_peak[idx] = True
        else:
            is_peak = np.zeros(n_years, dtype=bool)

        yearly_df["is_peak"] = is_peak

        peak_rows = yearly_df[yearly_df["is_peak"]].sort_values(
            by=["deviation", "ref_count", "year"],
            ascending=[False, False, True],
        )
        if top_n_peaks > 0:
            peak_rows = peak_rows.head(top_n_peaks)

        peaks_records: List[Dict[str, Any]] = []
        for _, row in peak_rows.iterrows():
            yr = int(row["year"])
            most_common = refs_by_year[yr].most_common(3)
            top_refs_str = "; ".join(f"{ref} ({cnt})" for ref, cnt in most_common)
            peaks_records.append(
                {
                    "year": yr,
                    "ref_count": int(row["ref_count"]),
                    "deviation": float(row["deviation"]),
                    "top_references": top_refs_str,
                }
            )

        peaks_df = pd.DataFrame(peaks_records, columns=peaks_cols)

        top_peak_year = int(peaks_df.iloc[0]["year"]) if not peaks_df.empty else None
        top_peak_dev = float(peaks_df.iloc[0]["deviation"]) if not peaks_df.empty else 0.0

        summary = {
            "total_papers": int(len(df)),
            "total_references": int(len(extracted)),
            "unique_years": int(len(year_counts)),
            "year_min": int(min_found),
            "year_max": int(max_found),
            "num_peaks": int(len(peaks_df)),
            "top_peak_year": top_peak_year,
            "top_peak_deviation": top_peak_dev,
        }
        return RPYSResult(yearly_df=yearly_df, peaks_df=peaks_df, summary=summary)


def plot_rpys(
    result: RPYSResult,
    save_path: Optional[str] = None,
    title: str = "Reference Publication Year Spectroscopy (RPYS)",
) -> plt.Figure:
    """Plots RPYS reference counts and 5-year median deviation with peak annotations."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    if result is None or result.yearly_df is None or result.yearly_df.empty:
        ax.text(
            0.5,
            0.5,
            "No reference year data available for RPYS.",
            ha="center",
            va="center",
            fontsize=11,
            color="#555555",
            transform=ax.transAxes,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_axis_off()
    else:
        ydf = result.yearly_df
        years = ydf["year"].to_numpy()
        counts = ydf["ref_count"].to_numpy(dtype=float)
        deviations = ydf["deviation"].to_numpy(dtype=float)

        ax.bar(
            years,
            counts,
            color="#9ecae1",
            edgecolor="#3182bd",
            linewidth=0.5,
            alpha=0.75,
            label="Reference count",
            zorder=2,
        )
        ax.plot(
            years,
            deviations,
            color="#d95f02",
            linewidth=1.8,
            marker="o",
            markersize=3,
            label="5-year median deviation",
            zorder=3,
        )
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8, zorder=1)

        if result.peaks_df is not None and not result.peaks_df.empty:
            top_peaks = result.peaks_df.head(8)
            y_span = max(float(np.max(counts) - np.min(deviations)), 1.0)
            for _, prow in top_peaks.iterrows():
                pyr = int(prow["year"])
                pdev = float(prow["deviation"])
                ax.scatter([pyr], [pdev], color="#b2182b", s=36, zorder=4)
                ax.annotate(
                    str(pyr),
                    xy=(pyr, pdev),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#7f0000",
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        fc="white",
                        ec="none",
                        alpha=0.7,
                    ),
                )
            ax.set_ylim(bottom=min(float(np.min(deviations)) - 0.08 * y_span, -0.5))

        ax.set_xlabel("Reference Publication Year", fontsize=11)
        ax.set_ylabel("Count / Deviation from 5-Year Median", fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        if save_path.lower().endswith(".pdf"):
            png_path = save_path[:-4] + ".png"
            fig.savefig(png_path, dpi=300, bbox_inches="tight")

    return fig
