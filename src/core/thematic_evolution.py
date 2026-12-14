import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl

from src.core.coword import VALID_NORMALIZATIONS, CoWordAnalyzer

logger = logging.getLogger(__name__)

PERIOD_THEMES_COLUMNS = [
    "period_label",
    "period_idx",
    "cluster",
    "theme_name",
    "size",
    "total_frequency",
    "centrality",
    "density",
    "quadrant",
    "keywords",
]

TRANSITIONS_COLUMNS = [
    "source_period",
    "target_period",
    "source_theme",
    "target_theme",
    "shared_keywords",
    "inclusion_index",
    "jaccard",
    "transition_type",
]

LIFECYCLE_COLUMNS = [
    "period_label",
    "theme_name",
    "status",
    "related_themes",
]

VALID_STATUSES = ("persisting", "split", "merge", "emerged", "disappeared")

QUADRANT_COLORS = {
    "Motor": "#d62728",
    "Basic": "#1f77b4",
    "Niche": "#2ca02c",
    "Emerging/Declining": "#ff7f0e",
}
DEFAULT_THEME_COLOR = "#9467bd"


@dataclass
class ThematicEvolutionResult:
    """Container for keyword thematic evolution outputs across time slices."""

    periods: List[Tuple[int, int]]
    period_themes_df: pd.DataFrame
    transitions_df: pd.DataFrame
    theme_lifecycle_df: pd.DataFrame
    summary: Dict[str, Any] = field(default_factory=dict)


class ThematicEvolutionAnalyzer:
    """Conventional keyword thematic evolution engine (Cobo et al., 2011).

    Runs co-word analysis independently per time slice and links themes
    between consecutive periods via the inclusion index and Jaccard
    similarity of their keyword sets.
    """

    def __init__(
        self,
        min_freq: int = 2,
        normalization: str = "association_strength",
        min_similarity: float = 0.1,
        term_mapping: Optional[Dict[str, str]] = None,
    ) -> None:
        if normalization not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown normalization '{normalization}'. "
                f"Expected one of {VALID_NORMALIZATIONS}."
            )
        self.min_freq = min_freq
        self.normalization = normalization
        self.min_similarity = float(min_similarity)
        self.term_mapping = term_mapping

    def default_periods(
        self, df: pl.DataFrame, year_col: str = "Year", n_periods: int = 3
    ) -> List[Tuple[int, int]]:
        """Compute ``n_periods`` roughly equal-span inclusive (start, end) year tuples."""
        if df is None or df.height == 0 or year_col not in df.columns or n_periods < 1:
            return []
        years = (
            df[year_col]
            .drop_nulls()
            .cast(pl.Float64, strict=False)
            .drop_nulls()
            .to_list()
        )
        if not years:
            return []
        y_min = int(math.floor(min(years)))
        y_max = int(math.ceil(max(years)))
        if y_max < y_min:
            return []
        edges = np.linspace(y_min, y_max + 1, n_periods + 1)
        int_edges = sorted({int(math.floor(e)) for e in edges})
        if int_edges[-1] <= y_max:
            int_edges.append(y_max + 1)
        return [
            (int_edges[i], int_edges[i + 1] - 1) for i in range(len(int_edges) - 1)
        ]

    @staticmethod
    def _period_label(period: Tuple[int, int]) -> str:
        return f"{period[0]}-{period[1]}"

    def _empty_result(self, periods: List[Tuple[int, int]], num_documents: int = 0) -> ThematicEvolutionResult:
        return ThematicEvolutionResult(
            periods=list(periods),
            period_themes_df=pd.DataFrame(columns=PERIOD_THEMES_COLUMNS),
            transitions_df=pd.DataFrame(columns=TRANSITIONS_COLUMNS),
            theme_lifecycle_df=pd.DataFrame(columns=LIFECYCLE_COLUMNS),
            summary={
                "num_documents": num_documents,
                "num_periods": len(periods),
                "period_labels": [self._period_label(p) for p in periods],
                "num_themes_per_period": [0] * len(periods),
                "num_transitions": 0,
                "lifecycle_counts": {s: 0 for s in VALID_STATUSES},
                "min_freq": self.min_freq,
                "normalization": self.normalization,
                "min_similarity": self.min_similarity,
            },
        )

    @staticmethod
    def _theme_keyword_sets(coword_result) -> Dict[str, set]:
        """Map theme_name -> set of member keywords for one period's CoWordResult."""
        sets: Dict[str, set] = {}
        if coword_result.nodes_df is None or coword_result.nodes_df.empty:
            return sets
        for theme_name, group in coword_result.nodes_df.groupby("theme_name"):
            sets[str(theme_name)] = set(str(k) for k in group["keyword"].tolist())
        return sets

    def analyze(
        self,
        df: pl.DataFrame,
        periods: Optional[List[Tuple[int, int]]] = None,
        year_col: str = "Year",
        keyword_col: str = "Author Keywords",
    ) -> ThematicEvolutionResult:
        """Run co-word analysis per period and link themes across consecutive periods."""
        if periods is None:
            periods = self.default_periods(df, year_col=year_col)
        periods = [(int(a), int(b)) for a, b in periods if int(a) <= int(b)]
        if df is None or df.height == 0 or not periods:
            return self._empty_result(periods or [], num_documents=0 if df is None else df.height)

        if year_col not in df.columns:
            logger.warning("Year column '%s' missing; cannot slice periods.", year_col)
            return self._empty_result(periods, num_documents=df.height)

        analyzer = CoWordAnalyzer(
            min_freq=self.min_freq,
            normalization=self.normalization,
            term_mapping=self.term_mapping,
        )

        period_rows: List[Dict[str, Any]] = []
        period_keywords: List[Dict[str, set]] = []
        period_coword = []
        years_series = df[year_col].cast(pl.Float64, strict=False)

        for idx, (start_y, end_y) in enumerate(periods):
            mask = (years_series >= start_y) & (years_series <= end_y)
            sub_df = df.filter(mask)
            coword = analyzer.analyze(sub_df, keyword_col=keyword_col)
            period_coword.append(coword)
            kw_sets = self._theme_keyword_sets(coword)
            period_keywords.append(kw_sets)
            label = self._period_label((start_y, end_y))
            themes = coword.themes_df
            if themes is not None and not themes.empty:
                for _, row in themes.iterrows():
                    theme_name = str(row["theme_name"])
                    kws = kw_sets.get(theme_name, set())
                    period_rows.append(
                        {
                            "period_label": label,
                            "period_idx": idx,
                            "cluster": int(row["cluster"]),
                            "theme_name": theme_name,
                            "size": int(row["size"]),
                            "total_frequency": int(row["total_frequency"]),
                            "centrality": float(row["centrality"]),
                            "density": float(row["density"]),
                            "quadrant": str(row.get("quadrant", "")),
                            "keywords": "; ".join(sorted(kws)),
                        }
                    )

        period_themes_df = (
            pd.DataFrame(period_rows, columns=PERIOD_THEMES_COLUMNS)
            if period_rows
            else pd.DataFrame(columns=PERIOD_THEMES_COLUMNS)
        )

        # Thematic links between consecutive periods.
        transition_rows: List[Dict[str, Any]] = []
        for t in range(len(periods) - 1):
            src_label = self._period_label(periods[t])
            tgt_label = self._period_label(periods[t + 1])
            for theme_a, kw_a in period_keywords[t].items():
                for theme_b, kw_b in period_keywords[t + 1].items():
                    inter = len(kw_a & kw_b)
                    if inter < 1:
                        continue
                    union = len(kw_a | kw_b)
                    denom = min(len(kw_a), len(kw_b))
                    inclusion = inter / denom if denom > 0 else 0.0
                    jaccard = inter / union if union > 0 else 0.0
                    if inclusion < self.min_similarity:
                        continue
                    transition_rows.append(
                        {
                            "source_period": src_label,
                            "target_period": tgt_label,
                            "source_theme": theme_a,
                            "target_theme": theme_b,
                            "shared_keywords": "; ".join(sorted(kw_a & kw_b)),
                            "inclusion_index": float(inclusion),
                            "jaccard": float(jaccard),
                            "transition_type": "",  # filled below
                        }
                    )

        transitions_df = (
            pd.DataFrame(transition_rows, columns=TRANSITIONS_COLUMNS)
            if transition_rows
            else pd.DataFrame(columns=TRANSITIONS_COLUMNS)
        )

        # Lifecycle classification.
        lifecycle_rows: List[Dict[str, Any]] = []
        out_counts: Dict[Tuple[str, str], int] = {}
        in_counts: Dict[Tuple[str, str], int] = {}
        out_targets: Dict[Tuple[str, str], List[str]] = {}
        in_sources: Dict[Tuple[str, str], List[str]] = {}
        if not transitions_df.empty:
            for _, tr in transitions_df.iterrows():
                sk = (tr["source_period"], tr["source_theme"])
                tk = (tr["target_period"], tr["target_theme"])
                out_counts[sk] = out_counts.get(sk, 0) + 1
                in_counts[tk] = in_counts.get(tk, 0) + 1
                out_targets.setdefault(sk, []).append(str(tr["target_theme"]))
                in_sources.setdefault(tk, []).append(str(tr["source_theme"]))

            # Per-edge transition type from endpoint degrees.
            typed = []
            for _, tr in transitions_df.iterrows():
                sk = (tr["source_period"], tr["source_theme"])
                tk = (tr["target_period"], tr["target_theme"])
                if out_counts.get(sk, 0) >= 2:
                    ttype = "split"
                elif in_counts.get(tk, 0) >= 2:
                    ttype = "merge"
                else:
                    ttype = "persisting"
                typed.append(ttype)
            transitions_df = transitions_df.assign(transition_type=typed)

        n_periods = len(periods)
        for idx, period in enumerate(periods):
            label = self._period_label(period)
            has_next = idx < n_periods - 1
            has_prev = idx > 0
            theme_names = sorted(period_keywords[idx].keys())
            for theme_name in theme_names:
                outgoing = out_counts.get((label, theme_name), 0)
                incoming = in_counts.get((label, theme_name), 0)
                if has_next and outgoing == 0:
                    status = "disappeared"
                elif has_prev and incoming == 0:
                    status = "emerged"
                elif outgoing >= 2:
                    status = "split"
                elif incoming >= 2:
                    status = "merge"
                elif incoming == 0 and outgoing == 0:
                    status = "emerged" if idx == 0 else "disappeared"
                else:
                    status = "persisting"
                related = out_targets.get((label, theme_name)) or in_sources.get((label, theme_name)) or []
                lifecycle_rows.append(
                    {
                        "period_label": label,
                        "theme_name": theme_name,
                        "status": status,
                        "related_themes": "; ".join(sorted(set(related))),
                    }
                )

        lifecycle_df = (
            pd.DataFrame(lifecycle_rows, columns=LIFECYCLE_COLUMNS)
            if lifecycle_rows
            else pd.DataFrame(columns=LIFECYCLE_COLUMNS)
        )

        lifecycle_counts = {s: 0 for s in VALID_STATUSES}
        if not lifecycle_df.empty:
            for status, count in lifecycle_df["status"].value_counts().items():
                lifecycle_counts[str(status)] = int(count)

        num_themes_per_period = [
            int(len(period_keywords[i])) for i in range(len(periods))
        ]
        summary = {
            "num_documents": int(df.height),
            "num_periods": len(periods),
            "period_labels": [self._period_label(p) for p in periods],
            "num_themes_per_period": num_themes_per_period,
            "num_transitions": int(len(transitions_df)),
            "lifecycle_counts": lifecycle_counts,
            "min_freq": self.min_freq,
            "normalization": self.normalization,
            "min_similarity": self.min_similarity,
        }

        return ThematicEvolutionResult(
            periods=list(periods),
            period_themes_df=period_themes_df,
            transitions_df=transitions_df,
            theme_lifecycle_df=lifecycle_df,
            summary=summary,
        )


def plot_keyword_thematic_evolution(
    result: ThematicEvolutionResult,
    save_path: Optional[str] = None,
    title: str = "Keyword Thematic Evolution",
):
    """Render an alluvial/flow diagram of themes across periods.

    Columns are periods, boxes are themes (sized by total frequency, colored
    by quadrant), and ribbons between consecutive periods have width
    proportional to the inclusion index of the transition.
    """
    periods = result.periods
    themes_df = result.period_themes_df
    transitions_df = result.transitions_df

    if themes_df is None or themes_df.empty or not periods:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No thematic data available",
            ha="center",
            va="center",
            fontsize=13,
            transform=ax.transAxes,
        )
        ax.set_title(title)
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            if save_path.endswith(".pdf"):
                fig.savefig(save_path.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
        return fig

    n_periods = len(periods)
    fig, ax = plt.subplots(figsize=(max(9, 3.2 * n_periods), 8))

    box_width = 0.7
    x_coords = {i: i * 3.0 for i in range(n_periods)}
    box_pos: Dict[Tuple[int, str], Tuple[float, float, float, str]] = {}

    # Stack theme boxes per period, height proportional to total_frequency.
    for idx in range(n_periods):
        sub = themes_df[themes_df["period_idx"] == idx].sort_values(
            ["total_frequency", "theme_name"], ascending=[False, True]
        )
        if sub.empty:
            continue
        total_freq = float(sub["total_frequency"].sum()) or 1.0
        y_cursor = 0.0
        for _, row in sub.iterrows():
            height = max(0.6, (float(row["total_frequency"]) / total_freq) * 6.0)
            color = QUADRANT_COLORS.get(str(row["quadrant"]), DEFAULT_THEME_COLOR)
            x = x_coords[idx]
            rect = plt.Rectangle(
                (x - box_width / 2, y_cursor),
                box_width,
                height,
                facecolor=color,
                edgecolor="black",
                alpha=0.85,
                zorder=3,
            )
            ax.add_patch(rect)
            label = str(row["theme_name"])
            if len(label) > 22:
                label = label[:21] + "..."
            ax.text(
                x,
                y_cursor + height / 2,
                f"{label}\n(n={int(row['total_frequency'])})",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white",
                zorder=4,
            )
            box_pos[(idx, str(row["theme_name"]))] = (x, y_cursor, height, color)
            y_cursor += height + 0.45
        ax.text(
            x_coords[idx],
            y_cursor + 0.35,
            result.summary.get("period_labels", [f"P{i}" for i in range(n_periods)])[idx]
            if idx < len(result.summary.get("period_labels", []))
            else f"Period {idx}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    # Status badges next to boxes.
    if result.theme_lifecycle_df is not None and not result.theme_lifecycle_df.empty:
        label_to_period = dict(zip(themes_df["theme_name"], themes_df["period_idx"]))
        for _, lc in result.theme_lifecycle_df.iterrows():
            key = (int(label_to_period.get(lc["theme_name"], -1)), str(lc["theme_name"]))
            if key not in box_pos:
                continue
            x, y, h, _ = box_pos[key]
            ax.text(
                x + box_width / 2 + 0.08,
                y + h / 2,
                f"[{lc['status']}]",
                ha="left",
                va="center",
                fontsize=7,
                style="italic",
                color="#444444",
                zorder=4,
            )

    # Ribbons between consecutive periods, width proportional to inclusion_index.
    if transitions_df is not None and not transitions_df.empty:
        out_offset: Dict[Tuple[int, str], float] = {}
        in_offset: Dict[Tuple[int, str], float] = {}
        period_idx_of_label = {
            result.summary.get("period_labels", [f"P{i}" for i in range(n_periods)])[i]: i
            for i in range(n_periods)
        }
        for _, tr in transitions_df.iterrows():
            src_idx = period_idx_of_label.get(tr["source_period"])
            tgt_idx = period_idx_of_label.get(tr["target_period"])
            if src_idx is None or tgt_idx is None:
                continue
            sk = (src_idx, str(tr["source_theme"]))
            tk = (tgt_idx, str(tr["target_theme"]))
            if sk not in box_pos or tk not in box_pos:
                continue
            x1, y1, h1, color = box_pos[sk]
            x2, y2, h2, _ = box_pos[tk]
            inclusion = float(tr["inclusion_index"])
            w_src = max(0.06, h1 * inclusion)
            w_tgt = max(0.06, h2 * inclusion)
            y_src = y1 + out_offset.get(sk, 0.0)
            y_tgt = y2 + in_offset.get(tk, 0.0)
            out_offset[sk] = y_src - y1 + w_src
            in_offset[tk] = y_tgt - y2 + w_tgt

            xa, xb = x1 + box_width / 2, x2 - box_width / 2
            xs = np.linspace(xa, xb, 60)
            t = (xs - xa) / max(xb - xa, 1e-9)
            curve = 0.5 - 0.5 * np.cos(np.pi * t)
            y_top = (y_src + w_src) + ((y_tgt + w_tgt) - (y_src + w_src)) * curve
            y_bot = y_src + (y_tgt - y_src) * curve
            ax.fill_between(xs, y_bot, y_top, color=color, alpha=0.35, zorder=2)

    ax.set_xlim(-1.2, (n_periods - 1) * 3.0 + 1.6)
    ax.set_ylim(bottom=-0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        if save_path.endswith(".pdf"):
            fig.savefig(save_path.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    return fig
