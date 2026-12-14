"""Three-Field Plot (3-column Sankey/alluvial) analysis and visualization."""

from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "Authors": ("Author", "authors"),
    "Author Keywords": ("Keywords", "Index Keywords", "keywords"),
    "Source Title": ("Journal", "Venue", "Countries", "Source", "journal", "venue"),
}


@dataclass
class ThreeFieldResult:
    """Container for Three-Field Plot nodes, flows, and summary."""

    left_col: str
    middle_col: str
    right_col: str
    nodes_df: pd.DataFrame
    links_df: pd.DataFrame
    summary: Dict[str, Any] = field(default_factory=dict)


def _split_multi_value(val: Any) -> List[str]:
    """Splits a cell into unique, stripped, non-empty string tokens."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []

    if isinstance(val, (list, tuple, np.ndarray)):
        raw_items = [str(item).strip() for item in val]
    else:
        text = str(val).strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return []
        sep = ";" if ";" in text else ","
        raw_items = [part.strip() for part in text.split(sep)]

    seen = set()
    cleaned: List[str] = []
    for item in raw_items:
        if not item or item.lower() in {"nan", "none", "null"}:
            continue
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _resolve_column(
    df: pd.DataFrame,
    requested: str,
    extra_fallbacks: Sequence[str] = (),
) -> Optional[str]:
    if requested in df.columns:
        return requested
    candidates = list(_DEFAULT_FALLBACKS.get(requested, ())) + list(extra_fallbacks)
    for cand in candidates:
        if cand in df.columns:
            return cand
    lower_map = {str(c).lower(): c for c in df.columns}
    if requested.lower() in lower_map:
        return lower_map[requested.lower()]
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


class ThreeFieldAnalyzer:
    """Builds 3-column co-occurrence flows (left -> middle -> right)."""

    def __init__(self, top_n_per_field: int = 10):
        self.top_n_per_field = max(1, int(top_n_per_field))

    def analyze(
        self,
        df: pd.DataFrame,
        left_col: str = "Authors",
        middle_col: str = "Author Keywords",
        right_col: str = "Source Title",
    ) -> ThreeFieldResult:
        """Computes top items per field and weighted co-occurrence flows."""
        nodes_cols = ["column", "label", "count", "rank"]
        links_cols = ["source_col", "source", "target_col", "target", "weight"]

        if df is None or df.empty:
            return ThreeFieldResult(
                left_col=left_col,
                middle_col=middle_col,
                right_col=right_col,
                nodes_df=pd.DataFrame(columns=nodes_cols),
                links_df=pd.DataFrame(columns=links_cols),
                summary={
                    "total_papers": 0,
                    "num_nodes": 0,
                    "num_links": 0,
                    "total_flow_weight": 0,
                    "left_col": left_col,
                    "middle_col": middle_col,
                    "right_col": right_col,
                },
            )

        resolved_left = _resolve_column(df, left_col)
        resolved_middle = _resolve_column(df, middle_col)
        resolved_right = _resolve_column(
            df,
            right_col,
            extra_fallbacks=("Journal", "Venue", "Countries", "Source"),
        )

        if not resolved_left or not resolved_middle or not resolved_right:
            return ThreeFieldResult(
                left_col=resolved_left or left_col,
                middle_col=resolved_middle or middle_col,
                right_col=resolved_right or right_col,
                nodes_df=pd.DataFrame(columns=nodes_cols),
                links_df=pd.DataFrame(columns=links_cols),
                summary={
                    "total_papers": int(len(df)),
                    "num_nodes": 0,
                    "num_links": 0,
                    "total_flow_weight": 0,
                    "left_col": resolved_left or left_col,
                    "middle_col": resolved_middle or middle_col,
                    "right_col": resolved_right or right_col,
                },
            )

        left_counts: Counter[str] = Counter()
        middle_counts: Counter[str] = Counter()
        right_counts: Counter[str] = Counter()
        row_tokens: List[Tuple[List[str], List[str], List[str]]] = []

        for _, row in df.iterrows():
            l_vals = _split_multi_value(row[resolved_left])
            m_vals = _split_multi_value(row[resolved_middle])
            r_vals = _split_multi_value(row[resolved_right])
            for v in l_vals:
                left_counts[v] += 1
            for v in m_vals:
                middle_counts[v] += 1
            for v in r_vals:
                right_counts[v] += 1
            row_tokens.append((l_vals, m_vals, r_vals))

        def _top_items(counter: Counter[str]) -> List[Tuple[str, int]]:
            ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
            return ordered[: self.top_n_per_field]

        top_left = _top_items(left_counts)
        top_middle = _top_items(middle_counts)
        top_right = _top_items(right_counts)

        top_left_set = {k for k, _ in top_left}
        top_middle_set = {k for k, _ in top_middle}
        top_right_set = {k for k, _ in top_right}

        node_records: List[Dict[str, Any]] = []
        for col_name, items in (
            (resolved_left, top_left),
            (resolved_middle, top_middle),
            (resolved_right, top_right),
        ):
            for rank, (label, cnt) in enumerate(items, start=1):
                node_records.append(
                    {
                        "column": col_name,
                        "label": label,
                        "count": int(cnt),
                        "rank": int(rank),
                    }
                )
        nodes_df = pd.DataFrame(node_records, columns=nodes_cols)

        lm_weights: Counter[Tuple[str, str]] = Counter()
        mr_weights: Counter[Tuple[str, str]] = Counter()
        for l_vals, m_vals, r_vals in row_tokens:
            l_keep = [v for v in l_vals if v in top_left_set]
            m_keep = [v for v in m_vals if v in top_middle_set]
            r_keep = [v for v in r_vals if v in top_right_set]

            for lv in l_keep:
                for mv in m_keep:
                    lm_weights[(lv, mv)] += 1
            for mv in m_keep:
                for rv in r_keep:
                    mr_weights[(mv, rv)] += 1

        link_records: List[Dict[str, Any]] = []
        for (src, tgt), w in lm_weights.items():
            link_records.append(
                {
                    "source_col": resolved_left,
                    "source": src,
                    "target_col": resolved_middle,
                    "target": tgt,
                    "weight": int(w),
                }
            )
        for (src, tgt), w in mr_weights.items():
            link_records.append(
                {
                    "source_col": resolved_middle,
                    "source": src,
                    "target_col": resolved_right,
                    "target": tgt,
                    "weight": int(w),
                }
            )

        links_df = pd.DataFrame(link_records, columns=links_cols)
        if not links_df.empty:
            links_df = links_df.sort_values(
                by=["weight", "source_col", "source", "target"],
                ascending=[False, True, True, True],
            ).reset_index(drop=True)

        summary = {
            "total_papers": int(len(df)),
            "num_nodes": int(len(nodes_df)),
            "num_links": int(len(links_df)),
            "total_flow_weight": int(links_df["weight"].sum()) if not links_df.empty else 0,
            "left_col": resolved_left,
            "middle_col": resolved_middle,
            "right_col": resolved_right,
        }
        return ThreeFieldResult(
            left_col=resolved_left,
            middle_col=resolved_middle,
            right_col=resolved_right,
            nodes_df=nodes_df,
            links_df=links_df,
            summary=summary,
        )


def _truncate_label(label: str, max_len: int = 30) -> str:
    s = str(label)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _draw_ribbon(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y_s0: float,
    y_s1: float,
    y_t0: float,
    y_t1: float,
    color: Any,
    alpha: float = 0.35,
) -> None:
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y_s1),
        (xm, y_s1),
        (xm, y_t1),
        (x1, y_t1),
        (x1, y_t0),
        (xm, y_t0),
        (xm, y_s0),
        (x0, y_s0),
        (x0, y_s1),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.LINETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    patch = PathPatch(
        Path(verts, codes),
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        zorder=2,
    )
    ax.add_patch(patch)


def plot_three_field_sankey(
    result: ThreeFieldResult,
    save_path: Optional[str] = None,
    title: str = "Three-Field Plot",
) -> plt.Figure:
    """Renders a 3-column Matplotlib Sankey/alluvial diagram."""
    fig, ax = plt.subplots(figsize=(13, 7.5))

    if (
        result is None
        or result.nodes_df is None
        or result.nodes_df.empty
        or result.links_df is None
        or result.links_df.empty
    ):
        ax.text(
            0.5,
            0.5,
            "No co-occurrence flow data available for Three-Field Plot.",
            ha="center",
            va="center",
            fontsize=11,
            color="#555555",
            transform=ax.transAxes,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_axis_off()
    else:
        col_names = [result.left_col, result.middle_col, result.right_col]
        col_xs = {result.left_col: 0.0, result.middle_col: 1.0, result.right_col: 2.0}
        bar_w = 0.055

        in_totals: Dict[Tuple[str, str], float] = defaultdict(float)
        out_totals: Dict[Tuple[str, str], float] = defaultdict(float)
        for _, lrow in result.links_df.iterrows():
            w = float(lrow["weight"])
            out_totals[(lrow["source_col"], lrow["source"])] += w
            in_totals[(lrow["target_col"], lrow["target"])] += w

        node_boxes: Dict[Tuple[str, str], Tuple[float, float]] = {}
        node_colors: Dict[Tuple[str, str], Any] = {}
        cmaps = [plt.cm.Blues, plt.cm.Oranges, plt.cm.Greens]

        for col_idx, cname in enumerate(col_names):
            sub = result.nodes_df[result.nodes_df["column"] == cname].sort_values("rank")
            if sub.empty:
                continue
            sizes = []
            for _, nrow in sub.iterrows():
                key = (cname, nrow["label"])
                sz = max(in_totals[key], out_totals[key], float(nrow["count"]), 1.0)
                sizes.append(sz)
            n_nodes = len(sizes)
            gap = 0.018 if n_nodes <= 12 else 0.01
            avail = max(1.0 - gap * (n_nodes - 1), 0.2)
            scale = avail / sum(sizes)

            y_cursor = 1.0
            cmap = cmaps[col_idx % len(cmaps)]
            for idx, ((_, nrow), sz) in enumerate(zip(sub.iterrows(), sizes)):
                h = sz * scale
                y_top = y_cursor
                y_bot = y_top - h
                key = (cname, nrow["label"])
                node_boxes[key] = (y_bot, y_top)
                color_val = 0.78 - 0.38 * (idx / max(n_nodes - 1, 1))
                node_colors[key] = cmap(color_val)
                y_cursor = y_bot - gap

        out_cursors: Dict[Tuple[str, str], float] = {k: v[1] for k, v in node_boxes.items()}
        in_cursors: Dict[Tuple[str, str], float] = {k: v[1] for k, v in node_boxes.items()}

        col_scales: Dict[str, float] = {}
        for cname in col_names:
            sub = result.nodes_df[result.nodes_df["column"] == cname]
            if sub.empty:
                col_scales[cname] = 1.0
                continue
            total_sz = sum(
                max(in_totals[(cname, r["label"])], out_totals[(cname, r["label"])], float(r["count"]), 1.0)
                for _, r in sub.iterrows()
            )
            n_nodes = len(sub)
            gap = 0.018 if n_nodes <= 12 else 0.01
            avail = max(1.0 - gap * (n_nodes - 1), 0.2)
            col_scales[cname] = avail / max(total_sz, 1e-9)

        def _link_sort_key(row: pd.Series) -> Tuple[int, float, float]:
            s_key = (row["source_col"], row["source"])
            t_key = (row["target_col"], row["target"])
            s_y = node_boxes.get(s_key, (0.0, 0.0))[1]
            t_y = node_boxes.get(t_key, (0.0, 0.0))[1]
            stage = 0 if row["source_col"] == result.left_col else 1
            return (stage, -s_y, -t_y)

        sorted_links = sorted(
            [row for _, row in result.links_df.iterrows()],
            key=_link_sort_key,
        )

        for lrow in sorted_links:
            s_key = (lrow["source_col"], lrow["source"])
            t_key = (lrow["target_col"], lrow["target"])
            if s_key not in node_boxes or t_key not in node_boxes:
                continue
            w = float(lrow["weight"])
            hs = w * col_scales[lrow["source_col"]]
            ht = w * col_scales[lrow["target_col"]]

            y_s1 = out_cursors[s_key]
            y_s0 = y_s1 - hs
            out_cursors[s_key] = y_s0

            y_t1 = in_cursors[t_key]
            y_t0 = y_t1 - ht
            in_cursors[t_key] = y_t0

            x0 = col_xs[lrow["source_col"]] + bar_w * 0.5
            x1 = col_xs[lrow["target_col"]] - bar_w * 0.5
            _draw_ribbon(
                ax,
                x0=x0,
                x1=x1,
                y_s0=y_s0,
                y_s1=y_s1,
                y_t0=y_t0,
                y_t1=y_t1,
                color=node_colors[s_key],
                alpha=0.34,
            )

        for col_idx, cname in enumerate(col_names):
            x_c = col_xs[cname]
            sub = result.nodes_df[result.nodes_df["column"] == cname].sort_values("rank")
            for _, nrow in sub.iterrows():
                key = (cname, nrow["label"])
                y_bot, y_top = node_boxes[key]
                h = max(y_top - y_bot, 0.004)
                rect = FancyBboxPatch(
                    (x_c - bar_w * 0.5, y_bot),
                    bar_w,
                    h,
                    boxstyle="round,pad=0.002,rounding_size=0.005",
                    facecolor=node_colors[key],
                    edgecolor="#222222",
                    linewidth=0.6,
                    zorder=4,
                )
                ax.add_patch(rect)

                ymid = 0.5 * (y_bot + y_top)
                txt = f"{_truncate_label(nrow['label'])} ({int(nrow['count'])})"
                if col_idx == 0:
                    ax.text(
                        x_c - bar_w * 0.5 - 0.03,
                        ymid,
                        txt,
                        ha="right",
                        va="center",
                        fontsize=8.5,
                        color="#1f1f1f",
                        zorder=5,
                    )
                elif col_idx == 2:
                    ax.text(
                        x_c + bar_w * 0.5 + 0.03,
                        ymid,
                        txt,
                        ha="left",
                        va="center",
                        fontsize=8.5,
                        color="#1f1f1f",
                        zorder=5,
                    )
                else:
                    ax.text(
                        x_c,
                        ymid,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=8.0,
                        fontweight="bold",
                        color="#111111",
                        bbox=dict(
                            boxstyle="round,pad=0.14",
                            fc="white",
                            ec="none",
                            alpha=0.78,
                        ),
                        zorder=5,
                    )

            ax.text(
                x_c,
                1.045,
                cname,
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color="#222222",
            )

        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(-0.04, 1.11)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=16)
        ax.set_axis_off()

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
