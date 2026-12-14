import os

import matplotlib.pyplot as plt
import polars as pl
import pytest

from src.core.exporters.thematic_evolution_exporter import export_thematic_evolution_table
from src.core.thematic_evolution import (
    LIFECYCLE_COLUMNS,
    PERIOD_THEMES_COLUMNS,
    TRANSITIONS_COLUMNS,
    ThematicEvolutionAnalyzer,
    plot_keyword_thematic_evolution,
)

PERIODS = [(2000, 2001), (2002, 2003), (2004, 2005)]


def _evolution_df() -> pl.DataFrame:
    """Three time slices with designed theme split / merge / emergence / disappearance."""
    rows = []
    # Period 1: theme A = {alpha, beta, gamma}, theme B = {delta, epsilon}
    for year in (2000, 2001, 2000):
        rows.append({"Year": year, "Author Keywords": "alpha; beta; gamma"})
    for year in (2000, 2001, 2001):
        rows.append({"Year": year, "Author Keywords": "delta; epsilon"})
    # Period 2: A splits into {alpha, beta} and {gamma, zeta}; B persists
    for year in (2002, 2003, 2002):
        rows.append({"Year": year, "Author Keywords": "alpha; beta"})
    for year in (2002, 2003, 2003):
        rows.append({"Year": year, "Author Keywords": "gamma; zeta"})
    for year in (2002, 2003, 2002):
        rows.append({"Year": year, "Author Keywords": "delta; epsilon"})
    # Period 3: {alpha, beta} + {gamma, zeta} merge into C; new theme D emerges
    for year in (2004, 2005, 2004):
        rows.append({"Year": year, "Author Keywords": "alpha; beta; gamma; zeta"})
    for year in (2004, 2005, 2005):
        rows.append({"Year": year, "Author Keywords": "omega; psi"})
    return pl.DataFrame(rows)


def _theme_name_for_keywords(result, period_idx: int, keywords: set) -> str:
    sub = result.period_themes_df[result.period_themes_df["period_idx"] == period_idx]
    for _, row in sub.iterrows():
        if set(str(row["keywords"]).split("; ")) == keywords:
            return str(row["theme_name"])
    raise AssertionError(f"No theme with keywords {keywords} in period {period_idx}")


def test_invalid_normalization_raises():
    with pytest.raises(ValueError, match="Unknown normalization"):
        ThematicEvolutionAnalyzer(normalization="bogus")


def test_default_periods_equal_span_coverage():
    df = pl.DataFrame({"Year": list(range(2000, 2010))})
    analyzer = ThematicEvolutionAnalyzer()
    periods = analyzer.default_periods(df, n_periods=3)
    assert periods == [(2000, 2002), (2003, 2005), (2006, 2009)]
    assert periods[0][0] == 2000 and periods[-1][1] == 2009
    for i in range(1, len(periods)):
        assert periods[i][0] == periods[i - 1][1] + 1


def test_default_periods_single_year_and_empty():
    analyzer = ThematicEvolutionAnalyzer()
    assert analyzer.default_periods(pl.DataFrame({"Year": [2005, 2005]})) == [(2005, 2005)]
    assert analyzer.default_periods(pl.DataFrame({"Year": []})) == []
    assert analyzer.default_periods(pl.DataFrame({"Year": [2001, 2002]}), n_periods=5) == [
        (2001, 2001),
        (2002, 2002),
    ]


def test_analyze_detects_all_lifecycle_statuses():
    analyzer = ThematicEvolutionAnalyzer(min_freq=2, min_similarity=0.1)
    result = analyzer.analyze(_evolution_df(), periods=PERIODS)

    assert result.periods == PERIODS
    assert list(result.period_themes_df.columns) == PERIOD_THEMES_COLUMNS
    assert list(result.transitions_df.columns) == TRANSITIONS_COLUMNS
    assert list(result.theme_lifecycle_df.columns) == LIFECYCLE_COLUMNS

    # 2 themes in P1, 3 in P2, 2 in P3
    assert result.summary["num_themes_per_period"] == [2, 3, 2]

    # 3 transitions P1->P2 (A splits into two + B persists), 2 transitions P2->P3
    assert len(result.transitions_df) == 5
    p12 = result.transitions_df[result.transitions_df["source_period"] == "2000-2001"]
    p23 = result.transitions_df[result.transitions_df["target_period"] == "2004-2005"]
    assert len(p12) == 3 and len(p23) == 2

    statuses = set(result.theme_lifecycle_df["status"].unique())
    assert statuses == {"persisting", "split", "merge", "emerged", "disappeared"}

    a_theme = _theme_name_for_keywords(result, 0, {"alpha", "beta", "gamma"})
    b_theme = _theme_name_for_keywords(result, 0, {"delta", "epsilon"})
    a1_theme = _theme_name_for_keywords(result, 1, {"alpha", "beta"})
    a2_theme = _theme_name_for_keywords(result, 1, {"gamma", "zeta"})
    c_theme = _theme_name_for_keywords(result, 2, {"alpha", "beta", "gamma", "zeta"})
    d_theme = _theme_name_for_keywords(result, 2, {"omega", "psi"})

    life = result.theme_lifecycle_df.set_index(["period_label", "theme_name"])["status"]
    assert life[("2000-2001", a_theme)] == "split"
    assert life[("2000-2001", b_theme)] == "persisting"
    assert life[("2002-2003", b_theme)] == "disappeared"
    assert life[("2002-2003", a1_theme)] == "persisting"
    assert life[("2004-2005", c_theme)] == "merge"
    assert life[("2004-2005", d_theme)] == "emerged"

    # Transition types reflect endpoint degrees.
    tdf = result.transitions_df
    ttypes = tdf.set_index(["source_period", "source_theme", "target_theme"])["transition_type"]
    assert ttypes[("2000-2001", a_theme, a1_theme)] == "split"
    assert ttypes[("2000-2001", a_theme, a2_theme)] == "split"
    assert ttypes[("2000-2001", b_theme, b_theme)] == "persisting"
    assert ttypes[("2002-2003", a1_theme, c_theme)] == "merge"
    assert ttypes[("2002-2003", a2_theme, c_theme)] == "merge"


def test_inclusion_and_jaccard_formulas():
    analyzer = ThematicEvolutionAnalyzer(min_freq=2, min_similarity=0.1)
    result = analyzer.analyze(_evolution_df(), periods=PERIODS)

    a_theme = _theme_name_for_keywords(result, 0, {"alpha", "beta", "gamma"})
    a2_theme = _theme_name_for_keywords(result, 1, {"gamma", "zeta"})
    a1_theme = _theme_name_for_keywords(result, 1, {"alpha", "beta"})

    tdf = result.transitions_df
    rows = tdf[
        (tdf["source_period"] == "2000-2001")
        & (tdf["source_theme"] == a_theme)
        & (tdf["target_theme"] == a2_theme)
    ]
    assert len(rows) == 1
    row = rows.iloc[0]
    # |K_A ∩ K_B| = 1 ({gamma}), min(|K_A|, |K_B|) = 2, union = 4
    assert row["inclusion_index"] == pytest.approx(1 / 2)
    assert row["jaccard"] == pytest.approx(1 / 4)
    assert row["shared_keywords"] == "gamma"

    rows = tdf[
        (tdf["source_period"] == "2000-2001")
        & (tdf["source_theme"] == a_theme)
        & (tdf["target_theme"] == a1_theme)
    ]
    assert len(rows) == 1
    row = rows.iloc[0]
    # |K_A ∩ K_B| = 2, min = 2, union = 3
    assert row["inclusion_index"] == pytest.approx(1.0)
    assert row["jaccard"] == pytest.approx(2 / 3)


def test_min_similarity_filters_weak_links():
    df = _evolution_df()
    strict = ThematicEvolutionAnalyzer(min_freq=2, min_similarity=0.9)
    result = strict.analyze(df, periods=PERIODS)
    # A -> {gamma, zeta} has inclusion 0.5 < 0.9 and must be dropped;
    # the other four links have inclusion 1.0 and survive.
    assert all(result.transitions_df["inclusion_index"] >= 0.9)
    assert len(result.transitions_df) == 4


def test_single_period_and_empty_inputs():
    analyzer = ThematicEvolutionAnalyzer(min_freq=2)

    single = analyzer.analyze(_evolution_df(), periods=[(2000, 2001)])
    assert len(single.periods) == 1
    assert single.transitions_df.empty
    assert not single.period_themes_df.empty
    assert set(single.theme_lifecycle_df["status"].unique()) == {"emerged"}

    empty_df = pl.DataFrame({"Year": [], "Author Keywords": []})
    empty = analyzer.analyze(empty_df)
    assert empty.periods == []
    assert empty.period_themes_df.empty
    assert empty.transitions_df.empty
    assert empty.theme_lifecycle_df.empty
    assert empty.summary["num_periods"] == 0

    no_year_col = pl.DataFrame({"Author Keywords": ["alpha; beta"]})
    no_year = analyzer.analyze(no_year_col, periods=[(2000, 2001)])
    assert no_year.period_themes_df.empty
    assert no_year.transitions_df.empty


def test_plot_saves_pdf_and_png(tmp_path):
    analyzer = ThematicEvolutionAnalyzer(min_freq=2, min_similarity=0.1)
    result = analyzer.analyze(_evolution_df(), periods=PERIODS)
    save_path = str(tmp_path / "thematic_evolution.pdf")
    fig = plot_keyword_thematic_evolution(result, save_path=save_path)
    assert fig is not None
    assert os.path.exists(save_path)
    assert os.path.exists(str(tmp_path / "thematic_evolution.png"))
    plt.close(fig)


def test_plot_handles_empty_result(tmp_path):
    analyzer = ThematicEvolutionAnalyzer()
    empty = analyzer.analyze(pl.DataFrame({"Year": [], "Author Keywords": []}))
    save_path = str(tmp_path / "empty_evolution.pdf")
    fig = plot_keyword_thematic_evolution(empty, save_path=save_path, title="Empty")
    assert fig is not None
    assert os.path.exists(save_path)
    assert os.path.exists(str(tmp_path / "empty_evolution.png"))
    plt.close(fig)


def test_export_thematic_evolution_table(tmp_path):
    import pandas as pd

    analyzer = ThematicEvolutionAnalyzer(min_freq=2, min_similarity=0.1)
    result = analyzer.analyze(_evolution_df(), periods=PERIODS)

    fpath = export_thematic_evolution_table(
        str(tmp_path),
        transitions_df=result.transitions_df,
        lifecycle_df=result.theme_lifecycle_df,
    )
    assert fpath == os.path.join(str(tmp_path), "tables", "tab_thematic_evolution.tex")
    assert os.path.exists(fpath)
    with open(fpath, encoding="utf-8") as f:
        tex = f.read()
    assert r"\begin{table}" in tex
    assert r"\label{tab:thematic_evolution_transitions}" in tex
    assert r"\label{tab:thematic_evolution_lifecycle}" in tex
    assert "split" in tex and "emerged" in tex and "merge" in tex

    # LaTeX escaping of special characters.
    custom = pd.DataFrame(
        {
            "source_period": ["2000-2001"],
            "target_period": ["2002-2003"],
            "source_theme": ["deep_learning & co"],
            "target_theme": ["neural nets"],
            "shared_keywords": ["deep_learning"],
            "inclusion_index": [0.5],
            "jaccard": [0.25],
            "transition_type": ["persisting"],
        }
    )
    fpath2 = export_thematic_evolution_table(str(tmp_path), transitions_df=custom, lifecycle_df=None)
    with open(fpath2, encoding="utf-8") as f:
        tex2 = f.read()
    assert "deep\\_learning \\& co" in tex2


def test_export_handles_empty_inputs(tmp_path):
    fpath = export_thematic_evolution_table(str(tmp_path), transitions_df=None, lifecycle_df=None)
    assert os.path.exists(fpath)
    with open(fpath, encoding="utf-8") as f:
        tex = f.read()
    assert r"\begin{table}" in tex
    assert "No thematic transitions detected" in tex
