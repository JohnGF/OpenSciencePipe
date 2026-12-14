"""Tests for RPYS and Three-Field Plot modules."""

import os

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.core.exporters.rpys_exporter import export_rpys_table
from src.core.rpys import RPYSAnalyzer, RPYSResult, plot_rpys
from src.core.three_field import (
    ThreeFieldAnalyzer,
    ThreeFieldResult,
    plot_three_field_sankey,
)


def test_rpys_year_extraction_variants():
    df = pd.DataFrame(
        {
            "References": [
                "Marx, W. (2014). RPYS method. JASIST; Smith J, 2010, Nature, V1, P2 | Doe A 2005; Legacy (1750); Future (2099)",
                "Jones K. 2018; DOI 10.1007/s11192-019-9999-1; Brown (2014a)",
            ]
        }
    )
    analyzer = RPYSAnalyzer(min_year=1800, max_year=2026)
    extracted = analyzer.extract_reference_years(df)
    years = [y for y, _ in extracted]
    assert years == [2014, 2010, 2005, 2018, 2014]


def test_rpys_median_deviation_and_peaks():
    refs_2010 = "; ".join(["Marx (2010) Landmark"] * 6 + ["Other (2010)"] * 2)
    refs_2015 = "; ".join(["Bornmann (2015) Classic"] * 5)
    df = pd.DataFrame(
        {
            "References": [
                "A (2008); B (2009)",
                refs_2010,
                "C (2011); D (2012)",
                "E (2013); F (2014)",
                refs_2015,
                "G (2016); H (2017)",
            ]
        }
    )
    analyzer = RPYSAnalyzer(min_year=1900, max_year=2026, peak_zscore=1.0)
    res = analyzer.analyze(df, top_n_peaks=5)

    assert isinstance(res, RPYSResult)
    assert list(res.yearly_df["year"]) == list(range(2008, 2018))

    row_2010 = res.yearly_df[res.yearly_df["year"] == 2010].iloc[0]
    assert row_2010["ref_count"] == 8
    # Window [2008..2012] has counts [1, 1, 8, 1, 1] -> median is 1.0
    assert row_2010["median_5yr"] == pytest.approx(1.0)
    assert row_2010["deviation"] == pytest.approx(7.0)
    assert bool(row_2010["is_peak"]) is True

    peak_years = set(res.peaks_df["year"].tolist())
    assert 2010 in peak_years
    assert 2015 in peak_years
    top_2010 = res.peaks_df[res.peaks_df["year"] == 2010].iloc[0]["top_references"]
    assert "Marx (2010) Landmark (6)" in top_2010


def test_rpys_plot_and_latex_export(tmp_path):
    df = pd.DataFrame(
        {
            "References": [
                "A & B (2005); A & B (2005); A & B (2005)",
                "C_1 (2006); D 50% (2007); E (2008); F (2009)",
                "G (2010); G (2010); G (2010); G (2010)",
            ]
        }
    )
    analyzer = RPYSAnalyzer(min_year=1900, max_year=2026)
    res = analyzer.analyze(df)

    pdf_path = tmp_path / "figures" / "rpys.pdf"
    fig = plot_rpys(res, save_path=str(pdf_path))
    plt.close(fig)

    assert pdf_path.exists()
    assert (tmp_path / "figures" / "rpys.png").exists()

    tex_path = export_rpys_table(str(tmp_path), peaks_df=res.peaks_df)
    assert os.path.exists(tex_path)
    tex_content = open(tex_path, encoding="utf-8").read()
    assert r"\begin{table}" in tex_content
    assert r"\toprule" in tex_content
    assert r"\&" in tex_content or r"tab:rpys" in tex_content


def test_rpys_empty_inputs(tmp_path):
    analyzer = RPYSAnalyzer()

    res_empty = analyzer.analyze(pd.DataFrame())
    assert res_empty.yearly_df.empty
    assert res_empty.peaks_df.empty
    assert res_empty.summary["total_references"] == 0

    res_missing = analyzer.analyze(pd.DataFrame({"Title": ["Paper 1"]}))
    assert res_missing.yearly_df.empty
    assert res_missing.peaks_df.empty

    fig = plot_rpys(res_empty, save_path=str(tmp_path / "empty_rpys.pdf"))
    plt.close(fig)
    assert (tmp_path / "empty_rpys.pdf").exists()
    assert (tmp_path / "empty_rpys.png").exists()

    tex_path = export_rpys_table(str(tmp_path), peaks_df=res_empty.peaks_df)
    tex_content = open(tex_path, encoding="utf-8").read()
    assert "No RPYS peak years detected" in tex_content


def test_three_field_flow_counting_and_fallback():
    df = pd.DataFrame(
        {
            "Authors": [
                "Smith, J.; Doe, A.",
                "Smith, J.; Lee, K.",
                "Doe, A.",
            ],
            "Author Keywords": [
                "bibliometrics; science mapping",
                "bibliometrics; topic modeling",
                "science mapping",
            ],
            "Journal": [
                "Scientometrics",
                "Scientometrics",
                "JASIST",
            ],
        }
    )
    analyzer = ThreeFieldAnalyzer(top_n_per_field=5)
    res = analyzer.analyze(
        df,
        left_col="Authors",
        middle_col="Author Keywords",
        right_col="Source Title",
    )

    assert isinstance(res, ThreeFieldResult)
    assert res.right_col == "Journal"
    assert not res.nodes_df.empty
    assert not res.links_df.empty

    lm = res.links_df[
        (res.links_df["source_col"] == "Authors")
        & (res.links_df["source"] == "Smith, J.")
        & (res.links_df["target"] == "bibliometrics")
    ]
    assert len(lm) == 1
    assert int(lm.iloc[0]["weight"]) == 2

    mr = res.links_df[
        (res.links_df["source_col"] == "Author Keywords")
        & (res.links_df["source"] == "bibliometrics")
        & (res.links_df["target"] == "Scientometrics")
    ]
    assert len(mr) == 1
    assert int(mr.iloc[0]["weight"]) == 2


def test_three_field_plot_and_empty_edge_cases(tmp_path):
    df = pd.DataFrame(
        {
            "Authors": ["Alice; Bob", "Alice; Carol", "Bob"],
            "Author Keywords": ["ai, ml", "ai, nlp", "ml"],
            "Source Title": ["Nature", "Science", "Nature"],
        }
    )
    analyzer = ThreeFieldAnalyzer(top_n_per_field=2)
    res = analyzer.analyze(df)

    # Top 2 per field -> at most 6 nodes total
    assert len(res.nodes_df) <= 6

    pdf_path = tmp_path / "three_field.pdf"
    fig = plot_three_field_sankey(res, save_path=str(pdf_path))
    plt.close(fig)
    assert pdf_path.exists()
    assert (tmp_path / "three_field.png").exists()

    empty_res = analyzer.analyze(pd.DataFrame())
    assert empty_res.nodes_df.empty
    assert empty_res.links_df.empty

    missing_res = analyzer.analyze(pd.DataFrame({"Title": ["Only title"]}))
    assert missing_res.nodes_df.empty
    assert missing_res.links_df.empty

    fig_empty = plot_three_field_sankey(
        empty_res, save_path=str(tmp_path / "empty_three_field.pdf")
    )
    plt.close(fig_empty)
    assert (tmp_path / "empty_three_field.pdf").exists()
    assert (tmp_path / "empty_three_field.png").exists()
