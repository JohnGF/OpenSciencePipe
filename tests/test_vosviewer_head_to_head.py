import os
import pytest

from scripts.benchmark_vs_vosviewer import (
    DEFAULT_VOSVIEWER_JAR,
    compute_agreement,
    run_benchmark,
)


def test_compute_agreement_identical():
    a = {0: 0, 1: 0, 2: 1, 3: 1}
    ari, nmi = compute_agreement(a, a)
    assert ari == pytest.approx(1.0)
    assert nmi == pytest.approx(1.0)


@pytest.mark.skipif(not os.path.exists(DEFAULT_VOSVIEWER_JAR), reason="VOSviewer.jar not installed in tools/vosviewer/")
def test_vosviewer_head_to_head_small(tmp_path):
    df = run_benchmark([500], jar_path=DEFAULT_VOSVIEWER_JAR, output_dir=str(tmp_path))
    assert not df.empty
    assert "VOSviewer (CWTS Java)" in set(df["backend"])
    assert "OpenSciencePipe (CPU NetworkX)" in set(df["backend"])
    assert (tmp_path / "data" / "vosviewer_head_to_head.csv").exists()
    assert (tmp_path / "tables" / "tab_vosviewer_head_to_head.tex").exists()
    assert (tmp_path / "figures" / "Figure_vosviewer_head_to_head.pdf").exists()
