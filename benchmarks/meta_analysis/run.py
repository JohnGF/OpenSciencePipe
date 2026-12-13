"""Validate shared-input inverse-variance and DL estimates against R metafor."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.core.meta_analysis import EffectSizeSynthesizer


def estimates(result):
    fields = ("estimate", "se", "ci_lower", "ci_upper")
    return {
        "k_studies": result["k_studies"],
        **{
            f"{model}_{field}": result[f"{model}_effects"][field]
            for model in ("fixed", "random") for field in fields
        },
        "q": result["heterogeneity"]["q_stat"],
        "i_squared_pct": result["heterogeneity"]["i_squared_pct"],
        "tau_squared": result["heterogeneity"]["tau_squared"],
    }


def compare(directory):
    reference = pd.read_csv(directory / "metafor.csv")
    synthesizer = EffectSizeSynthesizer()
    cases = {}
    for row in reference.to_dict("records"):
        name = row.pop("case")
        metafor_version = row.pop("metafor")
        path = directory / f"{name}.csv"
        data = pd.read_csv(path)
        result, used = synthesizer.run_meta_analysis(data, effect_col="yi", var_col="vi")
        actual = estimates(result)
        mismatches = {
            key: {"metafor": value, "opensciencepipe": actual[key]}
            for key, value in row.items()
            if not math.isclose(actual[key], value, rel_tol=1e-8, abs_tol=1e-5 if "ci_" in key else 1e-10)
        }
        cases[name] = {
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "observations": len(data),
            "variances_changed": int((used["v_i"] != data["vi"]).sum()),
            "metafor": row,
            "opensciencepipe": actual,
            "mismatches": mismatches,
        }
    return {"metafor_version": metafor_version, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="osp-metafor-") as work:
        subprocess.run([args.rscript, str(HERE / "metafor_reference.R"), work], check=True)
        report = compare(Path(work))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in report["cases"].items():
        print(f"{name}: {result['observations']} studies, {len(result['mismatches'])} mismatches,"
              f" {result['variances_changed']} input variances changed")
    if any(row["mismatches"] or row["variances_changed"] for row in report["cases"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
