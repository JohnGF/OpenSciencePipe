"""Audit point estimates and variances from synthetic primary-outcome reports."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.core.extraction import VariableExtractor


def classify(expected, candidate):
    if expected is None:
        return "abstained" if candidate is None else "ineligible_candidate"
    if candidate is None:
        return "missing"
    if math.isclose(expected, candidate, rel_tol=1e-8, abs_tol=1e-10):
        return "match"
    return "different"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = HERE / "extraction_cases.json"
    cases = json.loads(fixture.read_text())
    text = pd.DataFrame({"Abstract": [case["text"] for case in cases]})
    start = perf_counter()
    extracted = VariableExtractor().extract_dataframe(text)
    elapsed = perf_counter() - start
    outcomes = []
    for case, (_, row) in zip(cases, extracted.iterrows(), strict=True):
        effect = row["meta_standardized_effect_d"]
        variance = row["meta_effect_variance"]
        effect = None if pd.isna(effect) else float(effect)
        variance = None if pd.isna(variance) else float(variance)
        outcomes.append({
            "id": case["id"], "pattern": case["pattern"],
            "reference_effect": case["effect"], "candidate_effect": effect,
            "effect_status": classify(case["effect"], effect),
            "reference_variance": case["variance"], "candidate_variance": variance,
            "variance_status": classify(case["variance"], variance),
        })
    counts = {
        f"{field}_counts": dict(sorted(Counter(row[f"{field}_status"] for row in outcomes).items()))
        for field in ("effect", "variance")
    }
    result = {
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "cases": len(cases),
        **counts,
        "outcomes": outcomes,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(counts, indent=2))
    print(f"Extractor runtime on this invocation: {elapsed:.3f} s")


if __name__ == "__main__":
    main()
