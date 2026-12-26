#!/usr/bin/env python3
"""Compare SentenceTransformer embedding models across the 6 thematic benchmarks (5 seeds)."""

import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.core.nlp import BERTopicPipeline
from scripts.evaluate_clustering_benchmarks import compute_cv_coherence_approx
from scripts.evaluate_thematic_validation import BENCHMARK_SLUGS, tokenize_keywords
from scripts.evaluate_stability_and_disambiguation import SEEDS, fit_topics, score_terms

MODELS = [
    "all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "allenai/specter2_base",
    "BAAI/bge-large-en-v1.5",
]
TARGETS = {"B04", "B07", "B08", "B12", "B16", "B17"}


def main():
    input_dir = Path(os.environ.get("FARM_INPUT_DIR", "data"))
    bench_dir = Path(os.environ.get("BENCHMARK_DIR", "data/benchmarks"))
    output_dir = Path(os.environ.get("FARM_OUTPUT_DIR", "tables"))
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for model_name in MODELS:
        t0 = time.perf_counter()
        pipeline = BERTopicPipeline(model_name=model_name)
        embedder = SentenceTransformer(model_name)
        per_seed = {s: {"rec": 0, "kpub": 0, "td": [], "npmi": [], "out": [], "topics": []} for s in SEEDS}

        for bid, _, slug in BENCHMARK_SLUGS:
            if bid not in TARGETS:
                continue
            texts = pd.read_csv(input_dir / f"collected_{slug}.csv")["Abstract"].dropna().tolist()
            embs = embedder.encode(texts, show_progress_bar=False)
            b_path = bench_dir / f"{slug}.json"
            if not b_path.exists():
                b_path = input_dir / f"{slug}.json"
            clusters = json.loads(b_path.read_text(encoding="utf-8"))["scientometrics"]["clusters"]
            csets = [tokenize_keywords(c["keywords"]) for c in clusters]
            for s in SEEDS:
                assign, words, _ = fit_topics(pipeline, texts, embs, s, embedder=embedder)
                sc = score_terms(words, csets)
                per_seed[s]["rec"] += sc["recovered_clusters"]
                per_seed[s]["kpub"] += len(csets)
                per_seed[s]["td"].append(sc["td"])
                per_seed[s]["npmi"].append(compute_cv_coherence_approx(words, texts))
                per_seed[s]["out"].append(100.0 * np.count_nonzero(assign == -1) / len(texts))
                per_seed[s]["topics"].append(sc["topics"])

        recs = [100.0 * per_seed[s]["rec"] / per_seed[s]["kpub"] for s in SEEDS]
        tds = [float(np.mean(per_seed[s]["td"])) for s in SEEDS]
        npmis = [float(np.mean(per_seed[s]["npmi"])) for s in SEEDS]
        outs = [float(np.mean(per_seed[s]["out"])) for s in SEEDS]
        tops = [float(np.sum(per_seed[s]["topics"])) for s in SEEDS]
        results[model_name] = {
            "cr_mean": round(float(np.mean(recs)), 2),
            "cr_std": round(float(np.std(recs, ddof=1)), 2),
            "td_mean": round(float(np.mean(tds)), 4),
            "npmi_mean": round(float(np.mean(npmis)), 4),
            "outliers_pct": round(float(np.mean(outs)), 2),
            "topics_mean_sum": round(float(np.mean(tops)), 1),
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        print(model_name, results[model_name], flush=True)

    (output_dir / "embedding_ablation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
