#!/usr/bin/env python3
"""
Evaluates:
1. F3a: Multi-seed BERTopic/UMAP stability (seeds 42..46) on the six thematic benchmarks with published clusters.
2. F3b: Keyword screening of sampled B08 outliers.
3. F6: Author disambiguation split & merge rates on an ORCID-linked OpenAlex sample.
"""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import os
import sys
import json
import httpx
import numpy as np
import pandas as pd
from collections import defaultdict
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.core.nlp import BERTopicPipeline
from src.core.disambiguation import AuthorDisambiguator
from scripts.evaluate_clustering_benchmarks import compute_topic_diversity, compute_cv_coherence_approx
from scripts.run_head_to_head_baselines import run_lda_on_texts
from scripts.evaluate_thematic_validation import (
    BENCHMARK_SLUGS, load_extracted_topics, tokenize_keywords, match_topics_to_clusters,
)

SEEDS = [42, 43, 44, 45, 46]


def score_terms(words, clusters):
    sets = [tokenize_keywords(terms) for terms in words]
    _, matches, _ = match_topics_to_clusters(sets, clusters, threshold=0.10)
    from scipy.optimize import linear_sum_assignment

    overlap = np.array([
        [len(a & b) / min(len(a), len(b)) if a and b else 0.0 for b in clusters]
        for a in sets
    ])
    if overlap.size:
        rows, cols = linear_sum_assignment(-overlap)
        overlap_recovery = int(np.count_nonzero(overlap[rows, cols] >= 0.10))
    else:
        overlap_recovery = 0
    return {
        "topics": len(words),
        "td": round(compute_topic_diversity(words), 4),
        "recovered_clusters": len(matches),
        "overlap_coefficient_recovered": overlap_recovery,
    }


def fit_topics(pipeline, texts, embeddings, seed, min_cluster_size=10, *, embedder):
    model = pipeline._build_bertopic(len(texts), min_cluster_size=min_cluster_size, seed=seed)
    model.embedding_model = embedder
    assignments, _ = model.fit_transform(texts, embeddings=embeddings)
    words = [
        [word for word, _ in model.get_topic(topic)[:10]]
        for topic in model.get_topic_info().loc[lambda info: info["Topic"] != -1, "Topic"]
    ]
    return np.asarray(assignments), words, type(model.umap_model).__module__


def eval_bertopic_stability(output, check_archive=False):
    pipeline = BERTopicPipeline()
    embedder = SentenceTransformer(pipeline.model_name)
    targets = {"B04", "B07", "B08", "B12", "B16", "B17"}
    results = {}
    for bid, _, slug in BENCHMARK_SLUGS:
        if bid not in targets:
            continue
        corpus = f"data/collected_{slug}.csv"
        # Mirror analysis_orchestrator: BERTopic receives non-null abstracts.
        texts = pd.read_csv(corpus)["Abstract"].dropna().tolist()
        embeddings = embedder.encode(texts, show_progress_bar=False)
        with open(f"data/benchmarks/{slug}.json", encoding="utf-8") as file:
            clusters = json.load(file)["scientometrics"]["clusters"]
        cluster_sets = [tokenize_keywords(cluster["keywords"]) for cluster in clusters]
        topic_path = f"outputs/pipeline_results_{slug}/topic_info.csv"
        archived = pd.read_csv(topic_path)
        archived_topics = load_extracted_topics(topic_path)
        expected = {
            "documents": int(archived["Count"].sum()),
            "topics": len(archived_topics),
            "td": round(compute_topic_diversity([topic["words"] for topic in archived_topics]), 4),
            "outlier_pct": round(
                100 * archived.loc[archived["Topic"] == -1, "Count"].sum() / archived["Count"].sum(), 1
            ),
        }
        runs = []
        for seed in SEEDS:
            assignments, words, umap_backend = fit_topics(pipeline, texts, embeddings, seed, embedder=embedder)
            matched_docs = [text for text, topic in zip(texts, assignments) if topic != -1]
            lda_words = run_lda_on_texts(texts, len(clusters), seed)
            lda = score_terms(lda_words, cluster_sets)
            lda["npmi"] = compute_cv_coherence_approx(lda_words, texts)
            runs.append({
                "seed": seed,
                "documents": len(texts),
                "outlier_pct": round(100 * int(np.count_nonzero(assignments == -1)) / len(texts), 1),
                **score_terms(words, cluster_sets),
                "npmi": compute_cv_coherence_approx(words, texts),
                "lda_published_k": lda,
                "lda_non_outliers": (
                    score_terms(run_lda_on_texts(matched_docs, len(clusters), seed), cluster_sets)
                    if len(matched_docs) >= len(clusters) else None
                ),
                "lda_matched_k": (
                    score_terms(run_lda_on_texts(texts, len(words), seed), cluster_sets)
                    if words else None
                ),
            })
        ablation_runs = []
        for seed in SEEDS:
            assignments, words, _ = fit_topics(
                pipeline, texts, embeddings, seed, min_cluster_size=3, embedder=embedder
            )
            ablation_runs.append({
                "seed": seed,
                **score_terms(words, cluster_sets),
                "outlier_pct": round(100 * int(np.count_nonzero(assignments == -1)) / len(texts), 1),
                "npmi": compute_cv_coherence_approx(words, texts),
            })
            if seed == SEEDS[0]:
                # Record the smallest topic for a descriptive check of fragmentation.
                counts = pd.Series(assignments[assignments != -1]).value_counts().sort_index()
                if not counts.empty:
                    topic = int(counts.idxmin())
                    ablation_sample = {
                        "seed": seed,
                        "topic_size": int(counts[topic]),
                        "terms": words[list(counts.index).index(topic)],
                        "abstract_indices": np.flatnonzero(assignments == topic)[:3].tolist(),
                    }
                else:
                    ablation_sample = None
        differences = {
            key: {"archived": value, "rerun": runs[0][key]}
            for key, value in expected.items() if value != runs[0][key]
        }
        results[bid] = {
            "corpus": corpus,
            "abstracts_sha256": hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest(),
            "published_clusters": len(clusters),
            "archived_seed_42": expected,
            "seed_42_differences": differences,
            "runs": runs,
            "mcl3_runs": ablation_runs,
            "mcl3_sample": ablation_sample,
        }
        print(f"{bid} seed 42 differences: {differences or 'none'}", flush=True)

    cluster_count = sum(row["published_clusters"] for row in results.values())
    recovery = [
        sum(row["runs"][i]["recovered_clusters"] for row in results.values())
        for i in range(len(SEEDS))
    ]
    report = {
        "environment": {
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "bertopic", "sentence-transformers", "umap-learn", "hdbscan", "scikit-learn",
                "numpy", "pandas", "torch",
            )},
        },
        "embedding_model": pipeline.model_name,
        "embedding_device": str(embedder.device),
        "umap_backend": umap_backend,
        "seeds": SEEDS,
        "benchmarks": results,
        "recovery": {
            "published_clusters": cluster_count,
            "recovered_per_seed": recovery,
            "mean_pct": float(np.mean(recovery) * 100 / cluster_count),
            "sample_sd_pct": float(np.std(recovery, ddof=1) * 100 / cluster_count),
        },
    }
    with open(output, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    mismatches = [bid for bid, row in results.items() if row["seed_42_differences"]]
    if mismatches and check_archive:
        raise SystemExit(f"Seed 42 did not reproduce archived topic summaries for {', '.join(mismatches)}. See {output}.")


def eval_b08_outlier_audit():
    print("\n" + "=" * 80)
    print("F3b: B08 OUTLIER KEYWORD SCREEN (DISTANCE LEARNING)")
    print("=" * 80)
    df = pd.read_csv("data/collected_benchmark_distance_learning_landscape.csv")
    texts = [
        (str(t).strip(), str(a).strip())
        for t, a in zip(df["Title"].fillna(""), df["Abstract"])
        if pd.notna(a)
    ]
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    raw_docs = [str(abstract) for abstract in df["Abstract"].dropna()]
    embeddings = embedder.encode(raw_docs, show_progress_bar=False)
    topic_model = BERTopicPipeline()._build_bertopic(len(raw_docs))
    topics, _ = topic_model.fit_transform(raw_docs, embeddings=embeddings)

    out_indices = [i for i, t in enumerate(topics) if t == -1]
    print(f"B08 N_abs={len(texts)}, Topic -1 count={len(out_indices)} ({100*len(out_indices)/len(texts):.1f}%)")
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(out_indices, size=min(30, len(out_indices)), replace=False)

    # Heuristic domain check: distance/online/e-learning/MOOC/blended/remote/virtual/student/education
    domain_kw = {"distance", "online", "learning", "education", "e-learning", "mooc", "blended", "remote", "virtual", "student", "teaching", "course"}
    in_domain = 0
    for idx in sample_idx:
        title, abst = texts[idx]
        blob = (title + " " + abst).lower()
        if any(k in blob for k in domain_kw):
            in_domain += 1
    print(f"B08 Topic -1 sample (n={len(sample_idx)}, seed 42): {in_domain}/{len(sample_idx)} ({100*in_domain/len(sample_idx):.1f}%) contain core distance/online education terms.")


def _eval_orcid_works(works, label):
    records = []
    ground_truth_occ = []  # list of (paper_idx, pos_idx, base_name, orcid)
    for p_idx, w in enumerate(works):
        authorships = w.get("authorships", [])
        names, affils, orcids = [], [], []
        for a in authorships:
            au = a.get("author") or {}
            name = (au.get("display_name") or "").strip()
            orcid = (au.get("orcid") or "").strip()
            insts = [i.get("display_name", "") for i in (a.get("institutions") or []) if i.get("display_name")]
            aff = insts[0] if insts else ""
            if name and orcid:
                names.append(name)
                affils.append(aff)
                orcids.append(orcid)
        if names:
            records.append({
                "DOI": w.get("doi") or f"doc_{p_idx}",
                "Title": w.get("title") or "",
                "Authors": "; ".join(names),
                "Affiliations": "; ".join(affils),
            })
            for pos, (nm, orc) in enumerate(zip(names, orcids)):
                ground_truth_occ.append((len(records) - 1, pos, nm, orc))

    df = pd.DataFrame(records)
    dis = AuthorDisambiguator()
    df_out, _ = dis.disambiguate_dataset(df)

    def _score(col):
        orcid_to_preds = defaultdict(set)
        pred_to_orcids = defaultdict(set)
        occ_pairs = []
        for p_idx, row in df_out.iterrows():
            pred_list = [x.strip() for x in str(row[col]).split(";") if x.strip()]
            gt_for_p = [g for g in ground_truth_occ if g[0] == p_idx]
            if len(pred_list) != len(gt_for_p):
                continue
            for pred_id, (_, _, _, true_orcid) in zip(pred_list, gt_for_p):
                orcid_to_preds[true_orcid].add(pred_id)
                pred_to_orcids[pred_id].add(true_orcid)
                occ_pairs.append((pred_id, true_orcid))

        tp = fp = fn = 0
        for i in range(len(occ_pairs)):
            for j in range(i + 1, len(occ_pairs)):
                same_pred = occ_pairs[i][0] == occ_pairs[j][0]
                same_true = occ_pairs[i][1] == occ_pairs[j][1]
                if same_pred and same_true:
                    tp += 1
                elif same_pred and not same_true:
                    fp += 1
                elif not same_pred and same_true:
                    fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        n_orcids = len(orcid_to_preds)
        n_preds = len(pred_to_orcids)
        split_orcids = sum(1 for v in orcid_to_preds.values() if len(v) > 1)
        merged_preds = sum(1 for v in pred_to_orcids.values() if len(v) > 1)
        return {
            "papers": len(df),
            "occurrences": len(occ_pairs),
            "unique_orcids": n_orcids,
            "predicted_ids": n_preds,
            "split_count": split_orcids,
            "split_pct": round(100 * split_orcids / n_orcids, 2),
            "merge_count": merged_preds,
            "merge_pct": round(100 * merged_preds / n_preds, 2),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    res = {
        "name_only": _score("Authors"),
        "author_disambiguator": _score("Disambiguated Authors"),
    }
    d = res["author_disambiguator"]
    print(f"[{label}] papers={d['papers']}, occ={d['occurrences']}, orcids={d['unique_orcids']}, pred_ids={d['predicted_ids']}")
    print(f"  Splitting: {d['split_count']}/{d['unique_orcids']} ({d['split_pct']:.2f}%) | Merging: {d['merge_count']}/{d['predicted_ids']} ({d['merge_pct']:.2f}%)")
    print(f"  Pairwise P={d['precision']:.4f}, R={d['recall']:.4f}, F1={d['f1']:.4f} (TP={d['tp']}, FP={d['fp']}, FN={d['fn']})")
    return res


def eval_author_disambiguation_orcid():
    print("\n" + "=" * 80)
    print("F6: AUTHOR DISAMBIGUATION BENCHMARK ON FROZEN ORCID-LINKED OPENALEX SAMPLES")
    print("=" * 80)

    def _load_or_fetch(cache_path, urls):
        p = Path(cache_path)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        works = []
        for u in urls:
            r = httpx.get(u, timeout=30)
            r.raise_for_status()
            works.extend(r.json().get("results", []))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(works), encoding="utf-8")
        return works

    w150 = _load_or_fetch(
        "data/benchmarks/orcid_150_sample.json",
        ["https://api.openalex.org/works?filter=has_orcid:true,publication_year:2020-2024&search=bibliometric+OR+scientometric&per-page=150&select=doi,title,authorships"],
    )
    w400 = _load_or_fetch(
        "data/benchmarks/orcid_cn_400_sample.json",
        [f"https://api.openalex.org/works?filter=has_orcid:true,authorships.institutions.country_code:CN,publication_year:2020-2024&per-page=200&page={pg}&select=doi,title,authorships" for pg in (1, 2)],
    )
    out = {
        "orcid_150_general": _eval_orcid_works(w150, "150-paper general"),
        "orcid_400_cn": _eval_orcid_works(w400, "400-paper CN"),
    }
    Path("tables/author_disambiguation_benchmark.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("stability", "keyword-screen", "orcid", "all"), default="all")
    parser.add_argument("--check-archive", action="store_true")
    parser.add_argument("--output", default="tables/thematic_seed_stability.json")
    args = parser.parse_args()
    if args.task in ("stability", "all"):
        eval_bertopic_stability(args.output, check_archive=args.check_archive)
    if args.task in ("keyword-screen", "all"):
        eval_b08_outlier_audit()
    if args.task in ("orcid", "all"):
        eval_author_disambiguation_orcid()
