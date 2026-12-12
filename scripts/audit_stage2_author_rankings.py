#!/usr/bin/env python3
"""Identify author-name variants and report ties at the top-ten boundary."""

from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd


def normalized(name):
    name = unicodedata.normalize("NFKD", name.casefold().replace("ø", "o"))
    return "".join(char for char in name if not unicodedata.combining(char))


def overlap(counts, reference, k=10):
    cutoff = sorted(counts.values(), reverse=True)[k - 1]
    fixed = {name for name, count in counts.items() if count > cutoff}
    tied = {name for name, count in counts.items() if count == cutoff}
    slots = k - len(fixed)
    return {
        "cutoff_count": cutoff,
        "authors_above_cutoff": len(fixed),
        "authors_tied_at_cutoff": len(tied),
        "slots_at_cutoff": slots,
        "minimum_overlap": len(fixed & reference) + max(0, slots - len(tied - reference)),
        "maximum_overlap": len(fixed & reference) + min(slots, len(tied & reference)),
    }


def main():
    b14 = pd.read_csv("data/collected_b14_exact_100.csv")
    surnames = Counter()
    for authors in b14["Authors"].dropna():
        for name in filter(None, map(str.strip, authors.split(";"))):
            surname = name.split(",", 1)[0] if "," in name else name.split()[-1]
            surnames[normalized(surname)] += 1
    b14_ref = set("ware altman horan egger charlson sherbourne moher higgins thompson gotzsche".split())

    root = Path("data/exact_corpora/zenodo_24269215")
    climate = pd.read_csv(root / "Meta data of 323 articles.csv")
    reference = pd.read_excel(root / "Most_Relevant_Authors_bibliometrix_2026-10-18.xlsx", header=1)
    names = Counter()
    author_ids = Counter()
    labels = {}
    for authors in climate["Author full names"].dropna():
        for name, author_id in re.findall(r"([^;]+?)\s*\((\d+)\)", authors):
            key = normalized(re.sub(r"\s+", " ", name.strip()))
            names[key] += 1
            author_ids[author_id] += 1
            labels.setdefault(author_id, Counter())[key] += 1
    chosen = {author_id: variants.most_common(1)[0][0] for author_id, variants in labels.items()}
    ranked_names = {chosen[author_id]: count for author_id, count in author_ids.items()}
    climate_ref = {normalized(name) for name in reference["Author"].head(10)}
    result = {
        "B14_surnames_accent_folded": overlap(surnames, b14_ref),
        "climate_scopus_name_strings": overlap(names, climate_ref),
        "climate_scopus_ids": overlap(ranked_names, climate_ref),
        "examples": {
            author_id: {"variants": dict(labels[author_id]), "combined_count": author_ids[author_id]}
            for author_id in ("7102886537", "57219926561")
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
