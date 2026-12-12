#!/usr/bin/env python3
"""Check manuscript citation titles and first-author family names by DOI."""

import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import quote
from urllib.request import Request, urlopen


def normalized(value):
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    unaccented = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]", "", unaccented)


def crossref(doi):
    request = Request(
        "https://api.crossref.org/works/" + quote(doi, safe="/"),
        headers={"User-Agent": "OpenSciencePipe/1.1 citation-metadata-audit"},
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)["message"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=Path("settings/paper4_references.json"))
    parser.add_argument("--lookup", nargs="+", help="Print additional Crossref metadata for these DOIs")
    args = parser.parse_args()
    if args.lookup:
        for doi in args.lookup:
            item = crossref(doi)
            print(json.dumps({key: item.get(key) for key in
                              ("DOI", "author", "title", "volume", "issue", "page", "article-number", "published")},
                             ensure_ascii=False))
        return 0
    failed = False
    for row in json.loads(args.references.read_text(encoding="utf-8")):
        doi = row["doi"]
        item = crossref(doi)
        title = item["title"][0]
        family = item["author"][0]["family"]
        if normalized(title) != normalized(row["title"]) or normalized(family) != normalized(row["first_author"]):
            print(f"{doi}: Crossref reports {family!r}, {title!r}", file=sys.stderr)
            failed = True
        else:
            print(f"{doi}: matches", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
