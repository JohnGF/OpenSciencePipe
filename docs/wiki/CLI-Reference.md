# Command-Line Interface (CLI) Reference

[Back to Wiki Home](Home.md)

---

## Command Invocation

Run using local venv or `uv`:

```bash
# Universal (venv)
.venv/bin/biblio-pipeline [OPTIONS]

# Modern Alternative (uv)
uv run biblio-pipeline [OPTIONS]
```

---

## 1. Primary Inputs & Data Collection Flags

Flag | Type | Default | Description
--- | --- | --- | ---
`--query` | `str` | `None` | Query string for autonomous collection across APIs.
`--query-file` | `str` | `None` | Path to text file containing search query.
`--file` | `str` | `None` | Path to local CSV/Parquet dataset file.
`--limit` | `int` | `100` | Limit per source for collection (`0` = unlimited / fetch all matching).
`--start-year` | `int` | `None` | Start year filter.
`--end-year` | `int` | `None` | End year filter.
`--output` | `str` | `pipeline_results` | Output directory path.

---

## 2. API Key & Authentication Flags

Flag | Description
--- | ---
`--openalex-email` | Email for OpenAlex polite pool.
`--ss-api-key` | API Key for Semantic Scholar.
`--crossref-email` | Email for Crossref User-Agent headers.
`--pubmed-api-key` | API Key for NCBI PubMed.
`--scopus-api-key` | API Key for Elsevier Scopus.
`--scopus-inst-token` | Institutional token for Scopus.
`--wos-api-key` | API Key for Clarivate Web of Science.

---

## 3. Visualization & Network Filter Flags

Flag | Type | Default | Description
--- | --- | --- | ---
`--top-per-community` | `int` | `1` | Top N representative author leaders per community to plot on static network PDF graphs.
`--min-publications` | `int` | `1` | Minimum publication count threshold for co-authorship network node inclusion.

---

## 4. Screening & Modular Stage Flags

Flag | Description
--- | ---
`--screen-embeddings` | Enable embedding semantic relevance filter.
`--embedding-threshold` | Cosine similarity threshold for embedding filter (default: `0.35`).
`--screen-llm` | Enable LLM zero-shot classification screening.
`--llm-model` | Model name for Ollama LLM screening (default: `llama3.2:3b`).
`--include-preprints` | Include preprints from arXiv and bioRxiv.
`--stages` | Comma-separated analysis stages. Current stage names include `growth,country,cagr,coword,thematic_evolution,author_cocitation,historiograph,rpys,three_field,scientometrics,aggregated_coupling,nlp,network,cocitation,coupling,percolation`; some stages require specific input columns or prior stages.
`--coword-min-freq` | Minimum keyword frequency for co-word network inclusion (default: `2`).
`--coword-norm` | Association measure for co-word edges (`association_strength`, `salton_cosine`, `jaccard`, `equivalence_index`; default: `association_strength`).
`--aca-min-citations` | Minimum cited-author count for author co-citation analysis (default: `2`).
`--evolution-periods` | Number of time slices for keyword thematic evolution (default: `3`).
`--historiograph-top-n` | Maximum milestone papers in historiographic citation paths (default: `30`).
`--agg-coupling-entity` | Entity level for aggregated bibliographic coupling (`source`, `author`, `country`; default: `source`).
`--three-field-top-n` | Top items per column in Three-Field Sankey plot (default: `10`).
`--skip-nlp` | Skip BERTopic topic modeling.
`--skip-network` | Skip co-authorship network graph generation.
`--skip-cagr` | Skip keyword CAGR calculation.
`--skip-country` | Skip country evolution analysis.
`--skip-percolation` | Skip percolation threshold analysis.

For a complete inventory of implemented science-mapping methods and their input requirements, see [Network Analysis](Network-Analysis.md) and the [Science Mapping Methods and Integration Brief](../SCIENCE_MAPPING_METHODS_AND_INTEGRATION.md).
