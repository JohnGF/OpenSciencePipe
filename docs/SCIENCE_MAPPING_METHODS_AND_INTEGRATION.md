# Science Mapping Methods and Integration Brief

This document records the current science-mapping capabilities and a scoped proposal for the next integration. It is intended as a repository handoff for implementation work. It describes current code, not a claim that every method has been independently validated for every dataset.

## Current capabilities

| Analysis | Current implementation | Main code path / output |
|---|---|---|
| Publication growth | Annual publication counts and growth figures | `src/orchestrators/analysis_orchestrator.py`; `yearly_growth.csv` |
| Keyword growth and bursts | Standardized author keywords, CAGR, and Kleinberg burst detection | `src/core/nlp.py`; `keywords_cagr.csv`, `keywords_bursts.csv` |
| Neural topic modeling | BERTopic on abstracts; topic labels and research lines. A topics-over-time helper exists but is not wired to the standard output path. | `src/core/nlp.py`; `topic_info.csv`, `topic_research_lines.csv` |
| Topic-keyword cross-tabulation | Helper to relate standardized keywords to BERTopic topics after topic assignment | `BERTopicPipeline.get_topic_keyword_matrix` in `src/core/nlp.py`; not a standard exported pipeline artifact |
| Author, country, and institution collaboration | Co-authorship networks and collaboration summaries | `src/core/network.py`; network and collaboration exports |
| Direct citation | Directed graph builder and citation scores when references resolve to corpus records | `src/core/network.py`; builder exists but is not a standard `biblio` stage |
| Cited-work co-citation | Weighted co-citation among cited references | `src/core/citations.py`; `network_cocitations.csv` |
| Bibliographic coupling | Shared-reference counts between corpus publications | `src/core/citations.py`; `network_coupling.csv` |
| Network communities and centrality | Louvain communities, PageRank, degree and betweenness measures on supported network paths | `src/core/network.py` |
| Threshold/percolation analysis | Edge-weight sweeps with component/connectivity summaries | `src/core/citations.py`; `percolation_results.csv` |

The current keyword stage measures frequency growth and bursts. It does **not** yet construct a full keyword co-occurrence network with normalized association weights, clustering, and a map. The BERTopic output is a separate document-level thematic analysis; it should not be described as a co-word map.

## Recommended next integration: co-word mapping

Co-word analysis connects terms that occur in the same publication and is a standard way to inspect a field's conceptual structure. It is the clearest next method because the pipeline already collects author keywords and standardizes them for growth analysis. The initial implementation should be an auditable, reproducible term network, with plots as a view of the network rather than the only result.

### Proposed v1 behavior

1. Reuse the existing keyword normalization path and author-keyword field. Do not silently mix author keywords, database keywords, title terms, and abstract terms in one network.
2. Count each term at most once per publication. Count each unordered pair at most once per publication, and exclude self-links.
3. Offer a documented edge association measure. Preserve the raw shared-publication count and provide a normalized option such as association strength. Record which measure was used.
4. Support a minimum document-frequency threshold and a maximum-term limit so large corpora do not create an unbounded dense pair set. Record all filtering settings in the run configuration.
5. Export the term-document counts and weighted edge list as CSV, plus a node table with term frequency and optional cluster assignment. Keep the complete computed edge list available before any visualization-only reduction.
6. Produce a static, readable map and a companion summary of terms, edges, components, and communities. Label community detection and layout as visualization/analysis choices, not as ground-truth topics.
7. Support a dedicated `coword` analysis stage and configuration replay. If author keywords are missing, report that clearly and skip this method without failing unrelated stages.
8. Add small synthetic fixtures with hand-calculated expected counts, duplicate-keyword cases, missing values, isolated terms, and deterministic replay checks.

### Decisions to make during implementation

- Whether v1 maps author keywords only (recommended for interpretable provenance) or optionally supports title/abstract terms through a separate explicit input mode.
- Which normalization should be the default for edge strength. Keep raw co-occurrence counts regardless.
- Whether to share the existing `--min-*` options or add dedicated flags such as `--coword-min-doc-frequency` and `--coword-max-terms`.
- Which plotting backend best fits the current static PDF and dashboard exports. A plot must not replace the machine-readable network files.

## Candidate follow-on methods

These are possible later additions, ordered by fit with current data and likely usefulness. They are not required for the co-word v1 scope.

1. **Thematic evolution by time slice:** build term communities per user-defined period, then quantify continuity, splits, merges, and new/lost themes. BERTopic topic-over-time exists, but this would provide a conventional keyword-map view with explicit period and matching rules.
2. **Author co-citation:** aggregate cited-author identities and map authors cited together. This requires reference parsing/disambiguation and provenance controls; current co-citation is at cited-work level.
3. **Historiographic direct-citation paths:** identify and visualize citation paths through the corpus. Requires reliable internal citation resolution and a documented path-selection rule.
4. **Co-citation and coupling normalization choices:** make association-strength or related normalization explicit for maps, while preserving raw edge counts and documenting the unit of analysis.

## Boundaries and evaluation

- These methods extend established bibliometric analysis. Their presence alone does not establish that OpenSciencePipe is more accurate or more capable than VOSviewer, bibliometrix/Biblioshiny, CiteSpace, or Gephi.
- Compare results only on matched records, matched unit of analysis, and stated normalization. Record data source, query, date, missing-keyword rate, thresholds, and software versions.
- Validate co-word calculations against hand-worked fixtures first. For external comparisons, compare term cleaning, edge weights, top terms, and communities separately; differences may arise from preprocessing and normalization rather than implementation errors.
- Do not infer causality, scientific quality, or semantic equivalence from co-occurrence alone. Treat community labels as descriptive and inspectable.

## Useful references

- Aria, M. & Cuccurullo, C. (2017). [bibliometrix: An R-tool for comprehensive science mapping analysis](https://doi.org/10.1016/j.joi.2017.08.007). *Journal of Informetrics*, 11(4), 959–975.
- Zupic, I. & Čater, T. (2015). [Bibliometric Methods in Management and Organization](https://doi.org/10.1177/1094428114562629). *Organizational Research Methods*, 18(3), 429–472.
- Cobo, M. J. et al. (2011). [Science mapping software tools: Review, analysis, and cooperative study among tools](https://doi.org/10.1016/j.joi.2011.02.007). *Journal of the American Society for Information Science and Technology*, 62(7), 1382–1402.
- Donthu, N. et al. (2021). [How to conduct a bibliometric analysis: An overview and guidelines](https://doi.org/10.1016/j.jbusres.2021.04.070). *Journal of Business Research*, 133, 285–296.
