# Bibliometric Research Pipeline: Development TODO List

This list tracks planned enhancements and advanced features to elevate the bibliometric research pipeline to a publication-grade framework.

---

## 🟥 Priority 1: Scraper Stability, Metadata Completeness & New Sources

- [x] **Add New Scrapers/Collectors**:
  - **PubMed (NCBI Entrez E-utilities)**: Essential for medical and life sciences research (public API, no keys required).
  - **Elsevier (Scopus Search API)**: High-quality citation data and keywords. Requires Elsevier API Key (`X-ELS-APIKey`).
  - **Web of Science (WoS API)**: High-impact indexing. Requires Clarivate WoS API Key.
- [ ] **API Rate Limiting & Retries**:
  - Implement exponential backoff retries (e.g. using `tenacity` or a custom retry decorator) in `src/core/collectors/` to handle `429 Too Many Requests` limits gracefully.
  - Add request rate throttling/delays.
- [ ] **Cross-Source DOI Enrichment**:
  - Update `UnifiedCollector` to run a secondary "enrichment pass." If a paper is fetched from one API but is missing an `Abstract` or `Author Keywords`, query OpenAlex or Semantic Scholar directly *by DOI* to pull and merge the missing metadata.

---

## 🟨 Priority 2: Science Mapping Methods

- [x] **Co-word mapping**:
  - Implemented in `src/core/coword.py`, `src/core/viz.py`, `src/core/exporters/coword_exporter.py`, and `AnalysisOrchestrator` (`--coword-min-freq`, `--coword-norm`), with Callon strategic diagrams and unit tests.
- [ ] **Pipeline topic-over-time export**:
  - A BERTopic topics-over-time helper exists in `src/core/nlp.py`, but the standard `nlp` stage does not currently export its results. Wire it into orchestration with an explicit output and replayable configuration if this analysis is needed.

## Implemented science-mapping capabilities (avoid duplicating these TODOs)

- [x] **Author Co-Citation Analysis (ACA)** — `src/core/author_cocitation.py`
- [x] **Keyword Thematic Evolution Across Time Slices** — `src/core/thematic_evolution.py`
- [x] **Historiographic Citation Paths (SPC)** — `src/core/historiograph.py`
- [x] **RPYS, Bradford's Law, Lotka's Law & Author Impact Metrics, Source Co-Citation** — `src/core/rpys.py`, `src/core/scientometrics.py`
- [x] **Three-Field Sankey Plot & Aggregated Bibliographic Coupling** — `src/core/three_field.py`, `src/core/aggregated_coupling.py`
- [x] **SciPy CSR + cuGraph GPU Acceleration & 10k-250k Scale / VOSviewer Benchmarks** — `src/core/gpu_graph_utils.py`, `scripts/benchmark_scale_gpu.py`, `scripts/benchmark_vs_vosviewer.py`
- [x] **Topic-keyword relationship helper** — implemented in `src/core/nlp.py`; check orchestration and exports before extending it.
- [x] **Co-authorship communities and centrality** — Louvain, PageRank, degree, and betweenness calculations exist in `src/core/network.py`.
- [x] **Community impact summary** — community-level publication/citation aggregation exists in `src/core/network.py`.
- [x] **Directed citation graph builder** — implemented in `src/core/network.py`; this is not necessarily part of the default `biblio` run.
- [x] **Country and institution collaboration graph builders** — implemented in `src/core/network.py` and used by related reporting paths.

Checkmarks here indicate code exists. They do not imply that every builder is exposed as a default CLI stage or has been benchmarked for accuracy across data sources.

---

## Priority 5: Repository Tree Reorganization & Path Decoupling

- [ ] **Categorize `scripts/` with Symlink Preservation**:
  - Partition 45+ flat scripts into functional subdirectories:
    - `scripts/env/`: Environment runners and setup (`start_local_ai_pod.sh`, `start_dev_container.sh`, `setup_keys.py`, `serve_results.py`).
    - `scripts/institutional/`: Institutional report generators (`generate_fcul_general_analysis.py`, `compile_fcul_general_report.py`, `generate_fcul_china_analysis.py`, `compile_fcul_china_report.py`, `institution_country_collab.py`).
    - `scripts/benchmarks/`: Systematic benchmark replication suite (`run_all_benchmarks.py`, `auto_validate_benchmarks.py`, `run_screening_benchmarks.py`, `run_head_to_head_baselines.py`, `evaluate_clustering_benchmarks.py`).
    - `scripts/domain_studies/`: BCI/Neurorehab manuscript scripts (`filter_bci_neurorehab.py`, `paradigm_shares.py`, `build_clean_corpus.py`, `generate_percolation_plot.py`).
  - Maintain backwards-compatible relative symlinks in `scripts/` so in-text manuscript citations (`main.tex#L97`), `Makefile` commands, and `README.md` examples never break.
- [ ] **Decouple Root `tables/` Output Target**:
  - Update `scripts/auto_validate_benchmarks.py`, `scripts/run_head_to_head_baselines.py`, and `src/core/meta_validator.py` to write into dedicated output directories while retaining fallback links.
- [ ] **Dataset & Output Namespace Partitioning**:
  - Group benchmark replication inputs in `data/` and execution runs in `outputs/` into namespaced subfolders (`data/benchmarks/`, `outputs/benchmarks/`, `outputs/institutional/`) while updating or symlinking paths in `scripts/run_head_to_head_baselines.py` and manuscript audit trails.
- [ ] **Release Artifact Quarantine**:
  - Consolidate loose release packages (`zenodo_bundle/` and `zenodo_upload_Z_PENDING/`) into a unified `releases/` folder.
