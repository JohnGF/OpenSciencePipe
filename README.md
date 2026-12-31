<div align="center">

# OpenSciencePipe

**Reproducible Bibliometric Science Mapping & Automated Report Generation**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25131575.svg)](https://doi.org/10.5281/zenodo.25131575)
[![CI](https://github.com/JohnGF/OpenSciencePipe/actions/workflows/ci.yml/badge.svg)](https://github.com/JohnGF/OpenSciencePipe/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![NVIDIA RAPIDS](https://img.shields.io/badge/RAPIDS-cuGraph%20%7C%20cuDF%20%7C%20cuML-76B900?logo=nvidia&logoColor=white)](https://rapids.ai/)
[![Container: Docker & Podman](https://img.shields.io/badge/container-Docker%20%7C%20Podman-2496ED?logo=docker&logoColor=white)](Containerfile)
[![Test Suite](https://img.shields.io/badge/tests-62%20collected%20(100%25)-brightgreen.svg)](tests/)
[![Target Journal](https://img.shields.io/badge/manuscript-Scientometrics-orange.svg)](https://link.springer.com/journal/11192)

<p align="center">
  <b>As simple as a search query.</b> Enter a research topic and OpenSciencePipe harvests open scholarly literature, builds sparse collaboration and citation networks (CPU <code>igraph</code> recommended; optional GPU <code>cuGraph</code>), models contextual neural themes with explicit noise isolation, and compiles a camera-ready LaTeX manuscript.
</p>

```bash
biblio-pipeline --query "brain-computer interface"
```

</div>

---

## Use-Case Quick-Pick Registry

Interactive registry &amp; benchmark matrix: **[OpenSciencePipe GitHub Pages](https://johngf.github.io/OpenSciencePipe/)** (source: [`docs/index.html`](docs/index.html)).

| Use Case | Audience | Provenance | Exact Command |
| :--- | :--- | :--- | :--- |
| **Exploratory Field Mapping** | Students &amp; researchers | Deterministic | `uv run biblio-pipeline --query "brain-computer interface" --limit 200` |
| **Exact-Corpus / Zenodo Replay** | Reviewers &amp; replication | Deterministic | `uv run biblio-pipeline --file data/collected_corpus.csv` |
| **Cross-Entitlement Merge** | Multi-lab collaborators | Deterministic | `uv run biblio-pipeline --config outputs/run/run_config.json --fetch-missing` |
| **Large-Scale GPU Graphs (10k–250k+)** | Scientometrics at scale | Deterministic | `podman run --device nvidia.com/gpu=all ... --query "..." --limit 0` |
| **PRISMA Systematic Screening** | Systematic reviewers | Deterministic / Opt-in LLM | `uv run biblio-pipeline --file data/pubs.csv --mode systematic --include-regex "..."` |
| **Random-Effects Meta-Analysis** | Evidence synthesis | Deterministic | `uv run biblio-pipeline --file data/clinical_trials.csv --mode meta` |
| **Institutional Collaboration** | Universities &amp; labs | Deterministic | `uv run biblio-pipeline --institution "Universidade de Lisboa" --year 2023` |
| **Local Web Studio &amp; Agent Skill** | Interactive &amp; agentic users | Interactive UI | `uv run python run_local.py` (or `.agents/skills/opensciencepipe/SKILL.md`) |

---

## Quick Start (Run in Seconds)

### Step 0: API Credentials Setup (2 Minutes — Don't Skip the OpenAlex Key)
OpenSciencePipe queries open scholarly literature (OpenAlex, Crossref, PubMed). Crossref and PubMed work without any setup, but **OpenAlex now needs a free API key**: without one, every request from your IP shares a tiny anonymous daily budget, and runs fail with `401 Unauthorized` after a page or two.

1. **OpenAlex key (free, $1/day of credit):** sign in at [openalex.org/settings/api-key](https://openalex.org/settings/api-key) (login is an emailed link) and copy the key.
2. Put it, plus a contact email, in `.env`:
   ```bash
   OPENALEX_API_KEY="your_key"
   OPENALEX_EMAIL="you@example.com"
   ```
3. Optional free keys that raise other rate limits: [Semantic Scholar](https://www.semanticscholar.org/product/api#api-key-form) (`SS_API_KEY`), [NCBI/PubMed](https://account.ncbi.nlm.nih.gov/settings/) (`PUBMED_API_KEY`).
4. Optional free patent keys (for `--include-patents` or `--sources uspto,epo,bigquery_patents`): [USPTO Open Data Portal](https://data.uspto.gov/) (`USPTO_API_KEY`), [EPO Open Patent Services](https://developers.epo.org/) (`EPO_CONSUMER_KEY` + `EPO_CONSUMER_SECRET`), or a GCP project ID with BigQuery enabled (`BIGQUERY_PROJECT_ID` / `--bq-project-id`, 1 TB/month free tier via `gcloud auth`).

```bash
# Guided interactive onboarding wizard:
python scripts/setup_keys.py

# Or diagnose and test configured credentials at any time:
biblio-pipeline --check-keys
```
See [API Keys & Providers Guide](docs/API_KEYS.md) for full instructions on open polite pools and optional institutional keys (Scopus, Web of Science).

---

Choose the execution environment that fits your workflow:

### Option 1: All-in-One GPU Container (Zero Setup — Recommended)
Pre-configured with NVIDIA CUDA 12.8, RAPIDS 25.06 (`cugraph`, `cudf`), PyTorch CUDA, and all dependencies. No Python version issues, no CUDA driver conflicts, and no compilation needed.

#### Docker:
```bash
# Build the container once
docker build -t opensciencepipe -f Containerfile .

# Run an analysis directly
docker run --gpus all --rm -it -v $(pwd):/app:z --entrypoint biblio-pipeline opensciencepipe \
  --query "brain-computer interface" --limit 200
```

#### Podman:
```bash
# Build the local container image once
podman build -t localhost/opensciencepipe -f Containerfile .

# Run directly
podman run --device nvidia.com/gpu=all --ipc=host --rm -it -v $(pwd):/app:z --entrypoint biblio-pipeline localhost/opensciencepipe \
  --query "brain-computer interface" --limit 200
```

#### 100% Local AI Pod (BERTopic + Ollama LLM Buckets — Zero API Costs):
For completely offline, zero-cloud synthesis with local AI:
- **Local BERTopic:** Contextual Sentence-BERT embeddings, UMAP dimension reduction, and HDBSCAN density clustering with outlier isolation (Topic $-1$).
- **Local LLM (Ollama):** Local open-weight models (e.g. `llama3.2:3b`, `qwen2.5:3b`) for zero-shot study screening and automated thematic bucket/paradigm classification.

Launch the unified pod with one command:
```bash
# 1. Start the shared Local AI Pod (launches Ollama + OpenSciencePipe networking):
./scripts/start_local_ai_pod.sh llama3.2:3b

# 2A. Run directly on your host machine against the local AI pod:
# Using local virtualenv:
.venv/bin/biblio-pipeline --file data/publications.csv \
                          --mode systematic \
                          --screen-llm \
                          --llm-topic-naming \
                          --llm-model llama3.2:3b \
                          --output outputs/my_topics

# Or using uv:
uv run biblio-pipeline --file data/publications.csv \
                       --mode systematic \
                       --screen-llm \
                       --llm-topic-naming \
                       --llm-model llama3.2:3b \
                       --output outputs/my_topics

# 2B. Or run inside the pod using the container:
podman run --pod openscience-ai-pod --device nvidia.com/gpu=all --rm -it \
  -v $(pwd):/app:z --entrypoint biblio-pipeline localhost/opensciencepipe \
  --file data/publications.csv \
                  --mode systematic \
                  --screen-llm \
                  --llm-topic-naming \
                  --llm-model llama3.2:3b \
                  --output outputs/my_topics

# 3. Clean up when finished:
./scripts/start_local_ai_pod.sh stop
```
Outputs include `tables/annex_llm_screening.tex` (thematic focus share), `tables/annex_bertopic_details.tex` (macro/micro clusters), and `data/topic_info.csv`.



---

### Option 2: Local Run via `uv` (Fastest for Local Python)
If you have Python installed, [`uv`](https://github.com/astral-sh/uv) executes the pipeline with zero manual environment management:

```bash
# Run immediately on the fly
uv run biblio-pipeline --query "brain-computer interface" --limit 100

# Or run on an existing CSV dataset
uv run biblio-pipeline --file data/sample.csv --mode meta
```

---

### Option 3: Standard Virtual Environment (`pip`)
Standard Python installation (Python 3.10+):

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .

biblio-pipeline --query "brain-computer interface" --limit 100
```

---

## Core Applications: For Researchers vs. For Universities & Institutions

OpenSciencePipe serves two distinct scholarly use cases: individual researchers synthesizing literature, and academic institutions tracking research impact and international partnerships.

### 1. For Researchers (Topic Discovery & Systematic Evidence Synthesis)

Designed for scientists, PhD candidates, and review authors needing rigorous, reproducible science mapping and evidence synthesis:

For the implemented mapping methods and a scoped proposal for the next method integration, see [Science Mapping Methods and Integration Brief](docs/SCIENCE_MAPPING_METHODS_AND_INTEGRATION.md).

| Research Workflow | CLI Flag | Capabilities & Deliverables |
| :--- | :--- | :--- |
| **Macro Science Mapping** | `--mode biblio` | Sparse collaboration and citation graphs (CPU `igraph` recommended; optional GPU `cuGraph`), PageRank centrality, Sentence-BERT NLP with HDBSCAN noise isolation (Topic $-1$), and camera-ready IEEEtran/Elsevier paper scaffold (`paper_scaffold.pdf`). |
| **PRISMA Systematic Review** | `--mode systematic` | Autonomous local LLM screening (Ollama `llama3.2:3b` at $T=0.0$), deterministic PICOS criteria filtering, and automated PRISMA 2020 flow diagrams. |
| **Quantitative Meta-Analysis** | `--mode meta` | PDF table and statistical variable extraction, DerSimonian–Laird random-effects pooling ($\tau^2$, $I^2$, Cochran $Q$), and publication-grade Forest and Funnel plots. |

```bash
# Science mapping and thematic evolution
biblio-pipeline --query "brain-computer interface" --mode biblio

# PRISMA systematic review with local zero-shot LLM screening
biblio-pipeline --query "stroke rehabilitation" --mode systematic

# Quantitative random-effects meta-analysis
biblio-pipeline --file clinical_trials.csv --mode meta
```

---

### 2. For Universities & Research Institutions (Institutional Intelligence & Collaboration Mapping)

Designed for deans, rectors, research directors, and strategic planning offices needing granular bibliometrics, international partner tracking, and accreditation evidence:

| Institutional Need | Tool / Command | Strategic Output |
| :--- | :--- | :--- |
| **Institutional Profiling** | `biblio-pipeline --institution ...` | Profiles scientific volume, international collaboration rate (% papers with foreign co-authors), and top partner countries for any faculty or school. |
| **Geopolitical Collaboration** | `scripts/institution_country_collab.py` | Granular breakdown of joint publications with partner nations (e.g. tracking collaborations with China, US, EU, UK) in any given calendar year. |
| **Research Unit Disambiguation** | `scripts/generate_fcul_china_analysis.py` | Disambiguates multi-campus or hybrid FCT units (e.g., separating FCUL vs. IST laboratories in joint institutes like CQE and MARE) and unifies Portuguese/English affiliation variants. |
| **Scientist Dyads & Connections** | Lead Researcher Mapping | Maps lead principal investigators, citation impact, and specific author-to-author co-authorship pairs (*Scientist Dyads*) between domestic and foreign researchers. |
| **Executive PDF Dossiers** | `scripts/compile_fcul_china_report.py` | Assembles raw publication CSVs, bipartite network plots, and leader tables into a camera-ready executive PDF report ready for institutional accreditation and evaluation. |

```bash
# Rapid institutional co-authorship breakdown by country
biblio-pipeline --institution "Universidade de Lisboa" --faculty "Faculdade de Ciências" --year 2023

# Deep bipartite co-authorship graph & scientist-level data export (e.g. FCUL + China)
python scripts/generate_fcul_china_analysis.py

# Compile publication-grade 5-page institutional PDF report with embedded figures & tables
python scripts/compile_fcul_china_report.py
# Output: outputs/fcul_china_2023/FCUL_China_2023_Bibliometric_Report.pdf
```

---

## Interactive Web App: Frontend + Backend (Work in Progress)

> [!NOTE]
> The CLI (`biblio-pipeline`) is the primary, production-ready, and fully validated computational engine. The full-stack Web App (Next.js frontend + FastAPI backend) is an optional visual interface currently under active development.

To inspect results interactively in your browser:

```bash
python run_local.py
```

- **Frontend Dashboard:** [http://localhost:3000](http://localhost:3000)
- **Interactive OpenAPI Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)

Under **Search & Collect**, open **Plan a review** to get a suggested workflow from your goal, evidence and comparison design. The planner uses the query, year range and per-source limit already entered on the dashboard. Download a run configuration for a supported workflow, or save a planning note while you refine the review design.

```bash
uv run biblio-pipeline --config review_run_config.json
```

For systematic screening, add a `criteria_file` to the downloaded configuration before running. For quantitative synthesis preparation, the configuration stops at a candidate effect sheet for human review. The planner is inspired by the [Right Review guidance](https://rightreview.knowledgetranslation.net/site/about).


---

## Under the Hood: Key Architectural Capabilities

For researchers and developers interested in the underlying methodology:

- **Unified Macro-to-Micro Pipeline:** Bridges exploratory science mapping (VOSviewer, CiteSpace) and confirmatory meta-analysis (RevMan, `metafor`) under a single Pydantic schema ($\mathcal{P}_i$), eliminating manual intermediate file transfers.
- **Optional GPU graph analytics.** RAPIDS provides GPU Louvain and PageRank. The [full B09 benchmark](tables/b09_full_graph_benchmark.json) compares Louvain on the same weighted graph using NetworkX, python-louvain, igraph, and cuGraph.
- **CPU co-citation.** The pipeline uses SciPy sparse projection to build weighted co-citation edges. In the [B09 construction pilot](tables/b09_cocitation_benchmark.json), direct SciPy built the full sparse graph faster than the tested CuPy path on the RTX 2060. [Benchmark script](scripts/run_b09_cocitation_benchmark.py)
- **Density-Based Noise Isolation:** Sentence-BERT embeddings clustered via HDBSCAN isolate peripheral literature into an explicit noise pool (**Topic $-1$**, averaging $32.1\%$ outlier rejection), maintaining high lexical topic diversity ($\overline{\text{TD}} = 0.80$) without forced assignment.
- **Local Zero-Shot Screening:** Integrates local open-weight LLMs (Ollama `llama3.2:3b` at $T=0.0$) with structured JSON schemas, producing deterministic, auditable decisions with zero cloud API costs and zero private data leakage.
- **Automated Publication Typesetting:** Assembles figures, formatted tables, and citations directly into camera-ready LaTeX manuscripts (`paper_scaffold.pdf`).

---

## System Architecture

```mermaid
flowchart TD
    %% Inputs
    subgraph Inputs ["1. Data Inputs"]
        in_query["Search Query & Filters\n(Declarative Single Query)"]
        in_file["Local Dataset\n(CSV / Parquet / RIS)"]
    end

    %% Shared Core Infrastructure
    subgraph Core ["2. Unified Ingestion & Preprocessing"]
        scraping["Unified Asynchronous Harvester\n(OpenAlex, Crossref, Semantic Scholar, PubMed)"]
        ingest["Pydantic Schema Validation (P_i)\n& Two-Stage Deduplication (DOI + Levenshtein >= 0.92)"]
    end

    %% Mode Selection & Dispatcher
    subgraph Dispatcher ["3. Dispatcher (--mode)"]
        mode_biblio["Mode: 'biblio'\n(Scientometrics)"]
        mode_slr["Mode: 'systematic'\n(PRISMA Review)"]
        mode_meta["Mode: 'meta'\n(Meta-Analysis)"]
    end

    %% Specialized Pipelines
    subgraph BiblioPipeline ["4A. Bibliometric Pipeline"]
        b_nlp["GPU BERTopic NLP\n(Sentence-BERT + UMAP + HDBSCAN Topic -1 Noise)"]
        b_net["Co-Authorship & Citation Graphs\n(RAPIDS cuGraph CSR Modularity Q & PageRank)"]
        b_doc["IEEEtran / Elsevier Paper Scaffold\n(paper_scaffold.pdf)"]
    end

    subgraph SystematicPipeline ["4B. Systematic Review Pipeline"]
        s_picos["Deterministic Regex & Cosine Filters"]
        s_llm["Local Zero-Shot LLM Screening\n(Ollama T=0.0 + JSON Schema)"]
        s_flow["PRISMA 2020 Flow Accounting"]
        s_doc["PRISMA SLR Manuscript Scaffold"]
    end

    subgraph MetaPipeline ["4C. Quantitative Meta-Analysis Pipeline"]
        m_parse["PDF Section & Table Parsing (PyMuPDF)"]
        m_ext["Multi-Domain Variable Extractor\n(Economics beta, Clinical d / OR / RR, ML Acc)"]
        m_stat["DerSimonian-Laird Random Effects\n(Tau^2, I^2, Cochran Q, Egger Intercept)"]
        m_viz["Forest & Funnel Plots"]
        m_doc["Meta-Analysis Manuscript Scaffold"]
    end

    %% Connections
    in_query --> scraping --> ingest
    in_file --> ingest
    ingest --> Dispatcher

    Dispatcher -->|--mode biblio| mode_biblio --> b_nlp & b_net --> b_doc
    Dispatcher -->|--mode systematic| mode_slr --> s_picos --> s_llm --> s_flow --> s_doc
    Dispatcher -->|--mode meta| mode_meta --> m_parse --> m_ext --> m_stat --> m_viz --> m_doc
```

## Quickstart Commands

```bash
# Install dependencies
uv venv && uv pip install -e .

# Run the Web App (Frontend + Backend)
python run_local.py

# Run a query with the CLI
uv run biblio-pipeline --query "brain-computer interface" --limit 200 --start-year 2020 --end-year 2025
```

## Project Structure
To keep Git tracking lightweight and clean, the repository is structured as:
- `/src`: Core source code (API, pipeline orchestration, viz, collectors, network engines).
- `/tests`: Test suites covering extractors, parsing utilities, and query pipelines.
- `/notebooks`: Contains research Jupyter notebooks (`Authors`, `Citations`, `Keyword`, etc.).
- `/scripts`: Miscellaneous scripts and classifiers.
- `/data` & `/pipeline_results`: Ignored directories for fetched raw datasets and run plots/graphs.
- `/frontend`: Next.js web application for the dashboard.
---

## Multi-Domain Quantitative Extraction Engine

The variable extractor ([`src/core/extraction.py`](src/core/extraction.py)) standardizes diverse domain outputs into universal effect metrics ($\hat{\theta}$ / Cohen's $d$):

| Scientific Domain | Extracted Primary Variables | Mathematical Standardization |
| :--- | :--- | :--- |
| **Economics & Public Policy** *(e.g., Minimum Wage, Rent Control)* | Regression $\beta$, Standard Error $SE(\beta)$, $\% \Delta$, Elasticity $\epsilon$, $t$-stat | $d \approx \frac{2 \cdot t}{\sqrt{N}}$ where $t = \frac{\beta}{SE(\beta)}$ |
| **Biomedical & Clinical Trials** *(e.g., Vaccine Efficacy, Drug Safety)* | Sample sizes $N_1, N_2$, Mean $\pm$ SD, Odds Ratio (OR), Risk Ratio (RR) | $d = \frac{\ln(\text{OR}) \cdot \sqrt{3}}{\pi}$ (Chinn conversion) |
| **Machine Learning & Engineering** *(e.g., BCI Decoding, Classification)* | Accuracy $\% \Delta$, F1-score, Area Under Curve (AUC), SNR (dB) | $d \approx (\text{Accuracy} - 0.50) \times 2.5$ |

---

## Landmark Empirical Benchmark Suite (30 Evaluations)

OpenSciencePipe is validated across 26 published bibliometric landmark studies and 4 canonical meta-analyses across 11 software families:

| Software Ecosystem | Primary Paradigm | Benchmark Studies ($N$) | Representative Benchmark Corpora |
| :--- | :--- | :---: | :--- |
| **VOSviewer** | Static Spatial Clustering | 9 | Blockchain, Dentistry, ChatGPT Medicine, GenAI Education, Social Work |
| **CiteSpace** | Burst Dynamics & Time Slicing | 4 | Biochar Heavy Metals, Soil Microplastics, EEG Decadal, Solar Power |
| **Bibliometrix** | Macro Scientometrics & Laws | 2 | Atmospheric CO2, Digital Transformation State-of-the-Art |
| **SciMAT** | Thematic Evolution Quadrants | 2 | Mobile Commerce Mapping, Distance Learning Multi-Period |
| **CitNetExplorer** | Direct Citation Ancestry | 1 | Direct Citation Lineages in Informetrics |
| **Gephi** | Complex Network Modularity | 1 | Business Research Collaboration Modularity ($Q$) |
| **Bibexcel / Pajek** | Scripted Matrix Extraction | 1 | Precision Agriculture Drone Literature |
| **Rayyan** | Machine-Assisted Screening | 1 | Neurodegenerative Machine Learning Triage ($118$ eligible studies) |
| **ASReview** | Active-Learning Screening | 1 | Adolescent Cyberbullying Behavioral Synthesis |
| **PRISMA Consensus**| Systematic Review Screening | 2 | Nosocomial Infection Global Prevalence, Parkinson's Disease EEG |
| **RevMan / `metafor`**| Random-Effects Meta-Analysis | 6 | BCG Vaccine, Minimum Wage, Rosiglitazone Risk, Psychotherapy, BCI Stroke, Rent Control |
| **Total Suite** | **Multi-Field Benchmark** | **30** | **Complete Coverage Across 11 Methodological Software Paradigms** |

---

## Test Suite & Reproducibility

Run the regression and unit test suite:

```bash
# Using uv (fastest)
uv run pytest -q

# Using standard virtual environment
pytest tests/
```

The test suite (`62` collected unit and integration tests) covers async collectors, schema validation, network extraction, disambiguation, EGM matrix generation, meta-analytic statistical pooling, and reproducible `run_config.json` / `--zenodo` workflows.

### Reproducible Runs & Collaborative Merging (`run_config.json`)

Every pipeline run automatically saves a credential-free `<output_dir>/run_config.json` containing the query, year bounds, screening/NLP/network parameters, output dataset path, and per-source collection status (`success`, `missing_key`, `skipped`, `empty`, `error`).

```bash
# Replay a saved run (or override specific flags such as the year window)
uv run biblio-pipeline --config outputs/pipeline_results/run_config.json --start-year 2025 --end-year 2026 --output outputs/run_2025_2026

# Collaborator workflow: fetch only missing/key-gated sources (e.g. Scopus/WoS) and merge + deduplicate with the prior dataset
uv run biblio-pipeline --config author_a/run_config.json --fetch-missing --output outputs/combined

# Or explicitly target/skip sources and merge with one or more local datasets
uv run biblio-pipeline --config author_a/run_config.json --sources web_of_science,scopus --merge-file author_a/data/publication_dataset.csv --output outputs/combined
```

### Choose topic granularity

The initial BERTopic clustering uses a minimum cluster size of ten by default. To explore smaller themes on the same saved corpus:

```bash
uv run biblio-pipeline --file corpus.csv --stages nlp --topic-min-cluster-size 3 --output outputs/topics_size3
uv run biblio-pipeline --config outputs/topics_size3/run_config.json --output outputs/topics_size3_replay
```

The run configuration records the minimum cluster size. HDBSCAN's effective `min_samples` follows that size because the pipeline leaves it unset. The `--subcluster-threshold` flag separately controls when to split oversized topics after the initial fit.

### Measure co-citation graph reduction

```bash
uv run biblio-pipeline --file corpus.csv --stages cocitation --cocitation-min-weights 1,2,5,10 --output outputs/cocitation_sweep
```

This saves the full graph to `network_cocitations.csv` and the summary to `cocitation_thresholds.csv`. Each cutoff is inclusive. The summary records the retained edges, active references, connected components, largest component size, and percentage of active references in that component. Replay uses the same cutoffs from `run_config.json`.

### Pool a reviewed effect-size sheet

To prepare a review sheet from bibliographic records, run:

```bash
uv run biblio-pipeline --mode meta --meta-review-only --file corpus.csv --output outputs/meta_candidates
```

Open `meta_effects_for_review.csv` and check eligibility and candidate values against the source papers. The extractor suggestions are kept in separate columns, and the final effect, variance, measure, and source location fields start blank. Keep the eligible studies and complete the final fields before pooling.

After checking candidate effects against the source studies, save one independent estimate per study in a CSV with `study_id`, `effect`, `variance`, and `effect_measure`. Record the sampling variance, which is the square of the standard error. Use one measure throughout: `smd`, `mean_difference`, `log_rr`, `log_or`, or `fisher_z`. Supply log ratios for the two ratio measures. Keep source locations, reviewer notes, and other provenance in additional columns.

```bash
uv run biblio-pipeline --meta-effects-file reviewed_effects.csv --output outputs/reviewed_meta
uv run biblio-pipeline --config outputs/reviewed_meta/run_config.json --output outputs/reviewed_meta_replay
```

This local-file workflow validates IDs, effects, and variances, then writes pooled results, forest and funnel plots, and `data/meta_analysis_study_inputs.csv` with the supplied provenance and calculated weights. It skips PDF retrieval and extraction. Checking eligibility, effect direction, input independence, and source accuracy remains part of study review.

### Reproducing the Paper 4 Tables

The [v1.2.0 archive](https://doi.org/10.5281/zenodo.25131575) supplies the frozen corpus CSVs and archived topic exports. When using a separate source checkout, restore these inputs from the repository root:

```bash
unzip -n /path/to/opensciencepipe_qss_replication_v1.2.0.zip 'data/collected_*.csv' 'outputs/*'
```

The Paper 4 thematic replication bundle includes the six required corpus CSVs and six archived topic exports alongside the revised evaluator, saved results, generated tables, and manuscript. From the bundle root, run `make tables` to regenerate the tables from the saved results. To rerun both BERTopic minimum cluster sizes (10 and 3) and the LDA comparisons for seeds 42–46, install the pipeline dependencies and make the `all-MiniLM-L6-v2` model available:

```bash
uv run python scripts/evaluate_stability_and_disambiguation.py --task stability --output /tmp/paper4-thematic-rerun.json
python3 scripts/render_thematic_seed_tables.py --input /tmp/paper4-thematic-rerun.json --output-dir /tmp/paper4-thematic-tables
```

The optional `--check-archive` flag fails if seed 42 differs from the older topic exports. The article reports the new shared-input runs and records the differences in the saved JSON.

The [Louvain benchmark](scripts/run_b09_full_graph_benchmark.py) expects the frozen 57,601-record B09 corpus (`data/paper3_clean_corpus.csv`, record-ID SHA-256 `52e6978dc9b6dac6d8867bc6d8ed52c3e98e66fc7422bb1273e1ea1ce1116553`, archived in Zenodo v1.2.0 or pass its gzip CSV via `--corpus`) and uses `igraph==1.0.0` plus cuDF, cuGraph, and CuPy for the GPU comparison. To collect CPU-only results, pass `--cpu-only --json /tmp/b09_cpu.json --table /tmp/b09_cpu.tex`. The [co-citation benchmark](scripts/run_b09_cocitation_benchmark.py) uses SciPy for the CPU paths and CuPy for the GPU pilot.

---

## Science Mapping Suite & Cross-Platform Quickstart

### Plug-and-Play Install (Linux, Windows, macOS)
OpenSciencePipe installs cleanly with [`uv`](https://docs.astral.sh/uv/) and automatically uses the CPU sparse (`scipy.sparse` + NetworkX) backend when RAPIDS `cuGraph` is not present:

```bash
git clone https://github.com/JohnGF/OpenSciencePipe.git
cd OpenSciencePipe
uv sync

# Run science-mapping stages on a local CSV (tested on Linux & Windows 11)
uv run biblio-pipeline --file your_corpus.csv --output outputs/run_1 \
  --stages coword,thematic_evolution,author_cocitation,historiograph,rpys,three_field,scientometrics,aggregated_coupling
```

For large corpora (50k–250k+ papers) with an NVIDIA GPU, launch the RAPIDS `cuGraph` container (`bash scripts/start_dev_container.sh`) and run via `podman exec biblio-dev python ...`.

### Included Science-Mapping Methods
- **Co-Word Mapping & Callon Strategic Diagram** (`--coword-min-freq`, `--coword-norm`): `association_strength`, `salton_cosine`, `jaccard`, `equivalence_index`, Louvain clustering, and 4-quadrant Callon centrality/density classification (`src/core/coword.py`).
- **Keyword Thematic Evolution Across Time Slices** (`--evolution-periods`): Cobo inclusion index & Jaccard transitions tracking `persisting`, `split`, `merge`, `emerged`, and `disappeared` themes (`src/core/thematic_evolution.py`).
- **Author & Source Co-Citation Analysis** (`--aca-min-citations`): scholar- and journal-level co-citation networks (`src/core/author_cocitation.py`, `src/core/scientometrics.py`).
- **Historiographic Citation Paths** (`--historiograph-top-n`): chronological `cited -> citing` DAG with Hummon–Doreian Search Path Count (SPC) main-path extraction (`src/core/historiograph.py`).
- **RPYS, Bradford's Law, Lotka's Law & Author Impact (`h`/`g`/`m`-index, dominance)** (`src/core/rpys.py`, `src/core/scientometrics.py`).
- **Three-Field Sankey Plot & Aggregated Bibliographic Coupling** (`--three-field-top-n`, `--agg-coupling-entity {source,author,country}`): (`src/core/three_field.py`, `src/core/aggregated_coupling.py`).

### Scale & Tool Benchmarks
- **10k–250k Paper Scale Benchmark** (CPU NetworkX vs. SciPy CSR vs. `cuGraph` GPU):
  ```bash
  podman exec biblio-dev python scripts/benchmark_scale_gpu.py --sizes 10000,50000,100000,250000 --mode both
  ```
- **Head-to-Head Clustering Parity vs. VOSviewer** (requires `VOSviewer.jar` in `tools/vosviewer/`):
  ```bash
  uv run python scripts/benchmark_vs_vosviewer.py --sizes 10000,50000,100000,250000
  ```

---

## Citation

If you use OpenSciencePipe in your research, please cite our landmark manuscript:

```bibtex
@article{farinha2026opensciencepipe,
  author    = {João Garcia Farinha and Carlos Duarte},
  title     = {OpenSciencePipe: An End-to-End Computational Framework for Reproducible Bibliometric Science Mapping},
  journal   = {Scientometrics},
  year      = {2026},
  note      = {Under Review}
}
```

```bibtex
@software{opensciencepipe2026,
  author    = {João Garcia Farinha and Carlos Duarte},
  title     = {OpenSciencePipe: Autonomous Science Mapping and Evidence Synthesis Pipeline},
  year      = {2026},
  url       = {https://github.com/JohnGF/OpenSciencePipe}
}
```
