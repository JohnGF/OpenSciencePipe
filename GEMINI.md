# Bibliometric Research Pipeline: Project Mandates

## 1. Architecture Overview
The project is a modular, schema-driven Python pipeline for bibliometric research, utilizing GPU acceleration (RAPIDS) for network analysis and advanced NLP (BERTopic) for topic modeling.

- **`src/core/collectors/`**: Modular API interfaces (OpenAlex, Semantic Scholar, Crossref, PubMed, IEEE, ACM, Scopus, Web of Science, arXiv, bioRxiv, plus opt-in patent collectors USPTO Open Data Portal, EPO Open Patent Services, and Google Patents on BigQuery).
- **`src/core/exporters/`**: Modular single-responsibility LaTeX table exporters (one script per table).
- **`src/core/latex_exporter.py`**: Lightweight IEEEtran LaTeX paper scaffold orchestrator.
- **`src/core/collection.py`**: `UnifiedCollector` for multi-source fetching and deduplication.
- **`src/core/ingestion.py`**: Data loading and Pydantic schema validation.
- **`src/core/nlp.py`**: BERTopic modeling and CAGR calculations.
- **`src/core/network.py`**: GPU-accelerated co-authorship networks via `cuGraph`.
- **`src/core/gpu_graph_utils.py`**: SciPy CSR (`X.T @ X`) sparse co-occurrence and `cuGraph` Louvain/centrality helpers with CPU NetworkX fallback.
- **`src/core/coword.py`**, **`author_cocitation.py`**, **`thematic_evolution.py`**, **`historiograph.py`**, **`rpys.py`**, **`three_field.py`**, **`scientometrics.py`**, **`aggregated_coupling.py`**: Full science-mapping & scientometric suite (co-word + Callon strategic diagram, ACA, keyword thematic evolution, historiographic SPC paths, RPYS, Three-Field Sankey, Bradford/Lotka laws + Source Co-citation, and aggregated bibliographic coupling).
- **`src/core/viz.py`**: Centralized visualization logic (`plot_circular_community_network`, `plot_cocitation_network`, `plot_coword_network`, `plot_strategic_diagram`, etc.).
- **`src/pipeline.py`**: Orchestration layer with CLI support.
- **`src/ui/app.py`**: Flet-based GUI for autonomous collection and pipeline execution.

### Expected Output Directory Structure (`outputs/<run_name>/`, e.g., `outputs/pipeline_results/`)
- **`figures/`**: PDF and PNG visual plots (`Figure_1.pdf` through `Figure_25.pdf`).
- **`tables/`**: Formatted LaTeX `.tex` table snippets (`tab_top_references_pagerank.tex`, `annex_*.tex`).
- **`data/`**: Intermediate CSV raw data files (`network_nodes.csv`, `topic_info.csv`, `keywords_cagr.csv`).
- **`paper_scaffold.tex`**: Master IEEEtran camera-ready LaTeX template.
- **`paper_scaffold.pdf`**: Final compiled 10-page manuscript.

## 2. Key Features
- **Autonomous Collection**: Fetch papers by query and year range from OpenAlex and Semantic Scholar.
- **Unified Schema**: All collectors map data to a standard format (Title, Abstract, Authors, Year, Affiliations, DOI, Cite Count).
- **GPU Acceleration**: Uses `cudf` and `cugraph` for high-performance network analysis.
- **Deduplication**: Automatically merges records from multiple sources based on DOI and Title.

## 3. Workflow Commands

### Run directly on Host Machine (Recommended)
You can run the entire application (both the FastAPI backend and Next.js frontend concurrently) directly on your machine's hardware:
```bash
python run_local.py
```
This script automatically resolves dependencies, handles environments, and runs both servers concurrently.

To run the CLI pipeline directly on the hardware:
```bash
# Universal (using local virtualenv)
.venv/bin/biblio-pipeline --query "brain-computer interface" --limit 100 --start-year 2020 --end-year 2024
.venv/bin/biblio-pipeline --file data/collected_brain-computer_interface.csv

# Modern Alternative (if you have 'uv' installed)
uv run biblio-pipeline --query "brain-computer interface" --limit 100 --start-year 2020 --end-year 2024
uv run biblio-pipeline --file data/collected_brain-computer_interface.csv
```

### Run via Container (Legacy)

#### Run GUI (Web Mode)
```bash
podman run -it --rm --device nvidia.com/gpu=all -p 8550:8550 -v .:/app:z biblio-pipeline
```

#### Run CLI (Backend)
```bash
podman run -it --rm --device nvidia.com/gpu=all -v .:/app:z --entrypoint /bin/bash biblio-pipeline
# Inside container:
python -m src.pipeline --query "brain-computer interface" --start-year 2020 --end-year 2024 --limit 100
```

## 4. Hybrid Development Workflow (Recommended)
For the best developer experience, use a hybrid setup:

### A. Backend (Container with Auto-Reload)
Run the FastAPI server inside the container but mount your local source code. This enables GPU access with instant code updates:
```bash
podman run -it --rm \
  --device nvidia.com/gpu=all \
  -v .:/app:z \
  -p 8000:8000 \
  -e OPENALEX_EMAIL="your-email@example.com" \
  --entrypoint uvicorn \
  biblio-pipeline src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### B. Frontend (Local Next.js)
Run the frontend on your host machine for the fastest HMR (Hot Module Replacement):
```bash
cd frontend
npm install
npm run dev
# Dashboard accessible at http://localhost:3000
```

## 5. Development Standards
- **Adding Sources**: New collectors should be added to `src/core/collectors/` and registered in `UnifiedCollector`.
- **Validation**: Always validate data using `PublicationSchema` before processing.
- **GPU Safety**: RAPIDS libraries (`cudf`, `cugraph`) are installed only inside the `biblio-pipeline` Podman container, not in the host `uv`/`.venv` environment. To run GPU scripts (`cugraph`, `cudf`), start the persistent dev container with `bash scripts/start_dev_container.sh` and execute via `podman exec biblio-dev python <script.py>` (e.g., `podman exec biblio-dev python scripts/run_head_to_head_baselines.py`).
- **Modularity**: Keep core analysis logic independent of the UI or CLI entrypoints.
- **Annotated PDFs**: To read user highlights, underlines, and sticky notes from annotated manuscript PDFs, use `.venv/bin/python` with `pymupdf` (`annot.info.get("content")` plus `annot.vertices` quad-points intersected against `page.get_text("words")`).
- **Formatting**: Do not use emojis in any responses, code comments, logs, or documentation.

