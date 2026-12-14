# Network Analysis and Graph Analytics

[Back to Wiki Home](Home.md)

## Available analyses

OpenSciencePipe has graph-building and analysis code for collaboration and citation data. Availability depends on input fields: citation maps require usable references, and author/institution/country maps require parseable authorship or affiliation data. A method implemented as a class function is not necessarily run by the default CLI pipeline; see the pipeline notes below.

| Network or analysis | Unit and relation | Current status |
|---|---|---|
| Co-authorship | Authors connected by joint publications | Built by the `network` stage; exports `network_edges.csv` and `network_nodes.csv`, with Louvain partition and centrality fields on supported paths. |
| Country collaboration | Countries connected through shared papers | Builder exists in `src/core/network.py`; used by country analysis/reporting paths where configured. |
| Institution collaboration | Institutions connected through shared papers | Builder exists in `src/core/network.py`; used by institutional analysis/reporting paths where configured. |
| Direct citation | Corpus publications connected by citation | Directed graph builder exists in `src/core/network.py`; it requires resolvable internal references and is not the same as the default co-authorship map. |
| Co-citation | Cited works connected when cited by the same corpus publication | Run by the `cocitation` stage; exports `network_cocitations.csv`. |
| Bibliographic coupling | Corpus publications connected by shared references | Builder exists and is run by the `coupling` stage after reference-matrix construction; exports `network_coupling.csv`. |
| Weight-threshold connectivity | Components and largest-component coverage across edge cutoffs | Co-citation threshold summaries and broader percolation analysis are available through the pipeline. |

## Co-authorship networks

The main `network` stage builds a weighted author graph and writes `network_edges.csv` and `network_nodes.csv`. Louvain communities, PageRank, degree centrality, and betweenness centrality are calculated on supported CPU/GPU paths. GPU availability is environment-dependent; CPU fallback is available. The analysis is descriptive and should not be read as author quality or influence without considering data coverage and metric assumptions.

Common stage selection:

```bash
uv run biblio-pipeline --file corpus.csv --stages network --output outputs/network
```

## Citation-derived networks

Co-citation and bibliographic coupling use the source-to-reference matrix. Co-citation projects it onto cited works; coupling projects it onto source publications. Both currently retain shared-reference/co-citation counts as edge weights. The code does not currently offer a normalized similarity measure as a general CLI option.

```bash
uv run biblio-pipeline --file corpus.csv --stages cocitation,coupling --output outputs/citation_maps
```

To inspect co-citation graph connectivity at specified inclusive edge weights:

```bash
uv run biblio-pipeline --file corpus.csv --stages cocitation --cocitation-min-weights 1,2,5,10 --output outputs/cocitation_sweep
```

This writes the complete computed edge list to `network_cocitations.csv` and threshold summaries to `cocitation_thresholds.csv`. The summary includes edge count, active nodes, component count, and largest-component coverage. `percolation` is a separate edge-filtering analysis and writes `percolation_results.csv` when compatible edges are available.

## Science Mapping Suite & GPU Acceleration

In addition to document co-citation, coupling, and collaboration graphs, the pipeline now includes:
- **Co-Word Mapping & Callon Strategic Diagram** (`src/core/coword.py`)
- **Keyword Thematic Evolution Across Time Slices** (`src/core/thematic_evolution.py`)
- **Author & Source Co-Citation Analysis** (`src/core/author_cocitation.py`, `src/core/scientometrics.py`)
- **Historiographic Direct Citation Paths (SPC)** (`src/core/historiograph.py`)
- **RPYS, Bradford's Law, Lotka's Law & Author Impact Metrics** (`src/core/rpys.py`, `src/core/scientometrics.py`)
- **Three-Field Sankey Plot & Aggregated Bibliographic Coupling** (`src/core/three_field.py`, `src/core/aggregated_coupling.py`)
- **Sparse CSR & `cuGraph` GPU Acceleration** (`src/core/gpu_graph_utils.py`) with automatic CPU NetworkX fallback.

## Implementation references

- [Network builders and collaboration analysis](../../src/core/network.py)
- [GPU sparse co-occurrence and cuGraph utilities](../../src/core/gpu_graph_utils.py)
- [Co-word mapping and Callon strategic diagram](../../src/core/coword.py)
- [Co-citation, coupling, and connectivity analysis](../../src/core/citations.py)
- [Analysis stage orchestration](../../src/orchestrators/analysis_orchestrator.py)
- [CLI flags reference](CLI-Reference.md)
