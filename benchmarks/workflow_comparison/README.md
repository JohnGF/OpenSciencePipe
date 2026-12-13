# OpenSciencePipe, Biblioshiny, and pyBiblioNet

This comparison covers the OpenSciencePipe research workflow and adjacent features that affect setup and replay. It distinguishes published capabilities from local tests. An entry marked “not established” means the examined interfaces and papers did not establish the capability. It does not assert that a feature is unavailable in every version.

## Reproduce the checks

From the repository root, install OpenSciencePipe's normal Python dependencies. Use R with bibliometrix 5.6.0 and a separate Python environment with pyBiblioNet 1.0.6. The verified pyBiblioNet graph path needed only the pinned package plus requests, tqdm, NetworkX, NumPy and SciPy. Optional text and graph-clustering dependencies are outside this runner.

```bash
uv run python benchmarks/workflow_comparison/run.py \
  --rscript /path/to/Rscript \
  --pybiblionet-python /path/to/pybiblionet/bin/python \
  --output /tmp/opensciencepipe-workflow-comparison.json
```

The runner uses only local inputs and temp files. It checks canonical weighted-edge identity between OpenSciencePipe and bibliometrix, verifies the three co-author pair sets and their weight conventions, and checks pyBiblioNet's native directed citation links against the input lists. Runtime measurements are separate from the automated correctness checks. The recorded timings are a snapshot for the named host. All runs use CPU.

`references.tsv` and `authors.tsv` contain anonymous labels with no titles, DOIs, or named authors. The reference fixture is based on 256 records sampled with pandas seed 42 from the frozen B09 corpus after excluding missing DOI and reference fields and deduplicating DOIs, then sorted by DOI. The author fixture uses the same papers with author identifiers frozen from the OpenSciencePipe normalization step. The reference fixture retains per-paper citation incidence, and the author fixture retains per-paper co-authorship incidence. Author identity resolution is outside this comparison.

The separate browser smoke test loaded a Biblioshiny-native RDS view of the 256-record pilot and rendered the 50-node co-citation plot. The Pajek download link remained inactive during the automated session. The instrumented timing excludes that UI path. The browser check confirms loading and rendering; it provides no estimate of manual interaction cost.

### Optional browser check

From this directory, run `Rscript prepare_browser_fixture.R /tmp/osp-browser.rds`. Start `bibliometrix::biblioshiny()` in R and open **Data → Data Import or Load Files**. Select **Load a bibliometrix collection**, choose the RDS file, click **Apply**, and verify 256 imported documents. Open **Intellectual Structure → Co-citation Network**. Select **Papers**, use 50 nodes, and run the view. The isolated browser pilot rendered a network with these settings. Pajek export was not verified. Use the script-based comparison above for exact edge validation.


## Feature inventory

| Capability | OpenSciencePipe | Biblioshiny / bibliometrix 5.6.0 | pyBiblioNet 1.0.6 |
|---|---|---|---|
| Start from a search | CLI query, year range, source selections, and per-source limit | GUI retrieval documented for OpenAlex, PubMed, and Dimensions | Python OpenAlex retrieval with query generation and caching |
| Start from saved records | CSV/Parquet, external references CSV, Zenodo record import | Source-specific imports, saved R collections and spreadsheets | Native OpenAlex-shaped article dictionary or cached retrieval output |
| Merge sources and deduplicate | File merge and DOI/title deduplication | GUI merge of imported collections, reference disambiguation documented in SAAS | OpenAlex collection path and export utilities, cross-source merge not established |
| Resume incomplete sources | Uses saved per-source status and retries eligible sources with the original query | Targeted missing-source retry not established in the inspected workflow | Query cache available, targeted cross-source retry not established |
| Direct citation graph | Citation-path outputs | Historiograph and citation matching outputs | Native directed article citation graph, tested export to GML |
| Reference co-citation | Full weighted graph, tested | Native weighted reference co-citation, tested identical to OpenSciencePipe on the pilot | Separate native reference co-citation builder not established |
| Co-authorship | Weighted by shared papers | Weighted by shared papers | Native author-pair graph, exported without shared-paper counts in the pilot |
| Bibliographic coupling | Available in pipeline outputs where configured | Native document, author, source, and country analyses | Native coupling construction not established in inspected graph entry points |
| Graph reduction / inspection | Preserve complete edge list, sweep weights and report retained edges, active nodes and connected components | GUI node budget and edge filters, configurable normalization and layout, network export | Root/base selection, layouts and clustering, GML export to tools such as Gephi |
| Community and centrality analysis | Louvain, PageRank, degree and betweenness, optional GPU for supported operations | Network clustering, layouts and centrality through R and browser workflows | Louvain and additional algorithms, graph metrics and cluster exports |
| Topics and abstract text | BERTopic with an explicit unassigned class, optional subclustering and local topic naming | Conceptual structure, thematic maps, term extraction and thematic evolution | Keyword/topic analyses and graphical exploration using OpenAlex topics and abstract analysis |
| Longitudinal and geographic analysis | Temporal summaries, country and collaboration analysis | Thematic evolution and geographic and collaboration summaries | Article and topic trends, author and country-related analysis |
| Screening and quantitative synthesis | Additional pipeline modes for screening and meta-analysis, outside this graph pilot | SAAS appraisal and filters, equivalent evidence-screening and quantitative synthesis not established | Title/topic retrieval and filtering, evidence screening and quantitative synthesis not established |
| Visual and machine-readable artifacts | Edge CSVs, figures, tables and editable LaTeX/PDF scaffold | Interactive views, tables, figure and network downloads, reports and collection export | Python charts, CSV metadata/metrics, GML network and embedded layout positions |
| Replay and sharing | Automatically generated credential-free run manifest, local-file replay and source status; keep the referenced files | SAAS paper documents parameter and session facilities; backend replay with explicit R script tested | Share code, saved input and explicit options; edge replay tested; default layout positions changed |
| Agent use and unattended runs | CLI can be invoked via an external skill; local-file analysis and replay tested without prompts | GUI is interactive, and bibliometrix provides a scriptable backend | Python API and scripts support unattended execution |
| Runtime prerequisites | Python environment; API keys for gated retrieval; TeX for PDF; model weights or GPU stack for optional paths | R for backend and Shiny plus supplemental GUI packages for desktop browser workflow | Python and graph dependencies; OpenAlex credentials for live retrieval; additional dependencies for text and clustering functions |

Sources: [OpenSciencePipe CLI](../../src/cli.py), [OpenSciencePipe README](../../README.md), [Biblioshiny SAAS paper](https://www.sciencedirect.com/science/article/pii/S1751157726000702), [Biblioshiny R documentation](https://search.r-project.org/CRAN/refmans/bibliometrix/html/biblioshiny.html), [pyBiblioNet paper and examples](https://arxiv.org/html/2601.16990v1).

## Workflow and replay check

**Common input.** A frozen subset of 256 B09 records with reference fields. The construction timing uses the same canonical reference labels and reference lists in a shared TSV. The authorship pilot uses frozen author identities, so it tests graph construction only.

| Task | OpenSciencePipe | Biblioshiny / bibliometrix | pyBiblioNet |
|---|---|---|---|
| First co-citation graph | Local corpus → one CLI command → full weighted CSV, figures, run settings and three-page PDF scaffold | Adapt reference list to `CR` → call `biblioNetwork` → export upper triangle to CSV. Browser offers an imported collection, graph controls and Pajek export | Adapt references to native article dictionaries → direct citation graph → GML. Reference co-citation would require an additional projection |
| Repeat the run | Reuse generated manifest and original corpus, changing only output directory. Verified byte-identical weighted edges | Reuse input and saved R script. Verified byte-identical weighted edges. GUI replay across two sessions is a separate test | Reuse native JSON and script. Verified identical coauthor pairs, with different default layout positions |
| Inspect graph reduction | Weight cutoff applied to the full projection, with explicit counts for retained edges, active nodes and components in the B09 sweep | The tested browser form defaults to 50 nodes with a configurable maximum of 1,000. The 50-node backend view had 90 edges at weight ≥2, while the full projection had 734 | Native graph scope selection and custom analysis; GML export supports inspection in a separate viewer |
| Recovery after unavailable source | Explicit retry via saved source status and `--fetch-missing`. Existing fixture test verifies only missing sources are selected and their records merge | The published workflow documents import/collection management; recovery after an interrupted live harvest was not exercised | Cache and retrieval paths are documented; interruption and recovery were not exercised |

All three produced the same 3,860 unordered coauthor pairs on the frozen identities. OpenSciencePipe and bibliometrix also agreed on every weight. pyBiblioNet's native export had no shared-paper-count weights. On co-citation, OpenSciencePipe and bibliometrix both produced all 395,936 weighted edges.

## Timing

Five measured repetitions after one warm-up per tool. Order alternated and the same machine and normalized CSV were used. All 12 canonical edge exports matched byte for byte. Times are medians in seconds. Script wall time includes interpreter and package initialization as well as export; it excludes GUI, network queries and document generation.

| Equivalent weighted co-citation task | Import and adaptation | Native construction | Canonical sorting and CSV export | Script wall time |
|---|---:|---:|---:|---:|
| OpenSciencePipe | 0.015 | 0.316 | 1.563 | 2.497 |
| bibliometrix | 0.006 | 0.146 | 1.826 | 5.865 |

The host was an AMD Ryzen 7 3700X. The Python path used Python 3.12.13, SciPy 1.18.1 and pandas 3.0.6. The R path used R 4.5.3 and Matrix 1.7.6. The script-wall ranges were 2.37–2.64 s and 5.37–6.37 s, respectively. [Raw timing results and input/output hashes](results.json).

OpenSciencePipe construction materializes an edge table with metadata. Bibliometrix construction returns a sparse matrix. The canonical exports are equivalent; their intermediate representations differ. The R backend built the matrix faster on this input. Process startup and the wrapper change the ordering for the complete timed scripts. These are pilot timings on 256 records, not a basis for a general performance claim.

The separate real OpenSciencePipe CLI run reported 12.61 s for its instrumented stages, including figures and PDF scaffold; replay reported 12.08 s. Interpreter startup is outside that profile. Neither is comparable to the timed scripts above. The CLI completed with a warning from the temporal figure exporter. pyBiblioNet's native direct citation run and spring layout are different work and are excluded from the co-citation timing table.

## Setup and unattended operation

| Question | Evidence from the pilot |
|---|---|
| Which started with the least setup here? | OpenSciencePipe was already installed. pyBiblioNet's full dependency resolution failed on an optional analysis dependency for this task; the pinned graph wheel and its graph dependencies ran in an isolated Python environment. Biblioshiny required an isolated R installation and supplemental GUI libraries before the browser page loaded. These machine-specific observations are not clean-install rankings. |
| Can it run without intervention after setup? | OpenSciencePipe's local CLI and config replay, the bibliometrix R script, and the pyBiblioNet Python script all completed unattended. Biblioshiny presents interactive controls in the browser. |
| What does another person need? | OpenSciencePipe: manifest, corpus and runtime, with a path override if moved. Bibliometrix: adapted data, saved script and R packages; a GUI handoff also needs the recorded view settings. pyBiblioNet: adapted or cached article data, script and Python packages; record layout settings separately if visual repeatability matters. |
| What remains unmeasured? | Novice task completion and time-on-task, clean first setup on equivalent machines, live multi-API failure recovery across tools, portability of GUI configurations and complete report replay. |

## What the paper can say

The comparison shows edge parity on a shared input and identifies a practical workflow difference. OpenSciencePipe preserves the full weighted edge list and can report what is retained across thresholds. It automatically saved the run settings and produced an editable scaffold from the same local CLI run. Bibliometrix already provides equivalent graph construction and can reproduce its output from an R script. Use “fewer manual hand-offs in the tested OpenSciencePipe CLI path” only with the explicit workflow shown above. A claim about ease for first-time researchers needs a timed task with participants.
