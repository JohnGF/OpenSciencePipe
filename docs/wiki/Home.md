# OpenSciencePipe Documentation

OpenSciencePipe is a reproducible scholarly literature collection and analysis workflow. The repository includes science-mapping, systematic-review, and meta-analysis paths. Availability of each analysis depends on the fields present in the input records.

## Guides

- [Architecture](Architecture.md) — pipeline components and data flow.
- [Collectors](Collectors.md) — scholarly metadata sources and collection.
- [Network Analysis](Network-Analysis.md) — co-authorship, citation-derived networks, and connectivity analysis.
- [Topic Modeling](Topic-Modeling.md) — BERTopic, keyword growth/bursts, and screening distinctions.
- [Web Dashboard and Visualization](Web-Dashboard-and-Visualization.md) — local dashboard and visual outputs.
- [CLI Reference](CLI-Reference.md) — common flags and stages.
- [Science Mapping Methods and Integration Brief](../SCIENCE_MAPPING_METHODS_AND_INTEGRATION.md) — current method inventory and proposed co-word mapping scope.

## Quick start

Run the local application with the repository's configured environment:

```bash
python run_local.py
```

Or run collection and analysis through the CLI:

```bash
uv run biblio-pipeline --query "brain-computer interface" --limit 100 --start-year 2020 --end-year 2025 --mode biblio
```

For reproducible reruns, preserve the generated run configuration and input data with the outputs.
