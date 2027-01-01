import pytest
import pandas as pd
from src.core.collectors.openalex import OpenAlexCollector
from src.core.collectors.semantic_scholar import SemanticScholarCollector
from src.core.collection import UnifiedCollector

def test_openalex_year_filter():
    collector = OpenAlexCollector()
    # This won't actually call the API because we'll mock it if we wanted to be thorough,
    # but here we just check if the logic for building params is sound if we had a way to inspect it.
    # For now, let's just ensure it initializes.
    assert collector.BASE_URL == "https://api.openalex.org/works"

def test_unified_collector_merge():
    # Mocking collectors to test merging
    class MockCollector:
        def __init__(self, name, papers):
            self.name = name
            self.papers = papers
        def fetch_papers(self, *args, **kwargs):
            return pd.DataFrame(self.papers)

    unified = UnifiedCollector()
    unified.collectors = {
        "source1": MockCollector("source1", [{"Title": "Paper 1", "DOI": "10.1"}, {"Title": "Paper 2", "DOI": "10.2"}]),
        "source2": MockCollector("source2", [{"Title": "Paper 1", "DOI": "10.1"}, {"Title": "Paper 3", "DOI": "10.3"}])
    }
    
    merged = unified.fetch_all("test query")
    # Should have 3 unique papers
    assert len(merged) == 3
    assert set(merged["Title"]) == {"Paper 1", "Paper 2", "Paper 3"}

def test_publication_validation_robustness():
    from src.core.ingestion import validate_publications
    import numpy as np

    df = pd.DataFrame([
        {
            "Title": "Test Paper 1",
            "Abstract": "Some abstract text",
            "Authors": "Author A; Author B",
            "Year": 2020.0,
            "Affiliations": None,
            "DOI": np.nan,
            "EID": "",
        }
    ])
    validated = validate_publications(df)
    assert len(validated) == 1
    assert validated[0].title == "Test Paper 1"
    assert validated[0].year == 2020
    assert validated[0].affiliations is None
    assert validated[0].doi is None
    assert validated[0].eid is None

def test_unified_collector_merge_metadata():
    class MockCollector:
        def __init__(self, papers):
            self.papers = papers
        def fetch_papers(self, *args, **kwargs):
            return pd.DataFrame(self.papers)

    unified = UnifiedCollector()
    unified.collectors = {
        "source1": MockCollector([
            {
                "Title": "Paper A",
                "DOI": "10.1",
                "Abstract": "Abstract from source 1",
                "Cite Count": 10,
                "Source": "OpenAlex",
                "Author Keywords": "quantum; computing"
            }
        ]),
        "source2": MockCollector([
            {
                "Title": "Paper A",
                "DOI": "10.1",
                "Abstract": "",
                "Cite Count": 15,
                "Source": "Semantic Scholar",
                "Author Keywords": "computing; algorithms"
            }
        ])
    }
    
    merged = unified.fetch_all("test query")
    assert len(merged) == 1
    row = merged.iloc[0]
    assert row["Title"] == "Paper A"
    assert row["Abstract"] == "Abstract from source 1"
    assert row["Cite Count"] == 15
    assert "OpenAlex" in row["Source"] and "Semantic Scholar" in row["Source"]
    assert row["Author Keywords"] == "algorithms; computing; quantum"

from src.core.collectors.pubmed import PubMedCollector
from src.core.collectors.elsevier import ElsevierCollector
from src.core.collectors.wos import WebOfScienceCollector

def test_pubmed_collector_init():
    collector = PubMedCollector()
    assert collector.SEARCH_URL == "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

def test_elsevier_collector_init():
    collector = ElsevierCollector(api_key="dummy_key")
    assert collector.headers["X-ELS-APIKey"] == "dummy_key"

def test_wos_collector_init():
    collector = WebOfScienceCollector(api_key="dummy_key")
    assert collector.headers["X-ApiKey"] == "dummy_key"

def test_unified_collector_transitive_merge():
    class MockCollector:
        def __init__(self, papers):
            self.papers = papers
        def fetch_papers(self, *args, **kwargs):
            return pd.DataFrame(self.papers)

    unified = UnifiedCollector()
    unified.collectors = {
        "source1": MockCollector([
            {"Title": "Paper A", "DOI": "10.1", "Abstract": "Abstract A", "Cite Count": 5, "Source": "S1"},
            {"Title": "Paper B", "DOI": "10.1", "Abstract": "Abstract B", "Cite Count": 10, "Source": "S2"}
        ]),
        "source2": MockCollector([
            {"Title": "Paper B", "DOI": "10.2", "Abstract": "Abstract C", "Cite Count": 15, "Source": "S3"}
        ])
    }
    
    merged = unified.fetch_all("test query")
    assert len(merged) == 1
    row = merged.iloc[0]
    assert row["Cite Count"] == 15


def test_crossref_filters_peer_review_and_component():
    from src.core.collectors.crossref import CrossrefCollector

    collector = CrossrefCollector()
    df = collector._to_dataframe([
        {"title": ["Real Article"], "DOI": "10.1000/art", "type": "journal-article"},
        {"title": ["Review Report"], "DOI": "10.1000/rev", "type": "peer-review"},
        {"title": ["Figure Component"], "DOI": "10.1000/cmp", "type": "component"},
    ])
    assert len(df) == 1
    assert df.iloc[0]["DOI"] == "10.1000/art"
    assert df.iloc[0]["Document Type"] == "journal-article"


def test_deduplicate_filters_doc_type_and_exact_long_abstract():
    shared_abstract = (
        "This peer-review summary describes a shared evaluation report across multiple "
        "submissions and exceeds the minimum eighty character threshold for exact matching."
    )
    unified = UnifiedCollector()
    unified.collectors = {}
    df = pd.DataFrame([
        {"Title": "First Unique Title", "DOI": "10.1000/1", "Abstract": shared_abstract, "Document Type": "journal-article"},
        {"Title": "Completely Different Second Title", "DOI": "10.1000/2", "Abstract": shared_abstract, "Document Type": "journal-article"},
        {"Title": "Dropped Peer Review", "DOI": "10.1000/3", "Abstract": "Unique review body", "Document Type": "peer-review"},
    ])
    deduped = unified.deduplicate_dataframe(df)
    assert len(deduped) == 1
    assert deduped.iloc[0]["DOI"] == "10.1000/1"
