from unittest.mock import MagicMock, patch

import pandas as pd

from src.core.collection import PATENT_SOURCES, UnifiedCollector
from src.core.collectors.epo import EPOCollector
from src.core.collectors.uspto import USPTOCollector
from src.core.collectors.bigquery_patents import BigQueryPatentsCollector
from src.core.ingestion import validate_publications


SAMPLE_EPO_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<ops:world-patent-data xmlns:ops="http://ops.epo.org" xmlns="http://www.epo.org/exchange">
  <ops:biblio-search total-result-count="2">
    <ops:search-result>
      <exchange-document country="EP" doc-number="3456789" kind="A1">
        <bibliographic-data>
          <publication-reference>
            <document-id document-id-type="docdb">
              <country>EP</country>
              <doc-number>3456789</doc-number>
              <kind>A1</kind>
              <date>20230510</date>
            </document-id>
          </publication-reference>
          <invention-title lang="fr">Interface cerveau-machine</invention-title>
          <invention-title lang="en">Brain-Computer Interface System</invention-title>
          <parties>
            <inventors>
              <inventor sequence="1" data-format="epodoc">
                <inventor-name><name>DOE, Jane</name></inventor-name>
              </inventor>
              <inventor sequence="2" data-format="epodoc">
                <inventor-name><name>SMITH, John</name></inventor-name>
              </inventor>
            </inventors>
            <applicants>
              <applicant sequence="1" data-format="epodoc">
                <applicant-name><name>NeuroTech GmbH</name></applicant-name>
              </applicant>
            </applicants>
          </parties>
          <classifications-ipcr>
            <classification-ipc>
              <text>A61B 5/0476</text>
            </classification-ipc>
          </classifications-ipcr>
        </bibliographic-data>
        <abstract lang="en"><p>A wearable neural decoding system.</p></abstract>
      </exchange-document>
    </ops:search-result>
  </ops:biblio-search>
</ops:world-patent-data>
"""


def test_uspto_build_query_with_years():
    collector = USPTOCollector(api_key="test-key")
    q = collector._build_query("brain computer interface", start_year=2020, end_year=2024)
    assert "(brain computer interface)" in q
    assert "applicationMetaData.filingDate:[2020-01-01 TO 2024-12-31]" in q


def test_uspto_missing_key_returns_empty():
    collector = USPTOCollector(api_key=None)
    df = collector.fetch_papers("neural interface", limit=5, resume=False)
    assert df.empty


def test_uspto_fetch_papers_mocked():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "count": 1,
        "patentFileWrapperDataBag": [
            {
                "applicationNumberText": "17123456",
                "abstractText": "Wearable EEG decoder for prosthetic control.",
                "applicationMetaData": {
                    "inventionTitle": "EEG Prosthetic Control System",
                    "patentNumber": "11234567",
                    "filingDate": "2022-03-14",
                    "grantDate": "2024-01-09",
                    "inventorBag": [
                        {"inventorNameText": "Alice Example"},
                        {"firstName": "Bob", "lastName": "Tester"},
                    ],
                    "applicantBag": [
                        {"applicantNameText": "Example Neuro Inc."},
                    ],
                    "cpcClassificationBag": ["A61B5/24", "G06N3/04"],
                },
            }
        ],
    }

    collector = USPTOCollector(api_key="uspto-secret-key")
    with patch("src.core.collectors.uspto.httpx.post", return_value=mock_resp) as mock_post:
        df = collector.fetch_papers("EEG decoder", limit=10, start_year=2022, end_year=2024, resume=False)

    assert len(df) == 1
    row = df.iloc[0]
    assert row["Title"] == "EEG Prosthetic Control System"
    assert row["Authors"] == "Alice Example; Bob Tester"
    assert row["Affiliations"] == "Example Neuro Inc."
    assert row["Year"] == 2024
    assert row["EID"] == "US11234567"
    assert row["Source"] == "USPTO"
    assert row["Author Keywords"] == "A61B5/24; G06N3/04"

    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["headers"]["X-API-KEY"] == "uspto-secret-key"

    validated = validate_publications(df)
    assert len(validated) == 1
    assert validated[0].eid == "US11234567"


def test_epo_build_cql_with_years():
    collector = EPOCollector(consumer_key="ck", consumer_secret="cs")
    cql = collector._build_cql("brain computer interface", start_year=2021, end_year=2024)
    assert 'ta="brain computer interface"' in cql
    assert "pd>=20210101" in cql
    assert "pd<=20241231" in cql


def test_epo_api_key_requires_both_credentials():
    assert EPOCollector(consumer_key="ck", consumer_secret=None).api_key is None
    assert EPOCollector(consumer_key=None, consumer_secret="cs").api_key is None
    assert EPOCollector(consumer_key="ck", consumer_secret="cs").api_key == "ck"


def test_epo_fetch_papers_mocked():
    token_resp = MagicMock()
    token_resp.raise_for_status.return_value = None
    token_resp.json.return_value = {"access_token": "mock-bearer-token"}

    search_resp = MagicMock()
    search_resp.status_code = 200
    search_resp.raise_for_status.return_value = None
    search_resp.content = SAMPLE_EPO_XML

    collector = EPOCollector(consumer_key="ck", consumer_secret="cs")
    with (
        patch("src.core.collectors.epo.httpx.post", return_value=token_resp) as mock_post,
        patch("src.core.collectors.epo.httpx.get", return_value=search_resp) as mock_get,
    ):
        df = collector.fetch_papers("brain computer interface", limit=1, start_year=2020, end_year=2024, resume=False)

    assert mock_post.call_count == 1
    assert mock_get.call_count == 1
    assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer mock-bearer-token"
    assert mock_get.call_args.kwargs["headers"]["X-OPS-Range"] == "1-1"

    assert len(df) == 1
    row = df.iloc[0]
    assert row["Title"] == "Brain-Computer Interface System"
    assert row["Abstract"] == "A wearable neural decoding system."
    assert row["Authors"] == "DOE, Jane; SMITH, John"
    assert row["Affiliations"] == "NeuroTech GmbH"
    assert row["Year"] == 2023
    assert row["EID"] == "EP3456789A1"
    assert row["Author Keywords"] == "A61B 5/0476"
    assert row["Source"] == "EPO"

    validated = validate_publications(df)
    assert len(validated) == 1
    assert validated[0].eid == "EP3456789A1"


def test_unified_collector_excludes_patents_by_default(monkeypatch):
    monkeypatch.delenv("USPTO_API_KEY", raising=False)
    monkeypatch.delenv("EPO_CONSUMER_KEY", raising=False)
    monkeypatch.delenv("EPO_CONSUMER_SECRET", raising=False)

    unified = UnifiedCollector()
    assert "uspto" in unified.collectors
    assert "epo" in unified.collectors
    assert "bigquery_patents" in unified.collectors
    assert set(PATENT_SOURCES) == {"uspto", "epo", "bigquery_patents"}

    called = []

    class StubCollector:
        def __init__(self, name):
            self.name = name
            self.api_key = "stub-key"

        def fetch_papers(self, *args, **kwargs):
            called.append(self.name)
            return pd.DataFrame([{"Title": f"Item from {self.name}", "DOI": None, "EID": f"ID-{self.name}", "Source": self.name}])

    unified.collectors = {
        "openalex": StubCollector("openalex"),
        "uspto": StubCollector("uspto"),
        "epo": StubCollector("epo"),
    }

    df_default = unified.fetch_all("test query")
    assert called == ["openalex"]
    assert len(df_default) == 1

    called.clear()
    df_with_patents = unified.fetch_all("test query", include_patents=True)
    assert set(called) == {"openalex", "uspto", "epo"}
    assert len(df_with_patents) == 3


def test_unified_collector_epo_requires_both_env_vars(monkeypatch):
    monkeypatch.setenv("EPO_CONSUMER_KEY", "only-key")
    monkeypatch.delenv("EPO_CONSUMER_SECRET", raising=False)
    unified = UnifiedCollector()
    assert unified.has_key_for("epo") is False

    monkeypatch.setenv("EPO_CONSUMER_SECRET", "both-present")
    unified_both = UnifiedCollector()
    assert unified_both.has_key_for("epo") is True


def test_unified_collector_deduplicates_by_normalized_eid():
    unified = UnifiedCollector()
    df = pd.DataFrame(
        [
            {
                "Title": "Neural Decoder",
                "Abstract": "Detailed abstract",
                "DOI": None,
                "EID": "US-11,234,567",
                "Cite Count": 3,
                "Source": "USPTO",
            },
            {
                "Title": "Neural Decoder Device",
                "Abstract": "",
                "DOI": None,
                "EID": "us11234567",
                "Cite Count": 7,
                "Source": "EPO",
            },
        ]
    )
    deduped = unified.deduplicate_dataframe(df)
    assert len(deduped) == 1
    assert deduped.iloc[0]["Abstract"] == "Detailed abstract"
    assert deduped.iloc[0]["Cite Count"] == 7
    assert "USPTO" in deduped.iloc[0]["Source"] and "EPO" in deduped.iloc[0]["Source"]


def test_bigquery_patents_sql_and_params():
    collector = BigQueryPatentsCollector(project_id="my-gcp-project", access_token="tok")
    sql, params = collector._build_sql_and_params(
        '("braille display" OR "braille cell") AND solenoid',
        limit=25,
        start_year=2015,
        end_year=2025,
    )
    assert "patents-public-data.patents.publications" in sql
    assert "publication_date >= @start_date" in sql
    assert "publication_date <= @end_date" in sql
    param_map = {p["name"]: p["parameterValue"]["value"] for p in params}
    assert param_map["start_date"] == "20150101"
    assert param_map["end_date"] == "20251231"
    assert param_map["limit"] == "25"
    assert "braille\\ display" in param_map["pat_0"]
    assert "solenoid" in param_map["pat_1"]


def test_bigquery_patents_fetch_mocked():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "jobComplete": True,
        "totalBytesBilled": "104857600",
        "schema": {
            "fields": [
                {"name": "publication_number"},
                {"name": "title"},
                {"name": "abstract"},
                {"name": "inventors"},
                {"name": "assignees"},
                {"name": "pub_year"},
                {"name": "country_code"},
                {"name": "cpc_codes"},
            ]
        },
        "rows": [
            {
                "f": [
                    {"v": "US-11987654-B2"},
                    {"v": "Refreshable Braille Display"},
                    {"v": "Actuator assembly with inclined solenoid pins."},
                    {"v": "Jane Doe; John Smith"},
                    {"v": "Tactile Corp"},
                    {"v": "2024"},
                    {"v": "US"},
                    {"v": "G09B21/003; G09B21/004"},
                ]
            }
        ],
    }

    collector = BigQueryPatentsCollector(project_id="my-gcp-project", access_token="mock-token")
    with patch("src.core.collectors.bigquery_patents.httpx.post", return_value=mock_resp) as mock_post:
        df = collector.fetch_papers("braille display", limit=5, start_year=2020, end_year=2024)

    assert len(df) == 1
    row = df.iloc[0]
    assert row["Title"] == "Refreshable Braille Display"
    assert row["EID"] == "US11987654B2"
    assert row["Year"] == 2024
    assert row["Authors"] == "Jane Doe; John Smith"
    assert row["Affiliations"] == "Tactile Corp"
    assert row["Author Keywords"] == "G09B21/003; G09B21/004"
    assert row["Source"] == "Google Patents (BigQuery)"

    assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer mock-token"
    validated = validate_publications(df)
    assert len(validated) == 1
    assert validated[0].eid == "US11987654B2"
