import logging
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


class BigQueryPatentsCollector:
    """Collector for Google Patents Public Data on BigQuery.

    Queries ``patents-public-data.patents.publications`` via the BigQuery v2 REST API
    using ``gcloud auth print-access-token`` (or ``GCP_ACCESS_TOKEN``), requiring no
    extra Python dependencies beyond ``httpx``.

    Requires a GCP project ID with ``bigquery.googleapis.com`` enabled via
    ``project_id``, ``BIGQUERY_PROJECT_ID``, or ``GOOGLE_CLOUD_PROJECT``.
    """

    QUERY_URL_TEMPLATE = "https://bigquery.googleapis.com/bigquery/v2/projects/{project_id}/queries"
    RESULTS_URL_TEMPLATE = "https://bigquery.googleapis.com/bigquery/v2/projects/{project_id}/queries/{job_id}"
    DEFAULT_MAX_BYTES_BILLED = 5_000_000_000  # 5 GB safety cap per query (free tier is 1 TB/month)

    def __init__(
        self,
        project_id: Optional[str] = None,
        access_token: Optional[str] = None,
        max_bytes_billed: int = DEFAULT_MAX_BYTES_BILLED,
    ):
        self.project_id = project_id or os.environ.get("BIGQUERY_PROJECT_ID") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        self._explicit_token = access_token
        self.max_bytes_billed = max_bytes_billed

    @property
    def api_key(self) -> Optional[str]:
        """Sentinel for UnifiedCollector.has_key_for: ready when a GCP project ID is set."""
        return self.project_id or None

    def _get_access_token(self) -> Optional[str]:
        if self._explicit_token:
            return self._explicit_token
        env_token = os.environ.get("GCP_ACCESS_TOKEN")
        if env_token:
            return env_token
        gcloud = shutil.which("gcloud")
        if not gcloud:
            logger.error("gcloud CLI not found and GCP_ACCESS_TOKEN is not set.")
            return None
        try:
            proc = subprocess.run(
                [gcloud, "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            token = proc.stdout.strip()
            return token or None
        except Exception as e:
            logger.error(f"Failed to obtain GCP access token via gcloud: {e}")
            return None

    def _parse_query_terms(self, query: str) -> List[str]:
        """Extract clean keyword/phrase groups for BigQuery REGEXP_CONTAINS filtering.

        Splits top-level ``AND`` clauses into separate required groups, where each group
        becomes a case-insensitive regex alternation of its terms/quoted phrases.
        """
        raw = re.sub(r"\s+", " ", (query or "").strip())
        if not raw:
            return []

        and_groups = re.split(r"\s+AND\s+", raw, flags=re.IGNORECASE)
        patterns: List[str] = []
        for group in and_groups:
            cleaned = group.strip().strip("()")
            if not cleaned:
                continue
            or_parts = re.split(r"\s+OR\s+", cleaned, flags=re.IGNORECASE)
            escaped_alts: List[str] = []
            for part in or_parts:
                term = part.strip().strip("()\"'").strip()
                if term:
                    escaped_alts.append(re.escape(term))
            if escaped_alts:
                patterns.append("(?i)(" + "|".join(escaped_alts) + ")")
        return patterns

    def _build_sql_and_params(
        self,
        query: str,
        limit: int = 100,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        where_clauses = ["publication_date IS NOT NULL"]
        params: List[Dict[str, Any]] = []

        if start_year:
            where_clauses.append("publication_date >= @start_date")
            params.append({
                "name": "start_date",
                "parameterType": {"type": "INT64"},
                "parameterValue": {"value": str(int(start_year) * 10000 + 101)},
            })
        if end_year:
            where_clauses.append("publication_date <= @end_date")
            params.append({
                "name": "end_date",
                "parameterType": {"type": "INT64"},
                "parameterValue": {"value": str(int(end_year) * 10000 + 1231)},
            })

        patterns = self._parse_query_terms(query)
        text_expr = (
            "CONCAT("
            "COALESCE((SELECT t.text FROM UNNEST(title_localized) t WHERE t.language = 'en' LIMIT 1), "
            "(SELECT t.text FROM UNNEST(title_localized) t LIMIT 1), ''), "
            "' ', "
            "COALESCE((SELECT a.text FROM UNNEST(abstract_localized) a WHERE a.language = 'en' LIMIT 1), "
            "(SELECT a.text FROM UNNEST(abstract_localized) a LIMIT 1), '')"
            ")"
        )
        for idx, pattern in enumerate(patterns):
            pname = f"pat_{idx}"
            where_clauses.append(f"REGEXP_CONTAINS({text_expr}, @{pname})")
            params.append({
                "name": pname,
                "parameterType": {"type": "STRING"},
                "parameterValue": {"value": pattern},
            })

        effective_limit = 1000 if (limit is None or limit <= 0) else int(limit)
        params.append({
            "name": "limit",
            "parameterType": {"type": "INT64"},
            "parameterValue": {"value": str(effective_limit)},
        })

        sql = (
            "SELECT "
            "publication_number, "
            "COALESCE("
            "  (SELECT t.text FROM UNNEST(title_localized) t WHERE t.language = 'en' LIMIT 1), "
            "  (SELECT t.text FROM UNNEST(title_localized) t LIMIT 1)"
            ") AS title, "
            "COALESCE("
            "  (SELECT a.text FROM UNNEST(abstract_localized) a WHERE a.language = 'en' LIMIT 1), "
            "  (SELECT a.text FROM UNNEST(abstract_localized) a LIMIT 1)"
            ") AS abstract, "
            "ARRAY_TO_STRING(ARRAY("
            "  SELECT DISTINCT i.name FROM UNNEST(inventor_harmonized) i WHERE i.name IS NOT NULL"
            "), '; ') AS inventors, "
            "ARRAY_TO_STRING(ARRAY("
            "  SELECT DISTINCT a.name FROM UNNEST(assignee_harmonized) a WHERE a.name IS NOT NULL"
            "), '; ') AS assignees, "
            "DIV(publication_date, 10000) AS pub_year, "
            "country_code, "
            "ARRAY_TO_STRING(ARRAY("
            "  SELECT DISTINCT c.code FROM UNNEST(cpc) c WHERE c.code IS NOT NULL LIMIT 10"
            "), '; ') AS cpc_codes "
            "FROM `patents-public-data.patents.publications` "
            f"WHERE {' AND '.join(where_clauses)} "
            "ORDER BY publication_date DESC "
            "LIMIT @limit"
        )
        return sql, params

    def fetch_papers(
        self,
        query: str,
        limit: int = 100,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        resume: bool = True,
    ) -> pd.DataFrame:
        """Query Google Patents Public Data on BigQuery and return a standard DataFrame."""
        if not self.project_id:
            logger.warning(
                "BIGQUERY_PROJECT_ID / GOOGLE_CLOUD_PROJECT not configured; skipping BigQuery patent fetch."
            )
            return pd.DataFrame()

        token = self._get_access_token()
        if not token:
            return pd.DataFrame()

        sql, params = self._build_sql_and_params(
            query=query, limit=limit, start_year=start_year, end_year=end_year
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": sql,
            "useLegacySql": False,
            "location": "US",
            "parameterMode": "NAMED",
            "queryParameters": params,
            "maximumBytesBilled": str(self.max_bytes_billed),
            "timeoutMs": 60000,
        }

        url = self.QUERY_URL_TEMPLATE.format(project_id=self.project_id)
        logger.info(
            f"Querying BigQuery patents-public-data (project={self.project_id}, limit={limit}, "
            f"years={start_year}-{end_year})..."
        )
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=90.0)
            response.raise_for_status()
            data = response.json()

            if not data.get("jobComplete", True):
                job_id = data.get("jobReference", {}).get("jobId")
                if not job_id:
                    logger.error("BigQuery job did not complete and returned no jobId.")
                    return pd.DataFrame()
                poll_url = self.RESULTS_URL_TEMPLATE.format(
                    project_id=self.project_id, job_id=job_id
                )
                for _ in range(10):
                    poll_resp = httpx.get(
                        poll_url,
                        params={"location": "US", "timeoutMs": 30000},
                        headers=headers,
                        timeout=60.0,
                    )
                    poll_resp.raise_for_status()
                    data = poll_resp.json()
                    if data.get("jobComplete", False):
                        break

            total_bytes = data.get("totalBytesBilled") or data.get("totalBytesProcessed")
            if total_bytes:
                mb = int(total_bytes) / (1024 * 1024)
                logger.info(f"BigQuery patents query processed ~{mb:.1f} MB.")

            return self._to_dataframe(data)
        except httpx.HTTPStatusError as e:
            logger.error(
                f"BigQuery patents HTTP error {e.response.status_code}: {e.response.text[:400]}"
            )
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error querying BigQuery patents: {e}")
            return pd.DataFrame()

    def _to_dataframe(self, data: Dict[str, Any]) -> pd.DataFrame:
        fields = [f.get("name") for f in data.get("schema", {}).get("fields", [])]
        raw_rows = data.get("rows") or []
        if not raw_rows or not fields:
            return pd.DataFrame()

        parsed_rows: List[Dict[str, Any]] = []
        for row in raw_rows:
            values = [cell.get("v") for cell in row.get("f", [])]
            rec = dict(zip(fields, values))

            raw_pub = rec.get("publication_number") or ""
            eid = re.sub(r"[^A-Za-z0-9]", "", str(raw_pub)).upper() or None

            year_val = rec.get("pub_year")
            try:
                year = int(year_val) if year_val is not None else None
            except (TypeError, ValueError):
                year = None

            country = rec.get("country_code") or ""
            source_title = f"Google Patents ({country})" if country else "Google Patents (BigQuery)"

            parsed_rows.append(
                {
                    "Title": rec.get("title") or None,
                    "Abstract": rec.get("abstract") or "",
                    "Authors": rec.get("inventors") or "",
                    "Year": year,
                    "Source title": source_title,
                    "Affiliations": rec.get("assignees") or "",
                    "DOI": None,
                    "EID": eid,
                    "Author Keywords": rec.get("cpc_codes") or "",
                    "Cite Count": 0,
                    "Source": "Google Patents (BigQuery)",
                }
            )

        return pd.DataFrame(parsed_rows)
