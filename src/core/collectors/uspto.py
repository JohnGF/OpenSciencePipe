import logging
import re
from typing import Dict, List, Optional

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


class USPTOCollector:
    """Collector for USPTO Open Data Portal (ODP) patent applications and grants.

    Replaces the paused legacy PatentsView search endpoint (`search.patentsview.org`).
    Requires a free USPTO ODP API key passed via ``api_key`` or ``USPTO_API_KEY``.
    """

    API_URL = "https://api.uspto.gov/api/v1/patent/applications/search"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

    def _build_query(
        self,
        query: str,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> str:
        clean_query = re.sub(r"\s+", " ", (query or "").strip())
        clauses = []
        if clean_query:
            clauses.append(f"({clean_query})")
        if start_year or end_year:
            start = f"{start_year}-01-01" if start_year else "1900-01-01"
            end = f"{end_year}-12-31" if end_year else "2100-12-31"
            clauses.append(f"applicationMetaData.filingDate:[{start} TO {end}]")
        return " AND ".join(clauses) if clauses else "*"

    def fetch_papers(
        self,
        query: str,
        limit: int = 100,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        resume: bool = True,
    ) -> pd.DataFrame:
        """Fetch patent records from USPTO ODP matching the query and year range."""
        if not self.api_key:
            logger.warning("USPTO_API_KEY not configured; skipping USPTO patent fetch.")
            return pd.DataFrame()

        from src.core.collectors.checkpoint import ScrapeCheckpointManager

        checkpoint_mgr = ScrapeCheckpointManager()
        all_results: List[Dict] = []
        received_pages: List[int] = []
        offset = 0
        page = 0
        is_unlimited = limit is None or limit <= 0
        page_size = 100 if is_unlimited else min(limit, 100)

        if resume:
            checkpoint = checkpoint_mgr.load("uspto", query, start_year, end_year)
            if checkpoint:
                all_results = checkpoint.get("items", [])
                received_pages = checkpoint.get("received_pages", [])
                offset = checkpoint.get("offset", 0)
                page = checkpoint.get("last_page", 0)
                if checkpoint.get("is_complete") or (not is_unlimited and len(all_results) >= limit):
                    logger.info(f"USPTO fetch restored from checkpoint ({len(all_results)} items).")
                    sliced = all_results[:limit] if not is_unlimited else all_results
                    return self._to_dataframe(sliced)

        q_str = self._build_query(query, start_year, end_year)
        headers = {
            "X-API-KEY": self.api_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        logger.info(f"Fetching USPTO patents (offset={offset}, limit={limit}, q='{q_str}')...")

        while True:
            if not is_unlimited and len(all_results) >= limit:
                if resume:
                    checkpoint_mgr.save(
                        "uspto",
                        query,
                        all_results,
                        start_year,
                        end_year,
                        page=page,
                        offset=offset,
                        received_pages=received_pages,
                        is_complete=True,
                    )
                break

            current_limit = page_size if is_unlimited else min(page_size, limit - len(all_results))
            payload = {
                "q": q_str,
                "pagination": {"offset": offset, "limit": current_limit},
            }
            page += 1
            try:
                response = httpx.post(self.API_URL, json=payload, headers=headers, timeout=30.0)
                response.raise_for_status()
                data = response.json()
                items = data.get("patentFileWrapperDataBag", [])
                if not items:
                    if resume:
                        checkpoint_mgr.save(
                            "uspto",
                            query,
                            all_results,
                            start_year,
                            end_year,
                            page=page,
                            offset=offset,
                            received_pages=received_pages,
                            is_complete=True,
                        )
                    break

                all_results.extend(items)
                offset += len(items)
                received_pages.append(page)

                total_count = data.get("count")
                reached_total = isinstance(total_count, int) and offset >= total_count
                reached_limit = not is_unlimited and len(all_results) >= limit
                is_end = (len(items) < current_limit) or reached_total or reached_limit

                if resume:
                    checkpoint_mgr.save(
                        "uspto",
                        query,
                        all_results,
                        start_year,
                        end_year,
                        page=page,
                        offset=offset,
                        received_pages=received_pages,
                        is_complete=is_end,
                    )

                if is_end:
                    break
            except Exception as e:
                logger.error(
                    f"Error fetching from USPTO ODP (saved checkpoint page {page}, items {len(all_results)}): {e}"
                )
                break

        sliced = all_results[:limit] if not is_unlimited else all_results
        return self._to_dataframe(sliced)

    def _to_dataframe(self, items: List[Dict]) -> pd.DataFrame:
        if not items:
            return pd.DataFrame()

        rows: List[Dict] = []
        for item in items:
            meta = item.get("applicationMetaData") or item

            title = meta.get("inventionTitle") or item.get("inventionTitle") or None

            abstract = item.get("abstractText") or item.get("abstract") or meta.get("abstract") or ""
            if isinstance(abstract, list):
                abstract = " ".join(str(part).strip() for part in abstract if part).strip()

            inventors: List[str] = []
            for inv in meta.get("inventorBag") or []:
                if isinstance(inv, str):
                    name = inv.strip()
                elif isinstance(inv, dict):
                    name = inv.get("inventorNameText") or " ".join(
                        p for p in [inv.get("firstName"), inv.get("lastName")] if p
                    ).strip()
                else:
                    name = ""
                if name and name not in inventors:
                    inventors.append(name)

            applicants: List[str] = []
            for app in meta.get("applicantBag") or []:
                if isinstance(app, str):
                    name = app.strip()
                elif isinstance(app, dict):
                    name = app.get("applicantNameText") or app.get("organizationStandardName") or ""
                else:
                    name = ""
                name = name.strip()
                if name and name not in applicants:
                    applicants.append(name)

            if not applicants:
                first_app = meta.get("firstApplicantName")
                if first_app:
                    applicants.append(str(first_app).strip())

            # Extract year from grantDate, earliestPublicationDate, or filingDate
            year: Optional[int] = None
            for date_key in ("grantDate", "earliestPublicationDate", "filingDate"):
                raw_date = meta.get(date_key)
                if raw_date:
                    match = re.search(r"\b(19|20)\d{2}\b", str(raw_date))
                    if match:
                        year = int(match.group(0))
                        break

            patent_num = meta.get("patentNumber")
            app_num = item.get("applicationNumberText") or meta.get("applicationNumberText")
            if patent_num:
                clean_pat = re.sub(r"[^A-Za-z0-9]", "", str(patent_num)).upper()
                eid = clean_pat if clean_pat.startswith("US") else f"US{clean_pat}"
            elif app_num:
                clean_app = re.sub(r"[^A-Za-z0-9]", "", str(app_num)).upper()
                eid = clean_app if clean_app.startswith("US") else f"US{clean_app}"
            else:
                eid = None

            cpc_codes: List[str] = []
            for cpc in meta.get("cpcClassificationBag") or []:
                if isinstance(cpc, str) and cpc.strip():
                    code = cpc.strip()
                    if code not in cpc_codes:
                        cpc_codes.append(code)
                elif isinstance(cpc, dict):
                    code = str(cpc.get("cpcSymbol") or cpc.get("label") or "").strip()
                    if code and code not in cpc_codes:
                        cpc_codes.append(code)

            cite_count = meta.get("citingPatentCount") or item.get("citingPatentCount") or 0
            try:
                cite_count = int(cite_count)
            except (TypeError, ValueError):
                cite_count = 0

            rows.append(
                {
                    "Title": title,
                    "Abstract": str(abstract).strip(),
                    "Authors": "; ".join(inventors),
                    "Year": year,
                    "Source title": "USPTO",
                    "Affiliations": "; ".join(applicants),
                    "DOI": None,
                    "EID": eid,
                    "Author Keywords": "; ".join(cpc_codes),
                    "Cite Count": cite_count,
                    "Source": "USPTO",
                }
            )

        return pd.DataFrame(rows)
