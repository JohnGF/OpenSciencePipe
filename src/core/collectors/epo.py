import logging
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


def _local_tag(tag: str) -> str:
    """Strip XML namespace prefix from an ElementTree tag."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _find_all_local(elem: ET.Element, name: str) -> List[ET.Element]:
    return [child for child in elem.iter() if _local_tag(child.tag) == name]


def _find_first_local(elem: ET.Element, name: str) -> Optional[ET.Element]:
    for child in elem.iter():
        if _local_tag(child.tag) == name:
            return child
    return None


def _text_of(elem: Optional[ET.Element]) -> str:
    if elem is None:
        return ""
    return " ".join("".join(elem.itertext()).split()).strip()


class EPOCollector:
    """Collector for European Patent Office (EPO) Open Patent Services (OPS) API.

    Supports global DOCDB/INPADOC patent bibliographic search on the free tier
    (up to 4 GB/week) using OAuth 2.0 client credentials.
    Requires ``EPO_CONSUMER_KEY`` and ``EPO_CONSUMER_SECRET``.
    """

    TOKEN_URL = "https://ops.epo.org/3.2/auth/accesstoken"
    SEARCH_URL = "https://ops.epo.org/3.2/rest-services/published-data/search/biblio"

    def __init__(
        self,
        consumer_key: Optional[str] = None,
        consumer_secret: Optional[str] = None,
    ):
        self.consumer_key = consumer_key
        self.consumer_secret = consumer_secret
        self._access_token: Optional[str] = None

    @property
    def api_key(self) -> Optional[str]:
        """Return non-empty sentinel only when both OAuth credentials are configured."""
        if self.consumer_key and self.consumer_secret:
            return self.consumer_key
        return None

    def _authenticate(self) -> Optional[str]:
        if self._access_token:
            return self._access_token
        if not self.consumer_key or not self.consumer_secret:
            return None

        try:
            response = httpx.post(
                self.TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=(self.consumer_key, self.consumer_secret),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=30.0,
            )
            response.raise_for_status()
            token = response.json().get("access_token")
            if token:
                self._access_token = token
            return self._access_token
        except Exception as e:
            logger.error(f"EPO OPS OAuth authentication failed: {e}")
            return None

    def _build_cql(
        self,
        query: str,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> str:
        clean_query = re.sub(r"\s+", " ", (query or "").strip())
        clauses = []
        if clean_query:
            if any(op in clean_query.upper() for op in (" AND ", " OR ", " NOT ")) or '"' in clean_query:
                clauses.append(f"ta=({clean_query})")
            else:
                clauses.append(f'ta="{clean_query}"')
        if start_year:
            clauses.append(f"pd>={start_year}0101")
        if end_year:
            clauses.append(f"pd<={end_year}1231")
        return " and ".join(clauses) if clauses else "pd>=20000101"

    def fetch_papers(
        self,
        query: str,
        limit: int = 100,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        resume: bool = True,
    ) -> pd.DataFrame:
        """Fetch patent bibliographic records from EPO OPS matching query and year range."""
        if not self.consumer_key or not self.consumer_secret:
            logger.warning("EPO_CONSUMER_KEY / EPO_CONSUMER_SECRET not configured; skipping EPO fetch.")
            return pd.DataFrame()

        from src.core.collectors.checkpoint import ScrapeCheckpointManager

        checkpoint_mgr = ScrapeCheckpointManager()
        all_rows: List[Dict] = []
        received_pages: List[int] = []
        start_idx = 1  # OPS X-OPS-Range is 1-indexed
        page = 0
        is_unlimited = limit is None or limit <= 0
        page_size = 100  # OPS maximum per search request

        if resume:
            checkpoint = checkpoint_mgr.load("epo", query, start_year, end_year)
            if checkpoint:
                all_rows = checkpoint.get("items", [])
                received_pages = checkpoint.get("received_pages", [])
                start_idx = checkpoint.get("offset", 1) or 1
                page = checkpoint.get("last_page", 0)
                if checkpoint.get("is_complete") or (not is_unlimited and len(all_rows) >= limit):
                    logger.info(f"EPO fetch restored from checkpoint ({len(all_rows)} items).")
                    sliced = all_rows[:limit] if not is_unlimited else all_rows
                    return pd.DataFrame(sliced)

        token = self._authenticate()
        if not token:
            return pd.DataFrame()

        cql = self._build_cql(query, start_year, end_year)
        logger.info(f"Fetching EPO patents via OPS (start={start_idx}, limit={limit}, q='{cql}')...")

        while True:
            if not is_unlimited and len(all_rows) >= limit:
                if resume:
                    checkpoint_mgr.save(
                        "epo",
                        query,
                        all_rows,
                        start_year,
                        end_year,
                        page=page,
                        offset=start_idx,
                        received_pages=received_pages,
                        is_complete=True,
                    )
                break

            batch_size = page_size if is_unlimited else min(page_size, limit - len(all_rows))
            end_idx = start_idx + batch_size - 1
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/xml",
                "X-OPS-Range": f"{start_idx}-{end_idx}",
            }
            page += 1
            try:
                response = httpx.get(
                    self.SEARCH_URL,
                    params={"q": cql},
                    headers=headers,
                    timeout=30.0,
                )
                if response.status_code == 400 and self._access_token:
                    # Handle expired token gracefully once
                    self._access_token = None
                    token = self._authenticate()
                    if not token:
                        break
                    headers["Authorization"] = f"Bearer {token}"
                    response = httpx.get(
                        self.SEARCH_URL,
                        params={"q": cql},
                        headers=headers,
                        timeout=30.0,
                    )
                if response.status_code == 404:
                    if resume:
                        checkpoint_mgr.save(
                            "epo",
                            query,
                            all_rows,
                            start_year,
                            end_year,
                            page=page,
                            offset=start_idx,
                            received_pages=received_pages,
                            is_complete=True,
                        )
                    break

                response.raise_for_status()
                batch_rows, total_count = self._parse_xml(response.content)
                if not batch_rows:
                    if resume:
                        checkpoint_mgr.save(
                            "epo",
                            query,
                            all_rows,
                            start_year,
                            end_year,
                            page=page,
                            offset=start_idx,
                            received_pages=received_pages,
                            is_complete=True,
                        )
                    break

                all_rows.extend(batch_rows)
                start_idx += len(batch_rows)
                received_pages.append(page)

                reached_total = total_count is not None and (start_idx - 1) >= total_count
                reached_limit = not is_unlimited and len(all_rows) >= limit
                is_end = (len(batch_rows) < batch_size) or reached_total or reached_limit

                if resume:
                    checkpoint_mgr.save(
                        "epo",
                        query,
                        all_rows,
                        start_year,
                        end_year,
                        page=page,
                        offset=start_idx,
                        received_pages=received_pages,
                        is_complete=is_end,
                    )

                if is_end:
                    break
            except Exception as e:
                logger.error(
                    f"Error fetching from EPO OPS (saved checkpoint page {page}, items {len(all_rows)}): {e}"
                )
                break

        sliced = all_rows[:limit] if not is_unlimited else all_rows
        return pd.DataFrame(sliced)

    def _parse_xml(self, xml_content: bytes) -> tuple[List[Dict], Optional[int]]:
        rows: List[Dict] = []
        total_count: Optional[int] = None
        try:
            root = ET.fromstring(xml_content)
        except Exception as e:
            logger.error(f"Failed to parse XML from EPO OPS: {e}")
            return rows, total_count

        biblio_search = _find_first_local(root, "biblio-search")
        if biblio_search is not None:
            raw_total = biblio_search.attrib.get("total-result-count")
            if raw_total and raw_total.isdigit():
                total_count = int(raw_total)

        documents = _find_all_local(root, "exchange-document")
        for doc in documents:
            # Publication number (EID)
            eid = None
            year: Optional[int] = None
            pub_ref = _find_first_local(doc, "publication-reference")
            if pub_ref is not None:
                doc_ids = _find_all_local(pub_ref, "document-id")
                chosen_id = None
                for did in doc_ids:
                    if did.attrib.get("document-id-type") == "docdb":
                        chosen_id = did
                        break
                if chosen_id is None and doc_ids:
                    chosen_id = doc_ids[0]

                if chosen_id is not None:
                    country = _text_of(_find_first_local(chosen_id, "country"))
                    number = _text_of(_find_first_local(chosen_id, "doc-number"))
                    kind = _text_of(_find_first_local(chosen_id, "kind"))
                    if number:
                        eid = f"{country}{number}{kind}".upper()
                    date_str = _text_of(_find_first_local(chosen_id, "date"))
                    match = re.search(r"((?:19|20)\d{2})", date_str)
                    if match:
                        year = int(match.group(1))

            if not eid:
                country = doc.attrib.get("country", "")
                number = doc.attrib.get("doc-number", "")
                kind = doc.attrib.get("kind", "")
                if number:
                    eid = f"{country}{number}{kind}".upper()

            # Title (prefer English)
            title = None
            title_els = _find_all_local(doc, "invention-title")
            for el in title_els:
                if el.attrib.get("lang", "").lower() == "en":
                    title = _text_of(el)
                    break
            if not title and title_els:
                title = _text_of(title_els[0])

            # Abstract (prefer English)
            abstract = ""
            abs_els = _find_all_local(doc, "abstract")
            chosen_abs = None
            for el in abs_els:
                if el.attrib.get("lang", "").lower() == "en":
                    chosen_abs = el
                    break
            if chosen_abs is None and abs_els:
                chosen_abs = abs_els[0]
            if chosen_abs is not None:
                abstract = _text_of(chosen_abs)

            # Inventors -> Authors
            inventors: List[str] = []
            for inv in _find_all_local(doc, "inventor"):
                if inv.attrib.get("data-format", "") == "original":
                    continue
                name_el = _find_first_local(inv, "name")
                name = _text_of(name_el)
                if name and name not in inventors:
                    inventors.append(name)
            if not inventors:
                for inv in _find_all_local(doc, "inventor"):
                    name = _text_of(_find_first_local(inv, "name"))
                    if name and name not in inventors:
                        inventors.append(name)

            # Applicants -> Affiliations
            applicants: List[str] = []
            for app in _find_all_local(doc, "applicant"):
                if app.attrib.get("data-format", "") == "original":
                    continue
                name = _text_of(_find_first_local(app, "name"))
                if name and name not in applicants:
                    applicants.append(name)
            if not applicants:
                for app in _find_all_local(doc, "applicant"):
                    name = _text_of(_find_first_local(app, "name"))
                    if name and name not in applicants:
                        applicants.append(name)

            # Classifications (IPC / CPC) -> Author Keywords
            classifications: List[str] = []
            for ipc in _find_all_local(doc, "classification-ipc"):
                text = _text_of(_find_first_local(ipc, "text"))
                if text and text not in classifications:
                    classifications.append(text)
            for pclass in _find_all_local(doc, "patent-classification"):
                section = _text_of(_find_first_local(pclass, "section"))
                cls_code = _text_of(_find_first_local(pclass, "class"))
                subcls = _text_of(_find_first_local(pclass, "subclass"))
                main_grp = _text_of(_find_first_local(pclass, "main-group"))
                subgrp = _text_of(_find_first_local(pclass, "subgroup"))
                if section and cls_code and subcls:
                    code = f"{section}{cls_code}{subcls}"
                    if main_grp:
                        code = f"{code}{main_grp}/{subgrp}" if subgrp else f"{code}{main_grp}"
                    if code not in classifications:
                        classifications.append(code)

            rows.append(
                {
                    "Title": title if title else None,
                    "Abstract": abstract,
                    "Authors": "; ".join(inventors),
                    "Year": year,
                    "Source title": "EPO",
                    "Affiliations": "; ".join(applicants),
                    "DOI": None,
                    "EID": eid,
                    "Author Keywords": "; ".join(classifications),
                    "Cite Count": 0,
                    "Source": "EPO",
                }
            )

        return rows, total_count
