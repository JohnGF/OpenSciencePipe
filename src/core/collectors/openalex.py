import re
import httpx
import pandas as pd
from typing import Any, List, Dict, Optional
import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logger = logging.getLogger(__name__)

class OpenAlexCollector:
    BASE_URL = "https://api.openalex.org/works"

    def __init__(self, email: Optional[str] = None, api_key: Optional[str] = None):
        import os
        # OpenAlex requires an API key since 2026 (anonymous calls share a tiny per-IP budget)
        self.api_key = api_key or os.environ.get("OPENALEX_API_KEY") or os.environ.get("AIOPENALEX")
        self.headers = {"User-Agent": f"BibliometricPipeline/1.0 (mailto:{email or 'john@example.com'})"}
        if email:
            self.headers["mailto"] = email

    def fetch_papers(
        self,
        query: str,
        limit: Optional[int] = 100,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        resume: bool = True,
        include_base_set: bool = False,
        base_set_max_per_paper: int = 25,
        base_set_max_total: int = 1000,
    ) -> pd.DataFrame:
        """Fetches papers from OpenAlex using cursor-based deep pagination with automatic checkpoint recovery.
        
        Set limit=None or limit=0 for unlimited fetching of all matching papers.
        Set resume=True to automatically recover from previous interrupted session/pages.
        """
        from src.core.collectors.checkpoint import ScrapeCheckpointManager
        checkpoint_mgr = ScrapeCheckpointManager()
        
        all_results = []
        received_pages = []
        per_page = 200  # OpenAlex max items per request
        cursor = "*"
        page = 0
        fetched = 0
        is_unlimited = (limit is None or limit <= 0)

        if resume:
            checkpoint = checkpoint_mgr.load("openalex", query, start_year, end_year)
            if checkpoint:
                all_results = checkpoint.get("items", [])
                received_pages = checkpoint.get("received_pages", [])
                cursor = checkpoint.get("last_cursor", "*")
                page = checkpoint.get("last_page", 0)
                fetched = len(all_results)
                if checkpoint.get("is_complete") or (not is_unlimited and fetched >= limit):
                    logger.info(f"OpenAlex fetch fully restored from checkpoint ({fetched} items).")
                    return self._to_dataframe(all_results[:limit] if not is_unlimited else all_results)

        filters = []
        if start_year:
            filters.append(f"from_publication_date:{start_year}-01-01")
        if end_year:
            filters.append(f"to_publication_date:{end_year}-12-31")
            
        has_boolean = any(w in query.upper() for w in [" AND ", " OR ", " NOT "]) or '"' in query
            
        if has_boolean:
            filters.append(f"title_and_abstract.search:{query}")
            search_param = None
        else:
            import re
            clean_query = re.sub(r'[\(\)\*\"]', ' ', query)
            clean_query = re.sub(r'\b(AND|OR|NOT)\b', ' ', clean_query, flags=re.IGNORECASE)
            clean_query = re.sub(r'\s+', ' ', clean_query).strip()
            search_param = clean_query

        while True:
            if not is_unlimited and fetched >= limit:
                if resume:
                    checkpoint_mgr.save("openalex", query, all_results, start_year, end_year, page=page, cursor=cursor, received_pages=received_pages, is_complete=True)
                break
                
            current_per_page = per_page if is_unlimited else min(per_page, limit - fetched)
            params = {
                "per_page": current_per_page,
                "cursor": cursor,
                "select": "title,abstract_inverted_index,authorships,publication_year,doi,ids,keywords,concepts,cited_by_count,referenced_works",
            }
            if self.api_key:
                params["api_key"] = self.api_key
            if search_param:
                params["search"] = search_param
            if filters:
                params["filter"] = ",".join(filters)
                
            page += 1
            logger.info(f"Fetching batch from OpenAlex (Page {page}, Fetched: {fetched}{'/' + str(limit) if not is_unlimited else ''}, Cursor: {str(cursor)[:10]}...)")
            try:
                data = self._make_request(params)
                results = data.get("results", [])
                meta = data.get("meta", {})
                next_cursor = meta.get("next_cursor")

                if not results:
                    if resume:
                        checkpoint_mgr.save("openalex", query, all_results, start_year, end_year, page=page, cursor=cursor, received_pages=received_pages, is_complete=True)
                    break
                    
                all_results.extend(results)
                fetched += len(results)
                received_pages.append(page)

                is_end = (not next_cursor or next_cursor == cursor or len(results) < current_per_page)
                
                if resume:
                    checkpoint_mgr.save("openalex", query, all_results, start_year, end_year, page=page, cursor=next_cursor or cursor, received_pages=received_pages, is_complete=is_end)

                if is_end:
                    break
                    
                cursor = next_cursor
            except Exception as e:
                logger.error(f"Error fetching from OpenAlex (saved checkpoint at page {page}, items {len(all_results)}): {e}")
                break
                
        logger.info(f"OpenAlex fetch complete. Total papers retrieved: {len(all_results)}")
        df = self._to_dataframe(all_results)
        if include_base_set and not df.empty:
            df = self.expand_base_set(
                df,
                max_per_paper=base_set_max_per_paper,
                max_total_base=base_set_max_total,
            )
        return df

    @staticmethod
    def _short_openalex_id(raw_id: Any) -> str:
        """Normalize an OpenAlex work URL or ID to its short 'W...' identifier."""
        if not raw_id:
            return ""
        text = str(raw_id).strip()
        if "/" in text:
            text = text.rstrip("/").split("/")[-1]
        return text if text.startswith("W") else ""

    def expand_base_set(
        self,
        root_df: pd.DataFrame,
        max_per_paper: int = 25,
        max_total_base: int = 1000,
        include_cited: bool = True,
        include_citing: bool = True,
    ) -> pd.DataFrame:
        """Expand a root-set DataFrame with 1-hop cited and citing base-set papers.

        Tags original rows with ``Set_Role='root'`` and newly fetched 1-hop
        neighbors with ``Set_Role='base'``, deduplicating by OpenAlex work ID.
        """
        if root_df is None or root_df.empty:
            return root_df

        root_tagged = root_df.copy()
        if "Set_Role" not in root_tagged.columns:
            root_tagged["Set_Role"] = "root"

        root_ids = {
            sid
            for sid in (self._short_openalex_id(eid) for eid in root_tagged.get("EID", []))
            if sid
        }
        candidate_ids: List[str] = []
        seen_candidates = set(root_ids)

        def _add_candidate(raw_id: Any) -> None:
            sid = self._short_openalex_id(raw_id)
            if sid and sid not in seen_candidates and len(candidate_ids) < max_total_base:
                seen_candidates.add(sid)
                candidate_ids.append(sid)

        if include_cited and "References" in root_tagged.columns:
            for refs in root_tagged["References"].dropna():
                count = 0
                for ref in str(refs).split(";"):
                    if count >= max_per_paper or len(candidate_ids) >= max_total_base:
                        break
                    sid = self._short_openalex_id(ref)
                    if sid and sid not in seen_candidates:
                        _add_candidate(sid)
                        count += 1

        base_results: List[Dict[str, Any]] = []

        if include_citing:
            # Reserve up to half the budget for citing works when both directions are enabled
            # so a large reference list cannot starve citing neighbors to zero.
            reserved_cited = min(len(candidate_ids), max_total_base // 2) if include_cited else 0
            citing_budget = max(0, max_total_base - reserved_cited)
            for rid in list(root_ids):
                if len(base_results) >= citing_budget:
                    break
                params: Dict[str, Any] = {
                    "filter": f"cites:{rid}",
                    "per_page": min(max_per_paper, citing_budget - len(base_results), 200),
                    "select": "title,abstract_inverted_index,authorships,publication_year,doi,ids,keywords,concepts,cited_by_count,referenced_works",
                }
                if self.api_key:
                    params["api_key"] = self.api_key
                try:
                    data = self._make_request(params)
                    for item in data.get("results", []):
                        if len(base_results) >= citing_budget:
                            break
                        sid = self._short_openalex_id(item.get("ids", {}).get("openalex"))
                        if sid and sid not in seen_candidates:
                            seen_candidates.add(sid)
                            base_results.append(item)
                except Exception as exc:
                    logger.warning(f"Failed fetching citing works for {rid}: {exc}")

        # Fetch cited candidate IDs using any remaining budget
        batch_size = 50
        remaining_budget = max(0, max_total_base - len(base_results))
        to_fetch = candidate_ids[:remaining_budget]
        for idx in range(0, len(to_fetch), batch_size):
            batch = to_fetch[idx : idx + batch_size]
            params = {
                "filter": f"openalex_id:{'|'.join(batch)}",
                "per_page": batch_size,
                "select": "title,abstract_inverted_index,authorships,publication_year,doi,ids,keywords,concepts,cited_by_count,referenced_works",
            }
            if self.api_key:
                params["api_key"] = self.api_key
            try:
                data = self._make_request(params)
                base_results.extend(data.get("results", []))
            except Exception as exc:
                logger.warning(f"Failed fetching OpenAlex base-set batch: {exc}")

        if not base_results:
            return root_tagged

        base_df = self._to_dataframe(base_results)
        if base_df.empty:
            return root_tagged
        base_df["Set_Role"] = "base"
        return pd.concat([root_tagged, base_df], ignore_index=True)

    def fetch_by_doi(self, doi: str) -> Optional[Dict]:
        """Fetches a single paper by DOI."""
        url = f"{self.BASE_URL}/doi:{doi}"
        try:
            # We don't need all params, just make a direct get
            @retry(
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=1, min=2, max=10),
                retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError)),
                reraise=True
            )
            def _fetch():
                response = httpx.get(url, params={"api_key": self.api_key} if self.api_key else None, headers=self.headers, timeout=15.0)
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.json()
            return _fetch()
        except Exception as e:
            logger.error(f"Error fetching DOI {doi} from OpenAlex: {e}")
            return None

    def _make_request(self, params: Dict) -> Dict:
        import time
        max_retries = 5
        base_delay = 2.0
        for attempt in range(max_retries):
            try:
                response = httpx.get(self.BASE_URL, params=params, headers=self.headers, timeout=30.0)
                if response.status_code == 429:
                    raw_after = response.headers.get("Retry-After")
                    try:
                        retry_after = min(float(raw_after), 10.0) if raw_after else base_delay * (2 ** attempt)
                    except ValueError:
                        retry_after = base_delay * (2 ** attempt)
                    retry_after = min(retry_after, 10.0)
                    logger.warning(f"OpenAlex rate limited (429). Throttling for {retry_after:.1f}s (Attempt {attempt+1}/{max_retries})...")
                    time.sleep(retry_after)
                    continue
                response.raise_for_status()
                # Polite throttle between requests
                time.sleep(0.3)
                return response.json()
            except (httpx.HTTPStatusError, httpx.RequestError) as e:
                if attempt == max_retries - 1:
                    raise e
                time.sleep(min(base_delay * (2 ** attempt), 10.0))
        return {}

    def _reconstruct_abstract(self, inverted_index: Optional[Dict]) -> str:
        if not inverted_index:
            return ""
        word_index = {}
        for word, positions in inverted_index.items():
            for pos in positions:
                word_index[pos] = word
        return " ".join([word_index[i] for i in sorted(word_index.keys())])

    def _to_dataframe(self, results: List[Dict]) -> pd.DataFrame:
        rows = []
        for res in results:
            authors = []
            for a in res.get("authorships", []):
                auth_obj = a.get("author", {})
                name = auth_obj.get("display_name", "")
                if not name:
                    continue
                orcid = auth_obj.get("orcid")
                auth_id = auth_obj.get("id")
                if orcid:
                    clean_orcid = re.sub(r"^https?://orcid\.org/", "", str(orcid)).strip()
                    authors.append(f"{name} (orcid:{clean_orcid})")
                elif auth_id:
                    clean_id = re.sub(r"^https?://openalex\.org/", "", str(auth_id)).strip()
                    authors.append(f"{name} ({clean_id})")
                else:
                    authors.append(name)
            institutions = []
            countries = []
            partner_insts = []
            fcul_flags = []
            for a in res.get("authorships", []):
                author_is_fcul = False
                for inst in a.get("institutions", []):
                    inst_name = inst.get("display_name", "")
                    inst_country = inst.get("country_code") or ""
                    inst_id = re.sub(r"^https?://openalex\.org/", "", str(inst.get("id") or "")).strip()
                    if inst_name and inst_name not in institutions:
                        institutions.append(inst_name)
                    if inst_country and inst_country.upper() not in countries:
                        countries.append(inst_country.upper())
                    if inst_name not in partner_insts:
                        partner_insts.append(f"{inst_name}|{inst_country}")
                raw_affil = " ".join(a.get("raw_affiliation_strings") or []).lower()
                if "faculdade de ci" in raw_affil or "fcul" in raw_affil:
                    author_is_fcul = True
                author_inst = {
                    "name": a.get("author", {}).get("display_name", ""),
                    "is_fcul": author_is_fcul,
                }
                fcul_flags.append(author_inst)
            
            keywords = [k.get("display_name", "") for k in res.get("keywords", [])]
            

            referenced_works = res.get("referenced_works", [])

            row = {
                "Title": res.get("title"),
                "Abstract": self._reconstruct_abstract(res.get("abstract_inverted_index")),
                "Authors": "; ".join(filter(None, authors)),
                "Year": res.get("publication_year"),
                "Affiliations": "; ".join(filter(None, institutions)),
                "DOI": res.get("doi"),
                "EID": res.get("ids", {}).get("openalex"),
                "Author Keywords": "; ".join(filter(None, keywords)),
                "Cite Count": res.get("cited_by_count", 0),
                "References": "; ".join(referenced_works),
                "Countries": countries,
                "Partner_Institutions": partner_insts,
                "Author_FCUL_Flags": fcul_flags,
                "Source": "OpenAlex"
            }
            rows.append(row)
        
        return pd.DataFrame(rows)
