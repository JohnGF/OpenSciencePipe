import numpy as np
import pandas as pd
from typing import List, Optional, Dict
import logging
import os
from src.core.collectors.openalex import OpenAlexCollector
from src.core.collectors.semantic_scholar import SemanticScholarCollector
from src.core.collectors.crossref import CrossrefCollector
from src.core.collectors.pubmed import PubMedCollector
from src.core.collectors.elsevier import ElsevierCollector
from src.core.collectors.wos import WebOfScienceCollector
from src.core.collectors.ieee import IEEECollector
from src.core.collectors.acm import ACMCollector
from src.core.collectors.arxiv import ArXivCollector
from src.core.collectors.biorxiv import BioRxivCollector
from src.core.collectors.uspto import USPTOCollector
from src.core.collectors.epo import EPOCollector
from src.core.collectors.bigquery_patents import BigQueryPatentsCollector

logger = logging.getLogger(__name__)

# Optional external credentials file (e.g., KeePassXC tmpfs export)
_CREDENTIALS_ENV_FILE = os.environ.get("OPENSCIENCEPIPE_CREDENTIALS_FILE")

EXCLUDED_DOCUMENT_TYPES = {"peer-review", "component"}

PEER_REVIEWED_SOURCES = ["openalex", "semantic_scholar", "crossref", "pubmed", "scopus", "web_of_science", "ieee", "acm"]
PREPRINT_SOURCES = ["arxiv", "biorxiv"]
PATENT_SOURCES = ["uspto", "epo", "bigquery_patents"]

SOURCE_KEY_REQUIREMENTS = {
    "scopus": {"env": "SCOPUS_API_KEY", "flag": "--scopus-api-key"},
    "web_of_science": {"env": "WOS_API_KEY", "flag": "--wos-api-key"},
    "ieee": {"env": "IEEE_API_KEY", "flag": "--ieee-api-key"},
    "uspto": {"env": "USPTO_API_KEY", "flag": "--uspto-api-key"},
    "epo": {
        "env": "EPO_CONSUMER_KEY,EPO_CONSUMER_SECRET",
        "envs": ["EPO_CONSUMER_KEY", "EPO_CONSUMER_SECRET"],
        "flag": "--epo-consumer-key / --epo-consumer-secret",
    },
    "bigquery_patents": {"env": "BIGQUERY_PROJECT_ID", "flag": "--bq-project-id"},
}


def _load_credentials() -> None:
    """Load credentials from .env first, then fall back to cloud-unlock tmpfs.

    Supports both standard ``KEY=value`` and ``set -gx KEY "value"`` formats.
    Existing environment variables are never overwritten.
    """
    for target_path in (".env", _CREDENTIALS_ENV_FILE):
        if not target_path or not os.path.exists(target_path):
            continue
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        # Standard .env format: KEY=value
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if k and k not in os.environ:
                            os.environ[k] = v
                    elif line.startswith("set -gx "):
                        # cloud-unlock fish format: set -gx KEY "value"
                        line = line[len("set -gx "):]
                        k, v = line.split(None, 1)
                        k, v = k.strip(), v.strip().strip('"')
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass

class UnifiedCollector:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        # Load credentials from .env file + cloud-unlock tmpfs before reading env
        _load_credentials()
        
        # Priority: passed config > environment variables
        oa_email = self.config.get("openalex_email") or os.environ.get("OPENALEX_EMAIL")
        ss_key = self.config.get("ss_api_key") or os.environ.get("SS_API_KEY")
        cr_email = self.config.get("crossref_email") or os.environ.get("CROSSREF_EMAIL") or oa_email
        
        pm_key = self.config.get("pubmed_api_key") or os.environ.get("PUBMED_API_KEY")
        scopus_key = self.config.get("scopus_api_key") or os.environ.get("SCOPUS_API_KEY")
        scopus_token = self.config.get("scopus_inst_token") or os.environ.get("SCOPUS_INST_TOKEN")
        wos_key = self.config.get("wos_api_key") or os.environ.get("WOS_API_KEY")
        ieee_key = self.config.get("ieee_api_key") or os.environ.get("IEEE_API_KEY")
        uspto_key = self.config.get("uspto_api_key") or os.environ.get("USPTO_API_KEY")
        epo_key = self.config.get("epo_consumer_key") or os.environ.get("EPO_CONSUMER_KEY")
        epo_secret = self.config.get("epo_consumer_secret") or os.environ.get("EPO_CONSUMER_SECRET")
        bq_project = (
            self.config.get("bq_project_id")
            or os.environ.get("BIGQUERY_PROJECT_ID")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
        )
        
        self.collectors = {
            "openalex": OpenAlexCollector(email=oa_email),
            "semantic_scholar": SemanticScholarCollector(api_key=ss_key),
            "crossref": CrossrefCollector(email=cr_email),
            "pubmed": PubMedCollector(api_key=pm_key),
            "scopus": ElsevierCollector(api_key=scopus_key, inst_token=scopus_token),
            "web_of_science": WebOfScienceCollector(api_key=wos_key),
            "ieee": IEEECollector(api_key=ieee_key, email=oa_email),
            "acm": ACMCollector(email=oa_email),
            "arxiv": ArXivCollector(),
            "biorxiv": BioRxivCollector(email=oa_email),
            "uspto": USPTOCollector(api_key=uspto_key),
            "epo": EPOCollector(consumer_key=epo_key, consumer_secret=epo_secret),
            "bigquery_patents": BigQueryPatentsCollector(project_id=bq_project),
        }
        self.last_source_status: Dict[str, Dict] = {}

    def has_key_for(self, src_name: str) -> bool:
        """Return True if the source requires no API key or has all required keys configured."""
        req = SOURCE_KEY_REQUIREMENTS.get(src_name)
        if not req:
            return True
        collector = self.collectors.get(src_name)
        if collector is not None and getattr(collector, "api_key", None):
            return True
        envs = req.get("envs")
        if envs:
            return all(bool(os.environ.get(name)) for name in envs)
        return bool(os.environ.get(req["env"]))

    def fetch_all(self, query: str, limit_per_source: int = 100, sources: Optional[List[str]] = None, 
                  start_year: Optional[int] = None, end_year: Optional[int] = None,
                  include_preprints: Optional[bool] = None,
                  include_patents: Optional[bool] = None) -> pd.DataFrame:
        """Fetches and merges data from multiple sources.
        
        Preprints and patents are excluded by default unless include_preprints=True /
        include_patents=True (or explicit sources=[...]) are passed.
        """
        all_dfs = []
        self.last_source_status = {}
        allow_preprints = include_preprints if include_preprints is not None else self.config.get("include_preprints", False)
        allow_patents = include_patents if include_patents is not None else self.config.get("include_patents", False)
        configured_sources = sources if sources is not None else self.config.get("sources")
        skip_sources = {s.strip().lower() for s in (self.config.get("skip_sources") or []) if s}

        if configured_sources:
            target_sources = [s.strip().lower() for s in configured_sources if s]
        else:
            target_sources = [
                s for s in self.collectors.keys()
                if (allow_preprints or s not in PREPRINT_SOURCES)
                and (allow_patents or s not in PATENT_SOURCES)
            ]

        for s in list(target_sources):
            if s in skip_sources:
                self.last_source_status[s] = {"status": "skipped", "count": 0}
        if skip_sources:
            target_sources = [s for s in target_sources if s not in skip_sources]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        valid_sources = []
        for s in target_sources:
            if s not in self.collectors:
                logger.warning(f"Source {s} not recognized.")
                self.last_source_status[s] = {"status": "unknown", "count": 0}
            elif s in SOURCE_KEY_REQUIREMENTS and not self.has_key_for(s):
                req = SOURCE_KEY_REQUIREMENTS[s]
                logger.info(f"Skipping {s}: missing {req['env']}")
                self.last_source_status[s] = {
                    "status": "missing_key",
                    "required_env": req["env"],
                    "flag": req["flag"],
                    "count": 0,
                }
            else:
                valid_sources.append(s)

        def _fetch_single_source(src_name: str) -> pd.DataFrame:
            logger.info(f"Starting parallel fetch for source: {src_name}")
            collector = self.collectors[src_name]
            return collector.fetch_papers(
                query, limit=limit_per_source, start_year=start_year, end_year=end_year
            )

        with ThreadPoolExecutor(max_workers=min(len(valid_sources), 8) or 1) as executor:
            futures = {
                executor.submit(_fetch_single_source, src): src
                for src in valid_sources
            }
            for future in as_completed(futures):
                src_name = futures[future]
                try:
                    df = future.result()
                    if df is not None and not df.empty:
                        all_dfs.append(df)
                        self.last_source_status[src_name] = {"status": "success", "count": len(df)}
                        logger.info(f"Finished parallel fetch for {src_name}: {len(df)} papers retrieved.")
                    else:
                        self.last_source_status[src_name] = {"status": "empty", "count": 0}
                except Exception as e:
                    self.last_source_status[src_name] = {"status": "error", "error": str(e), "count": 0}
                    logger.error(f"Failed to get result for {src_name}: {e}")

        if not all_dfs:
            warning_msg = (
                "\n" + "!" * 80 + "\n"
                "[API RATE LIMIT / QUOTA WARNING]\n"
                "All scientific data sources (OpenAlex, Crossref, Semantic Scholar) returned 0 records or encountered rate limits.\n"
                "You may have exceeded the daily API request quota (e.g. OpenAlex 100k daily credits).\n"
                "Please wait for rate limits to reset (typically within 24 hours), verify your email configuration, or check network connectivity.\n"
                + "!" * 80 + "\n"
            )
            logger.warning(warning_msg)
            print(warning_msg)
            return pd.DataFrame()

        merged_df = pd.concat(all_dfs, ignore_index=True)
        return self.deduplicate_dataframe(merged_df)

    def deduplicate_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicates and merges matching publication records using Union-Find on DOI and Title."""
        if df.empty:
            return pd.DataFrame()

        merged_df = df.copy()

        # Normalize DOIs and Titles for grouping
        def normalize_doi(doi):
            if pd.isna(doi) or not isinstance(doi, str):
                return ""
            doi = doi.lower().strip()
            for prefix in ["https://doi.org/", "http://doi.org/", "doi.org/"]:
                if doi.startswith(prefix):
                    doi = doi[len(prefix):]
            return doi

        def normalize_title(title):
            if pd.isna(title) or not isinstance(title, str):
                return ""
            import re
            cleaned = re.sub(r'[^a-z0-9\s]', ' ', title.lower())
            tokens = sorted(cleaned.split())
            return " ".join(tokens)

        def levenshtein_dist(s1: str, s2: str, max_dist: int) -> int:
            if abs(len(s1) - len(s2)) > max_dist:
                return max_dist + 1
            if len(s1) > len(s2):
                s1, s2 = s2, s1
            prev = list(range(len(s1) + 1))
            for j, c2 in enumerate(s2, 1):
                curr = [j] * (len(s1) + 1)
                min_val = curr[0]
                for i, c1 in enumerate(s1, 1):
                    cost = 0 if c1 == c2 else 1
                    curr[i] = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
                    min_val = min(min_val, curr[i])
                if min_val > max_dist:
                    return max_dist + 1
                prev = curr
            return prev[len(s1)]

        def normalize_eid(eid):
            if pd.isna(eid) or not isinstance(eid, str):
                return ""
            import re
            return re.sub(r'[^a-z0-9]', '', eid.lower().strip())

        if "Document Type" in merged_df.columns:
            doc_types = merged_df["Document Type"].fillna("").astype(str).str.strip().str.lower()
            keep_mask = ~doc_types.isin(EXCLUDED_DOCUMENT_TYPES)
            dropped = int((~keep_mask).sum())
            if dropped:
                logger.info(f"Filtered out {dropped} non-article records (e.g., peer-review, component).")
                merged_df = merged_df.loc[keep_mask].reset_index(drop=True)

        def normalize_abstract(abs_text):
            if pd.isna(abs_text) or not isinstance(abs_text, str):
                return ""
            import re
            cleaned = re.sub(r'\s+', ' ', abs_text.lower().strip())
            return cleaned if len(cleaned) >= 80 else ""

        merged_df["normalized_doi"] = merged_df["DOI"].apply(normalize_doi) if "DOI" in merged_df.columns else ""
        merged_df["normalized_eid"] = merged_df["EID"].apply(normalize_eid) if "EID" in merged_df.columns else ""
        merged_df["normalized_title"] = merged_df["Title"].apply(normalize_title) if "Title" in merged_df.columns else ""
        merged_df["normalized_abstract"] = merged_df["Abstract"].apply(normalize_abstract) if "Abstract" in merged_df.columns else ""

        def _cell_is_empty(v) -> bool:
            # list/array cells (e.g. authors, keywords) can't go through pd.isna / == ""
            if v is None:
                return True
            if isinstance(v, (list, tuple, np.ndarray)):
                return len(v) == 0
            try:
                return bool(pd.isna(v)) or v == ""
            except (TypeError, ValueError):
                return False

        # Merge matching rows
        def merge_group(group: pd.DataFrame) -> pd.Series:
            merged = group.iloc[0].copy()
            for idx in range(1, len(group)):
                row = group.iloc[idx]
                for col in group.columns:
                    val = row[col]
                    curr = merged[col]
                    
                    is_curr_empty = _cell_is_empty(curr)
                    is_val_present = not _cell_is_empty(val)
                    
                    if is_curr_empty and is_val_present:
                        merged[col] = val
                    elif col == "Cite Count" and is_val_present:
                        merged[col] = max(int(curr or 0), int(val or 0))
                    elif col == "Source" and is_val_present:
                        if val not in str(curr):
                            merged[col] = f"{curr}, {val}"
                    elif col == "Author Keywords" and is_val_present and curr != val:
                        kws = set(filter(None, [k.strip() for k in str(curr).split(";") if k.strip()]))
                        new_kws = [k.strip() for k in str(val).split(";") if k.strip()]
                        for kw in new_kws:
                            kws.add(kw)
                        merged[col] = "; ".join(sorted(kws))
            return merged

        n_rows = len(merged_df)
        parent = list(range(n_rows))
        
        def find(i):
            if parent[i] == i:
                return i
            parent[i] = find(parent[i])
            return parent[i]
            
        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j

        doi_to_idx = {}
        eid_to_idx = {}
        title_to_idx = {}
        abstract_to_idx = {}
        
        # Stage 1: Exact DOI, normalized EID (e.g. patent number / PMID), exact normalized Title, and exact long Abstract matching
        for idx, row in merged_df.iterrows():
            doi = row["normalized_doi"]
            eid = row["normalized_eid"]
            title = row["normalized_title"]
            abstract = row["normalized_abstract"]
            
            if doi:
                if doi in doi_to_idx:
                    union(idx, doi_to_idx[doi])
                else:
                    doi_to_idx[doi] = idx

            if eid:
                if eid in eid_to_idx:
                    union(idx, eid_to_idx[eid])
                else:
                    eid_to_idx[eid] = idx
                    
            if title:
                if title in title_to_idx:
                    union(idx, title_to_idx[title])
                else:
                    title_to_idx[title] = idx

            if abstract:
                if abstract in abstract_to_idx:
                    union(idx, abstract_to_idx[abstract])
                else:
                    abstract_to_idx[abstract] = idx

        # Stage 2: Fuzzy Levenshtein matching on normalized titles (Sim >= 0.92)
        # Compare unique root representatives to avoid redundant comparisons
        root_representatives = {}
        for idx in range(n_rows):
            r = find(idx)
            if r not in root_representatives:
                t = merged_df.at[idx, "normalized_title"]
                if t and len(t) >= 10:
                    root_representatives[r] = (idx, t, len(t))

        rep_list = list(root_representatives.values())
        # Sort by title length for efficient bounded window matching
        rep_list.sort(key=lambda x: x[2])
        n_reps = len(rep_list)

        for i in range(n_reps):
            idx_i, title_i, len_i = rep_list[i]
            root_i = find(idx_i)
            # Maximum allowed edit distance for Sim >= 0.92 is floor(len_i * 0.08)
            max_dist_allowed = int(len_i * 0.08)
            for j in range(i + 1, n_reps):
                idx_j, title_j, len_j = rep_list[j]
                if len_j - len_i > max_dist_allowed:
                    break
                root_j = find(idx_j)
                if root_i == root_j:
                    continue
                max_len = max(len_i, len_j)
                threshold_dist = int(max_len * 0.08)
                d = levenshtein_dist(title_i, title_j, threshold_dist)
                if d <= threshold_dist:
                    sim = 1.0 - (d / max_len)
                    if sim >= 0.92:
                        union(root_i, root_j)
                        root_i = find(idx_i)
                        
        merged_df["group_id"] = [find(i) for i in range(n_rows)]
        
        deduplicated_rows = []
        for _, group in merged_df.groupby("group_id"):
            if len(group) == 1:
                deduplicated_rows.append(group.iloc[0])
            else:
                deduplicated_rows.append(merge_group(group))
                
        deduplicated_df = pd.DataFrame(deduplicated_rows)
        deduplicated_df = deduplicated_df.drop(columns=["normalized_doi", "normalized_eid", "normalized_title", "normalized_abstract", "group_id"])
        
        self._enrich_missing_metadata(deduplicated_df)

        from src.core.ingestion import add_pdf_name_column
        deduplicated_df = add_pdf_name_column(deduplicated_df)

        logger.info(f"Deduplication complete. Total unique papers: {len(deduplicated_df)}")
        return deduplicated_df.reset_index(drop=True)

    def _enrich_missing_metadata(self, df: pd.DataFrame):
        """Fetches missing Abstract or Author Keywords by querying OpenAlex via DOI."""
        if df.empty or "openalex" not in self.collectors:
            return

        oa_collector = self.collectors["openalex"]
        enriched_count = 0

        for idx, row in df.iterrows():
            doi = row.get("DOI")
            has_abstract = not pd.isna(row.get("Abstract")) and str(row.get("Abstract")).strip()
            has_keywords = not pd.isna(row.get("Author Keywords")) and str(row.get("Author Keywords")).strip()

            if doi and (not has_abstract or not has_keywords):
                # Clean DOI
                clean_doi = str(doi).strip().lower()
                for prefix in ["https://doi.org/", "http://doi.org/", "doi.org/"]:
                    if clean_doi.startswith(prefix):
                        clean_doi = clean_doi[len(prefix):]

                try:
                    oa_data = oa_collector.fetch_by_doi(clean_doi)
                    if oa_data:
                        changed = False

                        if not has_abstract and oa_data.get("abstract_inverted_index"):
                            abstract = oa_collector._reconstruct_abstract(oa_data["abstract_inverted_index"])
                            if abstract:
                                df.at[idx, "Abstract"] = abstract
                                changed = True

                        if not has_keywords and oa_data.get("keywords"):
                            keywords = [k.get("display_name", "") for k in oa_data.get("keywords", [])]
                            keywords_str = "; ".join(filter(None, keywords))
                            if keywords_str:
                                df.at[idx, "Author Keywords"] = keywords_str
                                changed = True

                        if changed:
                            enriched_count += 1
                except Exception as e:
                    logger.debug(f"Failed to enrich DOI {clean_doi}: {e}")

        if enriched_count > 0:
            logger.info(f"Enriched {enriched_count} papers with missing metadata via OpenAlex DOI lookup.")
