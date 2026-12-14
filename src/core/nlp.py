import polars as pl
import pandas as pd
from bertopic import BERTopic
from typing import List, Dict, Optional
import numpy as np
import logging

# GPU Detection
try:
    import torch
    HAS_TORCH_CUDA = torch.cuda.is_available()
    if HAS_TORCH_CUDA:
        try:
            from cuml.cluster import HDBSCAN
            from cuml.manifold import UMAP
            HAS_RAPIDS_CUML = True
        except ImportError:
            HAS_RAPIDS_CUML = False
    else:
        HAS_RAPIDS_CUML = False
except Exception:
    HAS_TORCH_CUDA = False
    HAS_RAPIDS_CUML = False

# --- Default Mapping (Extracted from Keyword.ipynb) ---

DEFAULT_TERM_MAPPING = {
    "bci": "brain-computer interface",
    "brain-computer interface (bci)": "brain-computer interface",
    "brain computer interface (bci)": "brain-computer interface",
    "brain computer interface": "brain-computer interface",
    "affective brain-computer interface": "brain-computer interface",
    "brain–computer interfaces": "brain-computer interface",
    "brain–computer interface": "brain-computer interface",
    "brain-computer interfaces": "brain-computer interface",
    "brain–computer interface (bci)": "brain-computer interface",
    "motor imagery (mi)": "motor imagery",
    "erp": "event-related potentials",
    "event-related potential": "event-related potentials",
    "steady-state visual evoked potential": "ssvep",
    "cnn": "convolutional neural network",
    "electrocardiography": "ecg",
    "electromyography": "emg",
    "convolutional neural network (cnn)": "convolutional neural network",
    "convolutional neural networks": "convolutional neural network",
    "svm": "support vector machine",
    "ica": "independent component analysis",
    "independent component analysis (ica)": "independent component analysis",
    "meg": "magnetoencephalography",
    "neuronal networks": "neural network",
    "neural networks": "neural network",
    "artifacts": "artifact removal",
    "emotion": "emotion recognition",
    "deep learning (dl)": "deep learning",
    "explainable artificial intelligence": "explainable ai",
}

DEFAULT_TOPIC_MIN_CLUSTER_SIZE = 10


class BERTopicPipeline:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        term_mapping: Optional[Dict] = None,
        llm_model: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
    ):
        self.model_name = model_name
        self.term_mapping = term_mapping or DEFAULT_TERM_MAPPING
        self.llm_model = llm_model
        self.ollama_url = ollama_url.rstrip("/")
        self.topic_model = None
        self.custom_labels: Dict[int, str] = {}
        self._last_docs: List[str] = []
        self._last_topics: List[int] = []

    def preprocess_keywords(self, df: pl.DataFrame, column: str = "Author Keywords") -> pl.DataFrame:
        """Standardizes and explodes keywords as per existing logic."""
        return df.with_columns(
            pl.col(column).str.split(";").alias("keyword_list")
        ).explode("keyword_list").with_columns(
            pl.col("keyword_list")
            .str.strip_chars()
            .str.to_lowercase()
            .alias("processed_keyword")
        ).filter(
            ~pl.col("processed_keyword").str.contains("(?i)eeg|electroencephalo")
        ).with_columns(
            pl.col("processed_keyword")
            .replace_strict(self.term_mapping, default=pl.col("processed_keyword"))
            .alias("standardized_word")
        )

    def _build_bertopic(self, n_docs: int, min_cluster_size: int = 10, *, seed: int = 42) -> BERTopic:
        """Builds a deterministic BERTopic instance sized to the corpus."""
        from sklearn.feature_extraction.text import CountVectorizer

        min_df_val = 2 if n_docs > 50 else 1
        vectorizer_model = CountVectorizer(stop_words="english", min_df=min_df_val, ngram_range=(1, 2))
        n_neighbors = max(2, min(15, n_docs - 1))
        n_components = max(2, min(5, n_docs - 2))

        if HAS_RAPIDS_CUML:
            umap_model = UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=0.0,
                metric="cosine",
                random_state=seed,
            )
            hdbscan_model = HDBSCAN(
                min_cluster_size=min_cluster_size,
                cluster_selection_method="eom",
                prediction_data=True,
            )
        else:
            from umap import UMAP as CPU_UMAP
            from hdbscan import HDBSCAN as CPU_HDBSCAN

            umap_model = CPU_UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=0.0,
                metric="cosine",
                random_state=seed,
            )
            hdbscan_model = CPU_HDBSCAN(
                min_cluster_size=min_cluster_size,
                metric="euclidean",
                cluster_selection_method="eom",
                prediction_data=True,
            )

        return BERTopic(
            embedding_model=self.model_name,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            calculate_probabilities=True,
        )

    def fit_model(self, docs: List[str], *, min_cluster_size: int = DEFAULT_TOPIC_MIN_CLUSTER_SIZE):
        """Fits BERTopic on a list of documents (abstracts)."""
        device = "cuda" if HAS_TORCH_CUDA else "cpu"
        logging.info(f"BERTopic: Fitting model using {device} (RAPIDS accelerated: {HAS_RAPIDS_CUML})")

        self.topic_model = self._build_bertopic(len(docs), min_cluster_size=min_cluster_size)
        topics, probs = self.topic_model.fit_transform(docs)
        self._last_docs = list(docs)
        self._last_topics = list(topics)
        return topics, probs

    def calculate_cagr(self, df: pl.DataFrame, count_col: str = "count", year_col: str = "Year") -> pl.DataFrame:
        """Calculates Compound Annual Growth Rate for standardized terms."""
        cagr_data = df.sort(year_col).group_by("standardized_word").agg(
            first_year_count=pl.col(count_col).first(),
            last_year_count=pl.col(count_col).last(),
            first_year=pl.col(year_col).first(),
            last_year=pl.col(year_col).last()
        )
        
        cagr_data = cagr_data.with_columns(
            years_diff=(pl.col("last_year") - pl.col("first_year")).cast(pl.Float64)
        )
        
        cagr_data = cagr_data.with_columns(
            pl.when((pl.col("years_diff") > 0) & (pl.col("first_year_count") > 0))
            .then((pl.col("last_year_count") / pl.col("first_year_count")).pow(1.0 / pl.col("years_diff")) - 1)
            .otherwise(None)
            .alias("cagr")
        ).with_columns(
            (pl.col("cagr") * 100).alias("cagr_percent")
        )
        
        return cagr_data.filter(
            (pl.col("years_diff") > 0) & (pl.col("last_year_count") >= 10)
        ).sort("cagr_percent", descending=True)

    def get_topics(self):
        if self.topic_model:
            return self.topic_model.get_topic_info()
        return None

    def get_topics_over_time(self, docs: List[str], timestamps: List[int]) -> pd.DataFrame:
        """Leverages BERTopic's topics_over_time to analyze how topics evolve."""
        if not self.topic_model:
            return pd.DataFrame()
        try:
            topics_over_time = self.topic_model.topics_over_time(docs, timestamps)
            return topics_over_time
        except Exception as e:
            logging.error(f"Failed to generate topics over time: {e}")
            return pd.DataFrame()

    def get_topic_keyword_matrix(self, df: pl.DataFrame, docs_col: str, keyword_col: str = "standardized_word") -> pd.DataFrame:
        """
        Creates a correlation matrix mapping author keywords to BERTopic clusters.
        Assumes `df` is the output of `preprocess_keywords` and has a `Topic` column
        assigned from the BERTopic predictions.
        """
        if not self.topic_model or "Topic" not in df.columns:
            return pd.DataFrame()

        try:
            # We want a crosstab/pivot of Topic vs Keyword
            pandas_df = df.to_pandas()
            # Filter out outlier topic
            pandas_df = pandas_df[pandas_df["Topic"] != -1]
            if pandas_df.empty:
                return pd.DataFrame()

            # Group by Topic and Keyword, count occurrences
            matrix = pd.crosstab(pandas_df["Topic"], pandas_df[keyword_col])

            # Map topic IDs to Topic Names for better readability
            topic_info = self.topic_model.get_topic_info()
            label_col = "CustomName" if "CustomName" in topic_info.columns else "Name"
            topic_name_map = dict(zip(topic_info["Topic"], topic_info[label_col]))

            matrix.index = matrix.index.map(lambda x: topic_name_map.get(x, f"Topic {x}"))
            return matrix
        except Exception as e:
            logging.error(f"Failed to generate topic-keyword correlation: {e}")
            return pd.DataFrame()

    def label_topic_with_llm(
        self,
        keywords: List[str],
        representative_docs: Optional[List[str]] = None,
        timeout: int = 90,
    ) -> Optional[str]:
        """Generates a concise 3-6 word topic label via a local Ollama endpoint, or returns None on failure."""
        if not self.llm_model or not keywords:
            return None

        import json
        import urllib.request

        docs_snippet = "\n".join(
            f"- {doc[:300].replace(chr(10), ' ')}"
            for doc in (representative_docs or [])[:3]
            if doc
        )
        prompt = (
            "Generate a concise, domain-accurate 3 to 6 word scientific topic title "
            "for a bibliometric cluster described by the following keywords"
            + (" and representative abstracts.\n" if docs_snippet else ".\n")
            + f"\nKeywords: {', '.join(keywords[:8])}\n"
            + (f"Sample abstracts:\n{docs_snippet}\n" if docs_snippet else "")
            + '\nReturn ONLY valid JSON: {"label": "<3 to 6 word title>"}'
        )

        payload = json.dumps({
            "model": self.llm_model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0},
        }).encode("utf-8")

        try:
            req = urllib.request.Request(
                f"{self.ollama_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    parsed = json.loads(body.get("response", "{}"))
                    label = str(parsed.get("label", "")).strip()
                    if label:
                        return label
        except Exception as e:
            logging.warning(f"LLM topic labeling failed (falling back to c-TF-IDF): {e}")

        return None

    def apply_llm_topic_labels(self) -> Dict[int, str]:
        """Labels all non-outlier topics using the configured Ollama model and updates BERTopic custom labels."""
        if not self.topic_model or not self.llm_model:
            return {}

        topic_info = self.topic_model.get_topic_info()
        labels: Dict[int, str] = {}
        for _, row in topic_info.iterrows():
            topic_id = int(row["Topic"])
            if topic_id == -1:
                continue
            words = [w[0] for w in (self.topic_model.get_topic(topic_id) or [])[:8]]
            rep_docs: List[str] = []
            if hasattr(self.topic_model, "get_representative_docs"):
                try:
                    rep_docs = self.topic_model.get_representative_docs(topic_id) or []
                except Exception:
                    rep_docs = []
            label = self.label_topic_with_llm(words, rep_docs)
            labels[topic_id] = label if label else str(row.get("Name", f"Topic {topic_id}"))

        if labels:
            self.custom_labels = labels
            if hasattr(self.topic_model, "set_topic_labels"):
                self.topic_model.set_topic_labels(labels)
        return labels

    def subcluster_oversized_topics(
        self,
        docs: Optional[List[str]] = None,
        topics: Optional[List[int]] = None,
        min_parent_size: int = 40,
        min_share: float = 0.35,
        max_passes: int = 2,
    ) -> pd.DataFrame:
        """Recursively sub-clusters oversized topics up to max_passes (pass 1 is the base fit)."""
        docs = docs if docs is not None else self._last_docs
        topics = topics if topics is not None else self._last_topics
        if not self.topic_model or not docs or not topics or max_passes < 2:
            return pd.DataFrame()

        total_docs = len(docs)
        base_info = self.topic_model.get_topic_info()
        label_col = "CustomName" if "CustomName" in base_info.columns else "Name"
        parent_labels = {
            int(r["Topic"]): str(self.custom_labels.get(int(r["Topic"])) or r[label_col])
            for _, r in base_info.iterrows()
        }

        rows: List[Dict] = []

        def _recurse(sub_docs: List[str], sub_topics: List[int], parent_id: int, parent_lbl: str, depth: int):
            if depth > max_passes or len(sub_docs) < 15:
                return
            min_cs = max(5, min(10, len(sub_docs) // 8))
            sub_model = self._build_bertopic(len(sub_docs), min_cluster_size=min_cs)
            try:
                child_topics, _ = sub_model.fit_transform(sub_docs)
            except Exception as e:
                logging.warning(f"Sub-clustering failed for topic {parent_id} at depth {depth}: {e}")
                return

            child_info = sub_model.get_topic_info()
            valid_children = child_info[child_info["Topic"] != -1]
            if len(valid_children) < 2:
                return

            for _, crow in valid_children.iterrows():
                cid = int(crow["Topic"])
                ccount = int(crow["Count"])
                words = [w[0] for w in (sub_model.get_topic(cid) or [])[:10]]
                rep_docs: List[str] = []
                if hasattr(sub_model, "get_representative_docs"):
                    try:
                        rep_docs = sub_model.get_representative_docs(cid) or []
                    except Exception:
                        rep_docs = []
                llm_lbl = self.label_topic_with_llm(words, rep_docs) if self.llm_model else None
                clabel = llm_lbl or str(crow.get("Name", f"Subtopic {cid}"))
                rows.append({
                    "parent_topic_id": parent_id,
                    "parent_label": parent_lbl,
                    "subtopic_id": f"{parent_id}.{cid}",
                    "subtopic_label": clabel,
                    "keywords": ", ".join(words[:10]),
                    "count": ccount,
                    "pass_depth": depth,
                })
                if depth < max_passes and ccount >= min_parent_size:
                    nested_docs = [d for d, t in zip(sub_docs, child_topics) if int(t) == cid]
                    _recurse(nested_docs, [cid] * len(nested_docs), cid, clabel, depth + 1)

        for _, row in base_info.iterrows():
            tid = int(row["Topic"])
            if tid == -1:
                continue
            count = int(row["Count"])
            if count < 15:
                continue
            if count >= min_parent_size or (total_docs > 0 and (count / total_docs) >= min_share):
                subset_docs = [d for d, t in zip(docs, topics) if int(t) == tid]
                _recurse(subset_docs, [tid] * len(subset_docs), tid, parent_labels.get(tid, f"Topic {tid}"), 2)

        return pd.DataFrame(rows)

    def get_research_lines(self, docs: Optional[List[str]] = None, nr_clusters: int = 5) -> pd.DataFrame:
        """Groups topics into broader 'Research Lines' using hierarchical clustering."""
        if not self.topic_model or len(self.topic_model.get_topic_info()) < 2:
            return pd.DataFrame()

        try:
            # Get basic topic info
            topic_info = self.topic_model.get_topic_info()
            
            research_lines = []
            for _, row in topic_info.iterrows():
                topic_id = row['Topic']
                if topic_id == -1: continue # Skip outliers
                
                # Get the top keywords for this topic
                words = [w[0] for w in self.topic_model.get_topic(topic_id)[:5]]
                topic_label = (
                    row.get("CustomName")
                    or self.custom_labels.get(topic_id)
                    or row.get("Name", f"Topic {topic_id}")
                )
                
                research_lines.append({
                    "topic_id": topic_id,
                    "topic_label": topic_label,
                    "keywords": ", ".join(words),
                    "count": row.get('Count', 0),
                })
                
            return pd.DataFrame(research_lines)
        except Exception as e:
            logging.error(f"Failed to generate research lines: {e}")
            return pd.DataFrame()


def detect_bursts_kleinberg(
    df: pd.DataFrame,
    term_col: str = "keyword",
    year_col: str = "Year",
    s: float = 2.0,
    gamma: float = 1.0,
    min_burst_weight: float = 1.0
) -> pd.DataFrame:
    """
    Implements Kleinberg's 2-state burst detection automaton over discrete annual counts.
    Identifies sudden surges in scientific term adoption across years (CiteSpace style).
    
    Parameters:
        df: DataFrame with term occurrences and publication years.
        term_col: Column containing the scientific term or keyword.
        year_col: Column containing the publication year.
        s: State transition multiplier (rate scaling parameter, typical 2.0).
        gamma: Transition cost scaling parameter (typical 1.0).
        min_burst_weight: Minimum weight threshold to retain burst.
    """
    if df.empty or term_col not in df.columns or year_col not in df.columns:
        return pd.DataFrame()

    clean = df.dropna(subset=[term_col, year_col]).copy()
    clean[year_col] = pd.to_numeric(clean[year_col], errors="coerce")
    clean = clean.dropna(subset=[year_col])
    clean[year_col] = clean[year_col].astype(int)

    all_years = sorted(clean[year_col].unique())
    if len(all_years) < 3:
        return pd.DataFrame()

    total_per_year = clean.groupby(year_col).size().to_dict()
    total_docs = sum(total_per_year.values())
    if total_docs == 0:
        return pd.DataFrame()

    bursts = []
    terms = clean[term_col].value_counts()
    top_terms = terms[terms >= 3].index.tolist()

    for term in top_terms:
        term_df = clean[clean[term_col] == term]
        term_counts = term_df.groupby(year_col).size().to_dict()

        # Vectors of occurrences (r_t) and total trials (d_t) per year
        r = np.array([term_counts.get(y, 0) for y in all_years], dtype=float)
        d = np.array([total_per_year.get(y, 1) for y in all_years], dtype=float)
        n_years = len(all_years)

        # Baseline probability p0 and burst probability p1
        p0 = float(sum(r)) / float(sum(d)) if sum(d) > 0 else 1e-6
        p0 = min(max(p0, 1e-6), 0.99)
        p1 = min(p0 * s, 0.999)

        if p1 <= p0:
            continue

        # Dynamic programming / Viterbi decoding over 2 states: 0 (baseline), 1 (burst)
        # Cost matrix: cost of emitting r[t] given state q in {0, 1}
        # Binomial log-likelihood loss
        def emit_cost(q, k, n):
            p = p1 if q == 1 else p0
            # negative log-likelihood: - (k*log(p) + (n-k)*log(1-p))
            k_clamped = min(k, n)
            return - (k_clamped * np.log(p) + (n - k_clamped) * np.log(1.0 - p))

        # Transition cost tau(q_prev, q_curr)
        # 0 -> 1: gamma * log(n_years), 1 -> 0: 0, 0 -> 0: 0, 1 -> 1: 0
        trans_cost_01 = gamma * np.log(n_years) if n_years > 1 else 0.0

        dp = np.zeros((n_years, 2))
        path = np.zeros((n_years, 2), dtype=int)

        dp[0, 0] = emit_cost(0, r[0], d[0])
        dp[0, 1] = emit_cost(1, r[0], d[0]) + trans_cost_01

        for t in range(1, n_years):
            # State 0 at t
            c00 = dp[t-1, 0]
            c10 = dp[t-1, 1]
            if c00 <= c10:
                dp[t, 0] = c00 + emit_cost(0, r[t], d[t])
                path[t, 0] = 0
            else:
                dp[t, 0] = c10 + emit_cost(0, r[t], d[t])
                path[t, 0] = 1

            # State 1 at t
            c01 = dp[t-1, 0] + trans_cost_01
            c11 = dp[t-1, 1]
            if c01 <= c11:
                dp[t, 1] = c01 + emit_cost(1, r[t], d[t])
                path[t, 1] = 0
            else:
                dp[t, 1] = c11 + emit_cost(1, r[t], d[t])
                path[t, 1] = 1

        # Traceback best state sequence
        best_state = 0 if dp[-1, 0] <= dp[-1, 1] else 1
        states = [best_state]
        for t in range(n_years - 1, 0, -1):
            best_state = path[t, best_state]
            states.append(best_state)
        states.reverse()

        # Identify contiguous burst spans (state == 1)
        in_burst = False
        start_idx = 0
        for idx, st in enumerate(states):
            if st == 1 and not in_burst:
                in_burst = True
                start_idx = idx
            elif st == 0 and in_burst:
                in_burst = False
                end_idx = idx - 1
                # Calculate burst weight / strength
                burst_r = sum(r[start_idx:end_idx+1])
                burst_d = sum(d[start_idx:end_idx+1])
                expected = burst_d * p0
                weight = max(0.0, burst_r - expected)
                if weight >= min_burst_weight:
                    bursts.append({
                        "Term": term,
                        "Weight": round(weight, 2),
                        "Start_Year": all_years[start_idx],
                        "End_Year": all_years[end_idx],
                        "Duration": all_years[end_idx] - all_years[start_idx] + 1
                    })

        if in_burst:
            end_idx = n_years - 1
            burst_r = sum(r[start_idx:end_idx+1])
            burst_d = sum(d[start_idx:end_idx+1])
            expected = burst_d * p0
            weight = max(0.0, burst_r - expected)
            if weight >= min_burst_weight:
                bursts.append({
                    "Term": term,
                    "Weight": round(weight, 2),
                    "Start_Year": all_years[start_idx],
                    "End_Year": all_years[end_idx],
                    "Duration": all_years[end_idx] - all_years[start_idx] + 1
                })

    res_df = pd.DataFrame(bursts)
    if not res_df.empty:
        res_df = res_df.sort_values(by=["Weight", "Start_Year"], ascending=[False, False]).reset_index(drop=True)
    return res_df

