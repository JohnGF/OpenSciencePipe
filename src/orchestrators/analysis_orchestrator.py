import logging
import os
import time
from typing import Optional, List
import polars as pl
import pandas as pd

from src.core.nlp import BERTopicPipeline, detect_bursts_kleinberg
try:
    from src.core.nlp import DEFAULT_TOPIC_MIN_CLUSTER_SIZE
except ImportError:
    DEFAULT_TOPIC_MIN_CLUSTER_SIZE = 10
from src.core.network import NetworkAnalysis
from src.core.viz import Visualization
from src.core.countries import CountryAnalysis
from src.core.citations import CitationsAnalysis

logger = logging.getLogger(__name__)

# Harvest year is incomplete at collection time: annual trajectory / epoch
# figures stop at the last complete year so a partial year never renders as a
# collapse. Deltas, growth (YTD-aware) and static matrices are unaffected.
_LAST_COMPLETE_YEAR = int(pd.Timestamp.now().year) - 1

def _print_stage_summary(title: str, bullets: List[str], elapsed_sec: Optional[float] = None):
    """Prints a clean ASCII bullet-point summary box to stdout."""
    time_header = f" (Execution: {elapsed_sec:.2f}s)" if elapsed_sec is not None else ""
    header = f"=== ANALYSIS SUMMARY: {title}{time_header} ==="
    border = "=" * max(len(header), 65)
    print(f"\n{border}\n{header}\n{border}")
    for bullet in bullets:
        print(f"  * {bullet}")
    if elapsed_sec is not None:
        print(f"  * Stage Execution Time: {elapsed_sec:.2f} seconds ({elapsed_sec/60:.2f} min)")
    print(f"{border}\n")

class AnalysisOrchestrator:
    """Handles the execution of analytical engines (Growth, Network, NLP, etc.)."""

    def __init__(self, output_dir: str, config: dict):
        self.output_dir = output_dir
        self.figures_dir = os.path.join(output_dir, "figures")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.figures_dir, exist_ok=True)
        self.config = config

        theme = self.config.get("theme", "whitegrid")
        self.viz = Visualization(style=theme)
        llm_model = self.config.get("llm_model", "llama3.2:3b") if self.config.get("llm_topic_naming", False) else None
        ollama_url = self.config.get("ollama_url", "http://localhost:11434")
        self.nlp = BERTopicPipeline(llm_model=llm_model, ollama_url=ollama_url)
        self.network = NetworkAnalysis()
        self.country_analyzer = CountryAnalysis()
        self.citation_analyzer = CitationsAnalysis()

        # State for stages that depend on each other
        self.last_cocit_df = None
        self.last_sparse_X = None
        self.last_ref_df = None
        self.last_edges_df = None

    def _should_run(self, stage_name: str, skip_flag: bool) -> bool:
        if skip_flag:
            return False
        stages = self.config.get("stages", None)
        if stages is not None:
            return stage_name in stages
        return True

    def analyze_references_dataset(self, df_pd: pd.DataFrame):
        """Dedicated path for pure reference datasets."""
        logger.info("Detected references dataset. Running co-citation and coupling analysis...")
        cocit_df, X = self.citation_analyzer.calculate_co_citation(df_pd)
        cocit_df.to_csv(os.path.join(self.output_dir, "network_cocitations.csv"), index=False)

        if not cocit_df.empty:
            logger.info("Running co-citation percolation threshold analysis...")
            try:
                percolation_df = self.citation_analyzer.perform_percolation_analysis(
                    cocit_df, 'cited_1', 'cited_2', 'co_citation_count'
                )
                if not percolation_df.empty:
                    percolation_df.to_csv(os.path.join(self.output_dir, "percolation_results.csv"), index=False)
                    self.viz.plot_percolation(
                        percolation_df, 'co_citation_count',
                        save_path=os.path.join(self.figures_dir, "percolation_analysis.pdf")
                    )
            except Exception as e:
                logger.exception(f"Error during percolation analysis: {e}")

        if X is not None:
            df_clean = df_pd[['source', 'destination']].dropna().drop_duplicates(subset=['source', 'destination'])
            source_codes, source_uniques = pd.factorize(df_clean['source'])
            coupling_df = self.citation_analyzer.calculate_bibliographic_coupling(X, source_uniques)
            coupling_df.to_csv(os.path.join(self.output_dir, "network_coupling.csv"), index=False)

        logger.info(f"References analysis complete. Outputs written to {self.output_dir}")

    def run_analysis(self, df_pd: pd.DataFrame, refs_path: Optional[str] = None):
        """Runs the main analysis pipeline on a validated publications dataframe."""
        df = pl.from_pandas(df_pd)
        df = df.filter(pl.col("Year").is_not_null())
        df = df.with_columns(pl.col("Year").cast(pl.Int64))

        t_pipeline_start = time.time()
        top_n_countries = self.config.get("top_n_countries", 10)
        min_pub = self.config.get("min_publications", 1)

        # 1. Growth
        if self._should_run("growth", False):
            print("\n>>> [STAGE 3.1] Yearly Growth & Projections - Generating growth charts and temporal data...")
            t_stage = time.time()
            logger.info("Generating yearly growth charts and projections...")
            growth_df = self.viz.plot_yearly_growth(df, save_path=os.path.join(self.figures_dir, "yearly_growth.pdf"))
            if growth_df is not None and not growth_df.empty:
                growth_df.to_csv(os.path.join(self.output_dir, "yearly_growth.csv"), index=False)
                total_pubs = int(growth_df["len"].sum())
                min_yr = int(growth_df["Year"].min())
                max_yr = int(growth_df["Year"].max())
                peak_idx = growth_df["len"].idxmax()
                peak_row = growth_df.loc[peak_idx]
                bullets = [
                    f"Total Publications: {total_pubs:,} across years {min_yr} to {max_yr}",
                    f"Peak Publication Year: {int(peak_row['Year'])} ({int(peak_row['len']):,} publications)",
                ]
                if "is_projected" in growth_df.columns and growth_df["is_projected"].any():
                    proj_row = growth_df[growth_df["is_projected"]].iloc[0]
                    bullets.append(f"Current Year ({int(proj_row['Year'])}): {int(proj_row['len']):,} YTD (Projected Full Year: {int(proj_row['projected_len']):,})")
                _print_stage_summary("Yearly Growth & Projections", bullets, elapsed_sec=time.time() - t_stage)

        # 2. Country
        if self._should_run("country", self.config.get("skip_country", False)) and "Affiliations" in df_pd.columns:
            print("\n>>> [STAGE 3.2] Country Evolution - Parsing author affiliations and mapping world distribution...")
            t_stage = time.time()
            exploded_pub, country_ev = self.country_analyzer.process_countries(df)
            if not country_ev.empty:
                country_ev.to_csv(os.path.join(self.output_dir, "country_evolution.csv"), index=False)
                self.viz.plot_country_evolution(country_ev, top_n=top_n_countries, save_path=os.path.join(self.figures_dir, "country_evolution.pdf"))
                self.viz.plot_country_choropleth_map(country_ev, save_path=os.path.join(self.figures_dir, "country_world_map.pdf"))
                country_totals = country_ev.groupby("Country")["Count"].sum().sort_values(ascending=False)
                top_5 = country_totals.head(5)
                top_5_str = ", ".join([f"{c} ({int(cnt):,})" for c, cnt in top_5.items()])
                top_country_name = country_totals.index[0]
                bullets = [
                    f"Total Contributing Countries Identified: {len(country_totals)}",
                    f"Top Contributor Country: {top_country_name} ({int(country_totals.iloc[0]):,} papers)",
                    f"Top 5 Countries: {top_5_str}",
                ]
                _print_stage_summary("Country Evolution", bullets, elapsed_sec=time.time() - t_stage)

        # 3. Keyword CAGR
        if self._should_run("cagr", self.config.get("skip_cagr", False)) and "Author Keywords" in df_pd.columns:
            print("\n>>> [STAGE 3.3] Keyword CAGR Analysis - Evaluating topic growth rates and compound trends...")
            t_stage = time.time()
            try:
                kw_df = self.nlp.preprocess_keywords(df, column="Author Keywords")
                if not kw_df.is_empty():
                    kw_counts = kw_df.group_by(["Year", "standardized_word"]).len().rename({"len": "count"})
                    cagr_df = self.nlp.calculate_cagr(kw_counts, count_col="count", year_col="Year")
                    if not cagr_df.is_empty():
                        cagr_pandas = cagr_df.to_pandas()
                        cagr_pandas.to_csv(os.path.join(self.output_dir, "keywords_cagr.csv"), index=False)
                        self.viz.plot_keywords_cagr(cagr_pandas, save_path=os.path.join(self.figures_dir, "keywords_cagr.pdf"))
                        top_5_cagr = cagr_pandas.nlargest(5, "cagr_percent")
                        top_5_kw_str = ", ".join([f"{r['standardized_word']} (+{r['cagr_percent']:.1f}%)" for _, r in top_5_cagr.iterrows()])
                        bullets = [
                            f"Total Unique Keywords Analyzed: {len(cagr_pandas):,}",
                            f"Top Trending Research Focus: '{top_5_cagr.iloc[0]['standardized_word']}' (+{top_5_cagr.iloc[0]['cagr_percent']:.1f}% CAGR)",
                            f"Top 5 Fastest Growing Keywords: {top_5_kw_str}",
                        ]

                        bursts_df = detect_bursts_kleinberg(
                            kw_df.select(["Year", "standardized_word"]).to_pandas(),
                            term_col="standardized_word",
                            year_col="Year",
                        )
                        if not bursts_df.empty:
                            bursts_df.to_csv(os.path.join(self.output_dir, "keywords_bursts.csv"), index=False)
                            top_3_b = ", ".join([
                                f"{r['Term']} ({int(r['Start_Year'])}-{int(r['End_Year'])}, w={r['Weight']:.1f})"
                                for _, r in bursts_df.head(3).iterrows()
                            ])
                            bullets.append(f"Kleinberg Keyword Bursts Detected: {len(bursts_df)} (Top: {top_3_b})")

                        _print_stage_summary("Keyword CAGR Analysis", bullets, elapsed_sec=time.time() - t_stage)
            except Exception as e:
                print(f">>> [ERROR] Failed to run keyword CAGR analysis: {e}")
                logger.error(f"Failed to run keyword CAGR analysis: {e}")

        # 3b. Co-Word Analysis
        if self._should_run("coword", self.config.get("skip_coword", False)) and "Author Keywords" in df_pd.columns:
            print("\n>>> [STAGE 3.3b] Co-Word Analysis - Building keyword co-occurrence network and strategic diagram...")
            t_stage = time.time()
            try:
                from src.core.coword import CoWordAnalyzer
                from src.core.exporters.coword_exporter import export_coword_themes_table

                min_freq = int(self.config.get("coword_min_freq", 2))
                normalization = self.config.get("coword_norm", "association_strength")
                analyzer = CoWordAnalyzer(min_freq=min_freq, normalization=normalization)
                coword_result = analyzer.analyze(df, keyword_col="Author Keywords")

                data_dir = os.path.join(self.output_dir, "data")
                tables_dir = os.path.join(self.output_dir, "tables")
                os.makedirs(data_dir, exist_ok=True)
                os.makedirs(tables_dir, exist_ok=True)

                coword_result.nodes_df.to_csv(os.path.join(data_dir, "coword_nodes.csv"), index=False)
                coword_result.edges_df.to_csv(os.path.join(data_dir, "coword_edges.csv"), index=False)
                coword_result.themes_df.to_csv(os.path.join(data_dir, "coword_themes.csv"), index=False)

                self.viz.plot_coword_network(
                    coword_result,
                    save_path=os.path.join(self.figures_dir, "Figure_coword_network.pdf"),
                )
                if coword_result.themes_df is not None and not coword_result.themes_df.empty:
                    self.viz.plot_strategic_diagram(
                        coword_result.themes_df,
                        save_path=os.path.join(self.figures_dir, "Figure_strategic_diagram.pdf"),
                    )
                export_coword_themes_table(self.output_dir, themes_df=coword_result.themes_df, force=True)

                bullets = [
                    f"Keywords in Network: {len(coword_result.nodes_df):,}",
                    f"Co-occurrence Edges: {len(coword_result.edges_df):,}",
                    f"Thematic Clusters Identified: {len(coword_result.themes_df):,}",
                ]
                _print_stage_summary("Co-Word Analysis", bullets, elapsed_sec=time.time() - t_stage)
            except ImportError as e:
                print(f">>> [WARNING] Co-word analysis skipped (module unavailable): {e}")
                logger.warning(f"Co-word analysis skipped (module unavailable): {e}")
            except Exception as e:
                print(f">>> [ERROR] Failed to run co-word analysis: {e}")
                logger.error(f"Failed to run co-word analysis: {e}")

        # 3c. Keyword Thematic Evolution Across Time Slices
        if self._should_run("thematic_evolution", self.config.get("skip_thematic_evolution", False)) and "Author Keywords" in df_pd.columns and "Year" in df_pd.columns:
            print("\n>>> [STAGE 3.3c] Keyword Thematic Evolution - Tracking keyword clusters across time slices...")
            t_stage = time.time()
            try:
                from src.core.thematic_evolution import ThematicEvolutionAnalyzer
                from src.core.exporters.thematic_evolution_exporter import export_thematic_evolution_table

                min_freq = int(self.config.get("coword_min_freq", 2))
                normalization = self.config.get("coword_norm", "association_strength")
                n_periods = int(self.config.get("evolution_periods", 3))
                evo_analyzer = ThematicEvolutionAnalyzer(min_freq=min_freq, normalization=normalization)
                periods = evo_analyzer.default_periods(df, year_col="Year", n_periods=n_periods)
                evo_result = evo_analyzer.analyze(df, periods=periods, year_col="Year", keyword_col="Author Keywords")

                data_dir = os.path.join(self.output_dir, "data")
                os.makedirs(data_dir, exist_ok=True)
                evo_result.period_themes_df.to_csv(os.path.join(data_dir, "thematic_evolution_themes.csv"), index=False)
                evo_result.transitions_df.to_csv(os.path.join(data_dir, "thematic_evolution_transitions.csv"), index=False)
                evo_result.theme_lifecycle_df.to_csv(os.path.join(data_dir, "thematic_evolution_lifecycle.csv"), index=False)

                self.viz.plot_keyword_thematic_evolution(
                    evo_result,
                    save_path=os.path.join(self.figures_dir, "Figure_thematic_evolution.pdf"),
                )
                export_thematic_evolution_table(
                    self.output_dir,
                    transitions_df=evo_result.transitions_df,
                    lifecycle_df=evo_result.theme_lifecycle_df,
                )
                bullets = [
                    f"Time Slices: {len(evo_result.periods)}",
                    f"Period Themes: {len(evo_result.period_themes_df):,}",
                    f"Transitions Tracked: {len(evo_result.transitions_df):,}",
                ]
                _print_stage_summary("Keyword Thematic Evolution", bullets, elapsed_sec=time.time() - t_stage)
            except ImportError as e:
                logger.warning(f"Keyword thematic evolution skipped (module unavailable): {e}")
            except Exception as e:
                print(f">>> [ERROR] Failed to run keyword thematic evolution: {e}")
                logger.error(f"Failed to run keyword thematic evolution: {e}")

        # 3d. Author Co-Citation Analysis
        if self._should_run("author_cocitation", self.config.get("skip_author_cocitation", False)) and "References" in df_pd.columns:
            print("\n>>> [STAGE 3.3d] Author Co-Citation Analysis - Mapping cited-scholar structure...")
            t_stage = time.time()
            try:
                from src.core.author_cocitation import AuthorCoCitationAnalyzer
                from src.core.exporters.author_cocitation_exporter import export_author_cocitation_table

                min_cit = int(self.config.get("aca_min_citations", 2))
                aca_analyzer = AuthorCoCitationAnalyzer(min_citations=min_cit)
                aca_result = aca_analyzer.analyze(df_pd, references_col="References")

                data_dir = os.path.join(self.output_dir, "data")
                os.makedirs(data_dir, exist_ok=True)
                aca_result.nodes_df.to_csv(os.path.join(data_dir, "author_cocitation_nodes.csv"), index=False)
                aca_result.edges_df.to_csv(os.path.join(data_dir, "author_cocitation_edges.csv"), index=False)
                aca_result.clusters_df.to_csv(os.path.join(data_dir, "author_cocitation_clusters.csv"), index=False)

                self.viz.plot_author_cocitation_network(
                    aca_result,
                    save_path=os.path.join(self.figures_dir, "Figure_author_cocitation.pdf"),
                )
                export_author_cocitation_table(
                    self.output_dir,
                    nodes_df=aca_result.nodes_df,
                    clusters_df=aca_result.clusters_df,
                )
                bullets = [
                    f"Cited Authors: {len(aca_result.nodes_df):,}",
                    f"Author Co-Citation Edges: {len(aca_result.edges_df):,}",
                    f"Author Clusters: {len(aca_result.clusters_df):,}",
                ]
                _print_stage_summary("Author Co-Citation Analysis", bullets, elapsed_sec=time.time() - t_stage)
            except ImportError as e:
                logger.warning(f"Author co-citation analysis skipped (module unavailable): {e}")
            except Exception as e:
                print(f">>> [ERROR] Failed to run author co-citation analysis: {e}")
                logger.error(f"Failed to run author co-citation analysis: {e}")

        # 3e. Historiographic Citation Paths
        if self._should_run("historiograph", self.config.get("skip_historiograph", False)) and "References" in df_pd.columns:
            print("\n>>> [STAGE 3.3e] Historiographic Citation Paths - Extracting direct-citation backbone...")
            t_stage = time.time()
            try:
                from src.core.historiograph import HistoriographAnalyzer
                from src.core.exporters.historiograph_exporter import export_historiograph_table

                top_n = int(self.config.get("historiograph_top_n", 30))
                hist_analyzer = HistoriographAnalyzer(top_n_nodes=top_n)
                hist_result = hist_analyzer.analyze(df_pd)

                data_dir = os.path.join(self.output_dir, "data")
                os.makedirs(data_dir, exist_ok=True)
                hist_result.nodes_df.to_csv(os.path.join(data_dir, "historiograph_nodes.csv"), index=False)
                hist_result.edges_df.to_csv(os.path.join(data_dir, "historiograph_edges.csv"), index=False)

                self.viz.plot_historiograph(
                    hist_result,
                    save_path=os.path.join(self.figures_dir, "Figure_historiograph.pdf"),
                )
                export_historiograph_table(
                    self.output_dir,
                    nodes_df=hist_result.nodes_df,
                    paths=hist_result.paths,
                )
                bullets = [
                    f"Milestone Papers: {len(hist_result.nodes_df):,}",
                    f"Direct Citation Edges: {len(hist_result.edges_df):,}",
                    f"Main Paths Extracted: {len(hist_result.paths):,}",
                ]
                _print_stage_summary("Historiographic Citation Paths", bullets, elapsed_sec=time.time() - t_stage)
            except ImportError as e:
                logger.warning(f"Historiographic citation paths skipped (module unavailable): {e}")
            except Exception as e:
                print(f">>> [ERROR] Failed to run historiographic citation paths: {e}")
                logger.error(f"Failed to run historiographic citation paths: {e}")

        # 3f. Reference Publication Year Spectroscopy (RPYS)
        if self._should_run("rpys", self.config.get("skip_rpys", False)) and "References" in df_pd.columns:
            print("\n>>> [STAGE 3.3f] RPYS - Detecting historical reference peaks...")
            t_stage = time.time()
            try:
                from src.core.rpys import RPYSAnalyzer
                from src.core.exporters.rpys_exporter import export_rpys_table

                rpys_result = RPYSAnalyzer().analyze(df_pd, references_col="References")
                data_dir = os.path.join(self.output_dir, "data")
                os.makedirs(data_dir, exist_ok=True)
                rpys_result.yearly_df.to_csv(os.path.join(data_dir, "rpys_yearly.csv"), index=False)
                rpys_result.peaks_df.to_csv(os.path.join(data_dir, "rpys_peaks.csv"), index=False)

                self.viz.plot_rpys(
                    rpys_result,
                    save_path=os.path.join(self.figures_dir, "Figure_rpys.pdf"),
                )
                export_rpys_table(self.output_dir, peaks_df=rpys_result.peaks_df)
                _print_stage_summary(
                    "RPYS",
                    [f"Reference Years Spanned: {len(rpys_result.yearly_df):,}", f"Peak Years Detected: {len(rpys_result.peaks_df):,}"],
                    elapsed_sec=time.time() - t_stage,
                )
            except Exception as e:
                print(f">>> [ERROR] Failed to run RPYS: {e}")
                logger.error(f"Failed to run RPYS: {e}")

        # 3g. Three-Field Plot (Authors x Keywords x Sources)
        if self._should_run("three_field", self.config.get("skip_three_field", False)):
            print("\n>>> [STAGE 3.3g] Three-Field Plot - Mapping Authors x Keywords x Sources...")
            t_stage = time.time()
            try:
                from src.core.three_field import ThreeFieldAnalyzer

                top_n = int(self.config.get("three_field_top_n", 10))
                tf_result = ThreeFieldAnalyzer(top_n_per_field=top_n).analyze(df_pd)
                if not tf_result.links_df.empty:
                    data_dir = os.path.join(self.output_dir, "data")
                    os.makedirs(data_dir, exist_ok=True)
                    tf_result.nodes_df.to_csv(os.path.join(data_dir, "three_field_nodes.csv"), index=False)
                    tf_result.links_df.to_csv(os.path.join(data_dir, "three_field_links.csv"), index=False)
                    self.viz.plot_three_field_sankey(
                        tf_result,
                        save_path=os.path.join(self.figures_dir, "Figure_three_field.pdf"),
                    )
                _print_stage_summary(
                    "Three-Field Plot",
                    [f"Nodes: {len(tf_result.nodes_df):,}", f"Flow Links: {len(tf_result.links_df):,}"],
                    elapsed_sec=time.time() - t_stage,
                )
            except Exception as e:
                print(f">>> [ERROR] Failed to run Three-Field Plot: {e}")
                logger.error(f"Failed to run Three-Field Plot: {e}")

        # 3h. Bradford's Law, Lotka's Law, Author Impact Metrics & Source Co-Citation
        if self._should_run("scientometrics", self.config.get("skip_scientometrics", False)):
            print("\n>>> [STAGE 3.3h] Scientometric Laws & Impact - Running Bradford, Lotka, h/g/m-index, and Source Co-Citation...")
            t_stage = time.time()
            try:
                from src.core.scientometrics import BradfordAnalyzer, LotkaAnalyzer, SourceCoCitationAnalyzer
                from src.core.exporters.scientometrics_exporter import export_bradford_table, export_author_impact_table

                data_dir = os.path.join(self.output_dir, "data")
                os.makedirs(data_dir, exist_ok=True)

                bradford_res = BradfordAnalyzer().analyze(df_pd)
                if not bradford_res.sources_df.empty:
                    bradford_res.sources_df.to_csv(os.path.join(data_dir, "bradford_sources.csv"), index=False)
                    bradford_res.zones_df.to_csv(os.path.join(data_dir, "bradford_zones.csv"), index=False)
                    self.viz.plot_bradford_law(bradford_res, save_path=os.path.join(self.figures_dir, "Figure_bradford_law.pdf"))
                    export_bradford_table(self.output_dir, zones_df=bradford_res.zones_df, sources_df=bradford_res.sources_df)

                lotka_res = LotkaAnalyzer().analyze(df_pd)
                if not lotka_res.author_metrics_df.empty:
                    lotka_res.distribution_df.to_csv(os.path.join(data_dir, "lotka_distribution.csv"), index=False)
                    lotka_res.author_metrics_df.to_csv(os.path.join(data_dir, "author_impact_metrics.csv"), index=False)
                    self.viz.plot_lotka_law(lotka_res, save_path=os.path.join(self.figures_dir, "Figure_lotka_law.pdf"))
                    export_author_impact_table(self.output_dir, author_metrics_df=lotka_res.author_metrics_df)

                if "References" in df_pd.columns:
                    src_cocit = SourceCoCitationAnalyzer().analyze(df_pd)
                    if not src_cocit.nodes_df.empty:
                        src_cocit.nodes_df.to_csv(os.path.join(data_dir, "source_cocitation_nodes.csv"), index=False)
                        src_cocit.edges_df.to_csv(os.path.join(data_dir, "source_cocitation_edges.csv"), index=False)
                        self.viz.plot_source_cocitation_network(
                            src_cocit,
                            save_path=os.path.join(self.figures_dir, "Figure_source_cocitation.pdf"),
                        )

                _print_stage_summary(
                    "Scientometric Laws & Impact",
                    [
                        f"Bradford Multiplier k: {bradford_res.bradford_multiplier:.2f}",
                        f"Lotka Exponent beta: {lotka_res.beta:.2f}",
                        f"Authors Ranked: {len(lotka_res.author_metrics_df):,}",
                    ],
                    elapsed_sec=time.time() - t_stage,
                )
            except Exception as e:
                print(f">>> [ERROR] Failed to run scientometric laws: {e}")
                logger.error(f"Failed to run scientometric laws: {e}")

        # 3i. Aggregated Bibliographic Coupling (Source / Author / Country)
        if self._should_run("aggregated_coupling", self.config.get("skip_aggregated_coupling", False)) and "References" in df_pd.columns:
            print("\n>>> [STAGE 3.3i] Aggregated Bibliographic Coupling - Mapping shared reference fronts...")
            t_stage = time.time()
            try:
                from src.core.aggregated_coupling import AggregatedCouplingAnalyzer
                from src.core.exporters.aggregated_coupling_exporter import export_aggregated_coupling_table

                entity_type = self.config.get("agg_coupling_entity", "source")
                agg_res = AggregatedCouplingAnalyzer(entity_type=entity_type).analyze(df_pd)
                data_dir = os.path.join(self.output_dir, "data")
                os.makedirs(data_dir, exist_ok=True)
                agg_res.nodes_df.to_csv(os.path.join(data_dir, f"aggregated_coupling_{entity_type}_nodes.csv"), index=False)
                agg_res.edges_df.to_csv(os.path.join(data_dir, f"aggregated_coupling_{entity_type}_edges.csv"), index=False)

                self.viz.plot_aggregated_coupling_network(
                    agg_res,
                    save_path=os.path.join(self.figures_dir, f"Figure_aggregated_coupling_{entity_type}.pdf"),
                )
                export_aggregated_coupling_table(self.output_dir, nodes_df=agg_res.nodes_df, entity_type=entity_type)
                _print_stage_summary(
                    "Aggregated Bibliographic Coupling",
                    [f"Entity Type: {entity_type}", f"Nodes: {len(agg_res.nodes_df):,}", f"Coupling Edges: {len(agg_res.edges_df):,}"],
                    elapsed_sec=time.time() - t_stage,
                )
            except Exception as e:
                print(f">>> [ERROR] Failed to run aggregated bibliographic coupling: {e}")
                logger.error(f"Failed to run aggregated bibliographic coupling: {e}")

        # 4. NLP
        if self._should_run("nlp", self.config.get("skip_nlp", False)):
            print("\n>>> [STAGE 3.4] Topic Modeling - Running BERTopic clustering and theme extraction...")
            t_stage = time.time()
            docs = df["Abstract"].drop_nulls().to_list()
            if len(docs) >= 10:
                min_cluster_size = self.config.get("topic_min_cluster_size", DEFAULT_TOPIC_MIN_CLUSTER_SIZE)
                topics, probs = self.nlp.fit_model(docs, min_cluster_size=min_cluster_size)
                if self.config.get("llm_topic_naming", False):
                    self.nlp.apply_llm_topic_labels()
                topic_info = self.nlp.get_topics()
                if topic_info is not None:
                    topic_info.to_csv(os.path.join(self.output_dir, "topic_info.csv"), index=False)
                    self.viz.plot_topic_distribution(topic_info, save_path=os.path.join(self.figures_dir, "topic_word_scores.pdf"))

                research_lines = self.nlp.get_research_lines(nr_clusters=5)
                if not research_lines.empty:
                    research_lines.to_csv(os.path.join(self.output_dir, "topic_research_lines.csv"), index=False)

                subclusters_df = pd.DataFrame()
                subcluster_threshold = self.config.get("subcluster_threshold", 0)
                if subcluster_threshold > 0:
                    subclusters_df = self.nlp.subcluster_oversized_topics(
                        docs=docs,
                        topics=topics,
                        min_parent_size=subcluster_threshold,
                        max_passes=self.config.get("subcluster_passes", 2),
                    )
                    if not subclusters_df.empty:
                        subclusters_df.to_csv(os.path.join(self.output_dir, "topic_subclusters.csv"), index=False)

                if topic_info is not None:
                    valid_topics = topic_info[topic_info["Topic"] != -1]
                    top_3_t = valid_topics.nlargest(3, "Count")
                    top_3_str = "; ".join([f"Topic {r['Topic']} ({(r.get('CustomName') or r['Name'])[:30]}...): {r['Count']} papers" for _, r in top_3_t.iterrows()])
                    bullets = [
                        f"Abstracts Modeled: {len(docs):,}",
                        f"Discovered Distinct Topics: {len(valid_topics)}",
                        f"Top 3 Dominant Themes: {top_3_str}",
                        f"High-Level Research Lines Generated: {len(research_lines)}"
                    ]
                    if not subclusters_df.empty:
                        bullets.append(f"Recursive Sub-Clusters Generated: {len(subclusters_df)}")
                    _print_stage_summary("Topic Modeling (BERTopic)", bullets, elapsed_sec=time.time() - t_stage)
            else:
                print(">>> [WARNING] Too few abstracts for BERTopic (minimum 10 required). Skipping Stage 3.4.")
                logger.warning("Too few abstracts for BERTopic.")

        # 5. Network
        if self._should_run("network", self.config.get("skip_network", False)):
            print("\n>>> [STAGE 3.5] Co-Authorship Network - Constructing collaborator graphs and communities...")
            t_stage = time.time()
            edges_df, node_meta = self.network.build_co_authorship_graph(df)

            if hasattr(edges_df, "to_pandas"): edges_df = edges_df.to_pandas()
            if hasattr(node_meta, "to_pandas"): node_meta = node_meta.to_pandas()

            if min_pub > 1 and not node_meta.empty:
                node_meta = node_meta[node_meta['num_publications'] >= min_pub]
                valid_vertices = set(node_meta['vertex'])
                edges_df = edges_df[edges_df['source_id'].isin(valid_vertices) & edges_df['dest_id'].isin(valid_vertices)]

            edges_df.to_csv(os.path.join(self.output_dir, "network_edges.csv"), index=False)
            node_meta.to_csv(os.path.join(self.output_dir, "network_nodes.csv"), index=False)
            self.last_edges_df = edges_df

            if not edges_df.empty and not node_meta.empty:
                top_per_comm = self.config.get("top_per_community", 1)
                self.viz.plot_network(edges_df, node_meta, save_path=os.path.join(self.figures_dir, "network_graph.pdf"), top_per_community=top_per_comm)
                self.viz.plot_circular_community_network(edges_df, node_meta, save_path=os.path.join(self.figures_dir, "network_circular_chord.pdf"), top_per_community=top_per_comm)
                num_nodes = len(node_meta)
                num_edges = len(edges_df)
                num_comms = node_meta['partition'].nunique() if 'partition' in node_meta.columns else 0
                leaders = []
                if 'partition' in node_meta.columns and 'author_name' in node_meta.columns and 'num_publications' in node_meta.columns:
                    for _, group in node_meta.groupby('partition'):
                        top_author = group.sort_values('num_publications', ascending=False).iloc[0]['author_name']
                        leaders.append(top_author)
                leaders_str = ", ".join(leaders[:5]) if leaders else "N/A"
                bullets = [
                    f"Author Network Nodes: {num_nodes:,}",
                    f"Co-authorship Connections (Edges): {num_edges:,}",
                    f"Author Communities Discovered: {num_comms}",
                    f"Top Community Representative Leaders: {leaders_str}",
                ]
                _print_stage_summary("Co-Authorship Network", bullets, elapsed_sec=time.time() - t_stage)

        # 6. Co-Citation
        cocitation_min_weights = self.config.get("cocitation_min_weights") or []
        if cocitation_min_weights or self._should_run("cocitation", False):
            print("\n>>> [STAGE 3.6] Co-Citation Network - Processing reference coupling and citation paths...")
            t_stage = time.time()
            ref_df = None
            if refs_path and os.path.exists(refs_path):
                ref_df = pd.read_csv(refs_path)
            elif "References" in df_pd.columns and df_pd["References"].notnull().any():
                ref_df = self.citation_analyzer.extract_references_df(df_pd)

            if ref_df is not None and not ref_df.empty:
                cocit_df, X = self.citation_analyzer.calculate_co_citation(ref_df)
                if cocitation_min_weights:
                    sweep = self.citation_analyzer.summarize_cocitation_thresholds(cocit_df, cocitation_min_weights)
                    sweep.to_csv(os.path.join(self.output_dir, "cocitation_thresholds.csv"), index=False)
                if not cocit_df.empty:
                    cocit_df.to_csv(os.path.join(self.output_dir, "network_cocitations.csv"), index=False)
                    title_map = {}
                    if "Title" in df_pd.columns:
                        for _, r in df_pd.iterrows():
                            eid = str(r.get("EID", "") or "").strip()
                            doi = str(r.get("DOI", "") or "").strip()
                            t = str(r.get("Title", "") or "").strip()
                            url = f"https://doi.org/{doi}" if doi else (f"https://openalex.org/{eid}" if eid else "")
                            if eid:
                                title_map[eid] = {"title": t, "url": url}
                            if doi:
                                title_map[doi] = {"title": t, "url": url}

                    self.viz.plot_cocitation_network(cocit_df, title_map=title_map, save_path=os.path.join(self.figures_dir, "cocitation_graph.pdf"))
                    self.last_cocit_df, self.last_sparse_X, self.last_ref_df = cocit_df, X, ref_df
                    top_pair = cocit_df.iloc[0]
                    bullets = [
                        f"Total Reference Links Extracted: {len(ref_df):,}",
                        f"Unique Cited Publications: {ref_df['destination'].nunique():,}",
                        f"Co-Citation Connections Found: {len(cocit_df):,}",
                        f"Top Co-Cited Pair: '{str(top_pair['cited_1'])[:30]}' & '{str(top_pair['cited_2'])[:30]}' ({int(top_pair['co_citation_count']):,} co-citations)",
                    ]
                    _print_stage_summary("Co-Citation Network Analysis", bullets, elapsed_sec=time.time() - t_stage)

        # 7. Coupling
        if self._should_run("coupling", False) and self.last_sparse_X is not None and self.last_ref_df is not None:
            print("\n>>> [STAGE 3.7] Bibliographic Coupling - Mapping source intersections...")
            t_stage = time.time()
            df_clean = self.last_ref_df[['source', 'destination']].dropna().drop_duplicates(subset=['source', 'destination'])
            _, source_uniques = pd.factorize(df_clean['source'])
            coupling_df = self.citation_analyzer.calculate_bibliographic_coupling(self.last_sparse_X, source_uniques)
            if not coupling_df.empty:
                coupling_df.to_csv(os.path.join(self.output_dir, "network_coupling.csv"), index=False)
                bullets = [
                    f"Bibliographic Coupling Pairs Found: {len(coupling_df):,}",
                    f"Top Coupled Pair Weight: {int(coupling_df['coupling_weight'].max()):,} shared references",
                ]
                _print_stage_summary("Bibliographic Coupling Analysis", bullets, elapsed_sec=time.time() - t_stage)

        # 8. Percolation
        if self._should_run("percolation", self.config.get("skip_percolation", False)):
            print("\n>>> [STAGE 3.8] Percolation Threshold Analysis - Evaluating network resilience...")
            t_stage = time.time()
            edges_for_perc = self.last_edges_df
            if edges_for_perc is None and os.path.exists(os.path.join(self.output_dir, "network_edges.csv")):
                edges_for_perc = pd.read_csv(os.path.join(self.output_dir, "network_edges.csv"))

            if edges_for_perc is not None and not edges_for_perc.empty:
                s_col = 'source' if 'source' in edges_for_perc.columns else 'source_id'
                d_col = 'destination' if 'destination' in edges_for_perc.columns else 'dest_id'
                w_col = 'weight' if 'weight' in edges_for_perc.columns else edges_for_perc.columns[-1]

                percolation_df = self.citation_analyzer.perform_percolation_analysis(edges_for_perc, s_col, d_col, w_col)
                if not percolation_df.empty:
                    percolation_df.to_csv(os.path.join(self.output_dir, "percolation_results.csv"), index=False)
                    self.viz.plot_percolation(percolation_df, w_col, save_path=os.path.join(self.figures_dir, "percolation_analysis.pdf"))
                    num_steps = len(percolation_df)
                    max_lcc_pct = percolation_df['lcc_nodes_percentage_of_filtered'].max() if 'lcc_nodes_percentage_of_filtered' in percolation_df.columns else 0.0
                    bullets = [
                        f"Weight Cutoff Steps Evaluated: {num_steps}",
                        f"Peak Giant Component (LCC) Coverage: {max_lcc_pct:.1f}% of filtered network",
                        f"Results saved to: {os.path.join(self.output_dir, 'percolation_results.csv')}",
                    ]
                    _print_stage_summary("Percolation Analysis", bullets, elapsed_sec=time.time() - t_stage)

        # 9. Supplementary scaffold figures (query-neutral, generated so the
        #    compiled document always includes every figure referenced by the
        #    IEEEtran scaffold).
        print("\n>>> [STAGE 3.9] Generating Supplementary Scaffold Figures...")
        self._generate_supplementary_figures(df_pd)

        total_elapsed = time.time() - t_pipeline_start
        print(f"\n>>> [ANALYSIS STAGE COMPLETE] Main analytical routines finished in {total_elapsed:.2f} seconds.")
        logger.info(f"Analysis complete in {total_elapsed:.2f}s.")

    def _generate_supplementary_figures(self, df_pd: pd.DataFrame):
        """Regenerates temporal delta, LLM paradigm, and method x application figures."""
        from src.core.temporal_delta import TemporalDeltaAnalysis

        # Temporal delta shifts (Author Keywords + Year)
        if "Author Keywords" in df_pd.columns and "Year" in df_pd.columns:
            try:
                records = []
                for _, r in df_pd.dropna(subset=["Author Keywords", "Year"]).iterrows():
                    yr = int(r["Year"])
                    for k in str(r["Author Keywords"]).split(";"):
                        k_clean = k.strip().lower()
                        if k_clean:
                            records.append({"Keyword": k_clean, "Year": yr})
                kdf = pd.DataFrame(records)
                if not kdf.empty:
                    delta_df = TemporalDeltaAnalysis().compute_temporal_deltas(
                        kdf, category_col="Keyword", year_col="Year"
                    )
                    if delta_df is not None and not delta_df.empty:
                        self.viz.plot_temporal_delta_shifts(
                            delta_df,
                            title_suffix="Research Focus Areas",
                            save_path=os.path.join(self.figures_dir, "temporal_delta_shifts.pdf"),
                        )
                        logger.info("Generated temporal_delta_shifts.pdf")

                    # Annual market share trajectories
                    trajectories_df = TemporalDeltaAnalysis().compute_annual_trajectories(
                        kdf, category_col="Keyword", year_col="Year", top_n=8
                    )
                    if trajectories_df is not None and not trajectories_df.empty:
                        trajectories_df = trajectories_df[trajectories_df["Year"] <= _LAST_COMPLETE_YEAR]
                        data_dir = os.path.join(self.output_dir, "data")
                        os.makedirs(data_dir, exist_ok=True)
                        trajectories_df.to_csv(
                            os.path.join(data_dir, "annual_trajectories.csv"), index=False
                        )
                        self.viz.plot_annual_share_trajectories(
                            trajectories_df,
                            category_col="Category",
                            year_col="Year",
                            share_col="Market_Share_Pct",
                            title_suffix="Key Focus Areas",
                            save_path=os.path.join(self.figures_dir, "annual_technique_trajectories.pdf"),
                        )
                        logger.info("Generated annual_technique_trajectories.pdf")
            except Exception as e:
                logger.warning(f"Could not generate temporal delta / trajectory figures: {e}")

        # LLM noise treatment paradigm taxonomy (Title/Abstract heuristics)
        try:
            self.viz.plot_llm_noise_paradigm(
                df_pd, save_path=os.path.join(self.figures_dir, "llm_noise_paradigm.pdf")
            )
            logger.info("Generated llm_noise_paradigm.pdf")
        except Exception as e:
            logger.warning(f"Could not generate LLM noise paradigm figure: {e}")

        # Methodology x application field matrix (Title/Abstract heuristics)
        try:
            self.viz.plot_method_application_matrix(
                df_pd, save_path=os.path.join(self.figures_dir, "method_application_matrix.pdf")
            )
            logger.info("Generated method_application_matrix.pdf")
        except Exception as e:
            logger.warning(f"Could not generate methodology x application matrix figure: {e}")

        # Multi-epoch methodology x application matrix
        try:
            titles = (
                df_pd["Title"].fillna("").astype(str).str.lower()
                if "Title" in df_pd.columns
                else pd.Series([""] * len(df_pd))
            )
            abstracts = (
                df_pd["Abstract"].fillna("").astype(str).str.lower()
                if "Abstract" in df_pd.columns
                else pd.Series([""] * len(df_pd))
            )
            text = titles + " " + abstracts

            methods = []
            apps = []
            for t in text:
                if any(w in t for w in ["ica", "wavelet", "artifact removal", "filtering", "suppression", "denois"]):
                    m = "ICA / Wavelet Denoising"
                elif any(w in t for w in ["deep learning", "cnn", "convolutional", "transformer", "neural network"]):
                    m = "Deep Learning (CNN/DL)"
                elif any(w in t for w in ["csp", "fbcsp", "ssvep", "spatial pattern", "evoked"]):
                    m = "Spatial Patterns (CSP/SSVEP)"
                elif any(w in t for w in ["stochastic", "resonance", "entropy", "variability"]):
                    m = "Stochastic Noise Dynamics"
                else:
                    m = "General Signal Processing"

                if any(w in t for w in ["epilep", "seiz"]):
                    a = "Epilepsy & Seizures"
                elif any(w in t for w in ["sleep", "apnea", "polysomn"]):
                    a = "Sleep Staging"
                elif any(w in t for w in ["workload", "fatigue", "drows", "vigilance", "mental load"]):
                    a = "Cognitive Workload"
                elif any(w in t for w in ["motor imagery", "mi-bci", "prosthet", "stroke", "rehab"]):
                    a = "Motor Imagery BCI"
                elif any(w in t for w in ["emotion", "affective", "valence", "arousal"]):
                    a = "Emotion Recognition"
                else:
                    a = "General Clinical & Bio"
                methods.append(m)
                apps.append(a)

            mapped_df = df_pd.copy()
            mapped_df["Method"] = methods
            mapped_df["Application"] = apps
            mapped_df = mapped_df[
                mapped_df["Year"].isna() | (mapped_df["Year"].astype(int) <= _LAST_COMPLETE_YEAR)
            ]
            if "Year" in mapped_df.columns:
                epoch_matrices = TemporalDeltaAnalysis().compute_multi_epoch_crosstab(
                    mapped_df, row_col="Method", col_col="Application", year_col="Year", n_bins=3
                )
                if epoch_matrices:
                    self.viz.plot_faceted_crosstab_heatmap(
                        epoch_matrices,
                        title_prefix="Methodology vs Application Evolution Across Eras",
                        save_path=os.path.join(self.figures_dir, "method_application_multi_epoch.pdf"),
                    )
                    logger.info("Generated method_application_multi_epoch.pdf")
        except Exception as e:
            logger.warning(f"Could not generate multi-epoch methodology x application matrix: {e}")

