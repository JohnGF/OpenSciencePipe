import os
import json
import logging
import asyncio
import subprocess
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any

from src.core.fulltext.retriever import PDFRetriever
from src.core.fulltext.parser import PDFParser
from src.core.extraction import VariableExtractor
from src.core.meta_analysis import EffectSizeSynthesizer
from src.core.viz import Visualization
from src.core.exporters.meta_exporter import export_meta_tables

logger = logging.getLogger(__name__)

EFFECT_LABELS = {
    "smd": "Standardized mean difference",
    "mean_difference": "Mean difference",
    "log_rr": "Log risk ratio",
    "log_or": "Log odds ratio",
    "fisher_z": "Fisher's z",
}

class MetaAnalysisOrchestrator:
    """
    Dedicated Orchestrator for Quantitative Systematic Review & Meta-Analysis.
    Executes only the stages required for quantitative synthesis:
    1. Candidate filtering & Async PDF retrieval
    2. Section and table parsing
    3. Multi-domain quantitative extraction & effect size standardization
    4. Fixed/Random effects synthesis & heterogeneity diagnostics
    5. PRISMA, Forest, and Funnel visual generation
    6. PRISMA Meta-Analysis LaTeX compilation
    """

    def __init__(self, output_dir: str = "pipeline_results_meta", profiler=None):
        self.output_dir = output_dir
        self.profiler = profiler
        self.figures_dir = os.path.join(self.output_dir, "figures")
        self.tables_dir = os.path.join(self.output_dir, "tables")
        self.data_dir = os.path.join(self.output_dir, "data")
        self.viz = Visualization()

        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

    def run(self, df: pd.DataFrame, *, review_only: bool = False) -> Dict[str, Any]:
        print("\n========================================================")
        print(">>> [META-ANALYSIS PIPELINE] Starting Quantitative Synthesis")
        print("========================================================")

        # Stage 1: Filter Candidates & Parallel Async PDF Retrieval
        if self.profiler: self.profiler.start("1. Candidate Filter & PDF Retrieval")
        print("\n>>> [META STAGE 1] Retrieving Open-Access Full-Text PDFs asynchronously...")
        retriever = PDFRetriever(cache_dir=os.path.join(self.data_dir, "fulltext_cache"))
        df_with_pdfs = retriever.retrieve_pdfs(df)
        if self.profiler: self.profiler.stop("1. Candidate Filter & PDF Retrieval")

        # Stage 2: PDF Parsing
        if self.profiler: self.profiler.start("2. PDF Section Parsing")
        print("\n>>> [META STAGE 2] Parsing Canonical Sections (Methods, Results, Abstracts)...")
        parser = PDFParser()
        df_parsed = parser.parse_dataframe(df_with_pdfs)
        if self.profiler: self.profiler.stop("2. PDF Section Parsing")

        # Stage 3: Multi-Domain Variable Extraction
        if self.profiler: self.profiler.start("3. Multi-Domain Variable Extraction")
        print("\n>>> [META STAGE 3] Extracting Empirical Estimates & Standardizing Effect Sizes...")
        extractor = VariableExtractor()
        df_extracted = extractor.extract_dataframe(df_parsed)
        extracted_csv = os.path.join(self.output_dir, "extracted_study_data.csv")
        df_extracted.to_csv(extracted_csv, index=False)
        print(f">>> Extracted study dataset saved to: {extracted_csv}")
        if self.profiler: self.profiler.stop("3. Multi-Domain Variable Extraction")

        if review_only:
            candidates = df_extracted.reindex(columns=[
                "Title", "DOI", "Year", "local_pdf_path", "pdf_retrieval_status",
                "meta_standardized_effect_d", "meta_effect_variance",
            ]).rename(columns={
                "meta_standardized_effect_d": "candidate_smd",
                "meta_effect_variance": "candidate_variance",
            })
            candidates.insert(0, "study_id", [f"Study {i}" for i in range(1, len(candidates) + 1)])
            for field in ("effect", "variance", "effect_measure", "source_location"):
                candidates[field] = ""
            review_path = os.path.join(self.output_dir, "meta_effects_for_review.csv")
            candidates.to_csv(review_path, index=False)
            print(f">>> Candidate effects saved for review: {review_path}")
            return {"review_sheet": review_path, "candidate_records": len(candidates)}

        meta_res = self._synthesize(df_extracted)

        prisma_file = os.path.join(self.output_dir, "prisma_metrics.json")
        if os.path.exists(prisma_file):
            with open(prisma_file, "r") as f:
                prisma_data = json.load(f)
            self.viz.plot_prisma_flowchart(prisma_data, save_path=os.path.join(self.figures_dir, "prisma_flowchart.pdf"))

        # Stage 6: LaTeX PRISMA Compilation
        if self.profiler: self.profiler.start("6. LaTeX PRISMA Compilation")
        print("\n>>> [META STAGE 6] Exporting PRISMA LaTeX tables and compiling manuscript...")
        export_meta_tables(self.output_dir, force=True)

        from src.core.latex_exporter import LaTeXExporter
        exporter = LaTeXExporter(self.output_dir)
        exporter.copy_cls_template()
        exporter.export_meta_analysis_scaffold(title="Quantitative Systematic Review \\& Meta-Analysis")

        meta_onecol_tex = os.path.join(self.output_dir, "meta_paper_scaffold_onecolumn.tex")
        if os.path.exists(meta_onecol_tex):
            try:
                subprocess.run(["pdflatex", "-interaction=nonstopmode", "meta_paper_scaffold_onecolumn.tex"], cwd=self.output_dir, check=False)
                subprocess.run(["pdflatex", "-interaction=nonstopmode", "meta_paper_scaffold_onecolumn.tex"], cwd=self.output_dir, check=False)
                meta_pdf = os.path.join(self.output_dir, "meta_paper_scaffold_onecolumn.pdf")
                if os.path.exists(meta_pdf):
                    print(f">>> [SUCCESS] PRISMA Meta-Analysis PDF generated: {meta_pdf}")
            except Exception as e:
                logger.warning(f"Could not compile meta_paper_scaffold: {e}")
        if self.profiler: self.profiler.stop("6. LaTeX PRISMA Compilation")

        print(f"\n>>> [COMPLETE] Quantitative Meta-Analysis completed in {self.output_dir}")
        return meta_res

    def run_reviewed_effects(self, path: str) -> Dict[str, Any]:
        """Pool one reviewed estimate per study, on a shared zero-null effect scale."""
        studies = pd.read_csv(path, dtype={"study_id": "string", "effect_measure": "string"})
        required = {"study_id", "effect", "variance", "effect_measure"}
        missing = required - set(studies)
        if missing:
            raise ValueError(f"Effect sheet is missing columns: {', '.join(sorted(missing))}")
        ids = studies["study_id"].fillna("").str.strip()
        if len(studies) < 2 or ids.eq("").any() or ids.duplicated().any():
            raise ValueError("Provide at least two rows with distinct, non-empty study IDs")
        measures = studies["effect_measure"].fillna("").str.strip().str.lower().unique()
        if len(measures) != 1 or measures[0] not in EFFECT_LABELS:
            raise ValueError(f"Use one effect measure throughout: {', '.join(EFFECT_LABELS)}")
        effects = pd.to_numeric(studies["effect"], errors="coerce")
        variances = pd.to_numeric(studies["variance"], errors="coerce")
        if not np.isfinite(effects).all() or not (np.isfinite(variances) & (variances > 0)).all():
            raise ValueError("Each study needs a finite effect and a finite positive sampling variance")
        studies = studies.assign(study_id=ids, effect=effects, variance=variances, effect_measure=measures[0])
        return self._synthesize(studies, effect_measure=measures[0])

    def _synthesize(self, studies: pd.DataFrame, *, effect_measure: Optional[str] = None) -> Dict[str, Any]:
        if self.profiler: self.profiler.start("4. Statistical Synthesis Engine")
        print("\n>>> [META STAGE 4] Running DerSimonian-Laird Random Effects Meta-Analysis...")
        synthesizer = EffectSizeSynthesizer()
        label = "Standardized Effect Size (d)"
        if effect_measure is None:
            meta_res, df_analyzed = synthesizer.run_meta_analysis(studies)
        else:
            meta_res, df_analyzed = synthesizer.run_meta_analysis(studies, effect_col="effect", var_col="variance")
            meta_res["effect_measure"] = effect_measure
            meta_res["input_mode"] = "reviewed_effects"
            label = EFFECT_LABELS[effect_measure]

        payload = json.dumps(meta_res, indent=4, allow_nan=effect_measure is None)
        if effect_measure is not None:
            df_analyzed.to_csv(os.path.join(self.data_dir, "meta_analysis_study_inputs.csv"), index=False)

        results_json = os.path.join(self.output_dir, "meta_analysis_results.json")
        with open(results_json, "w") as f:
            f.write(payload)
        print(f">>> Statistical results saved to: {results_json}")
        if self.profiler: self.profiler.stop("4. Statistical Synthesis Engine")

        if self.profiler: self.profiler.start("5. Meta-Analytic Visuals")
        print("\n>>> [META STAGE 5] Generating Publication-Quality Forest & Funnel Plots...")
        if not df_analyzed.empty and len(df_analyzed) >= 2:
            self.viz.plot_forest(df_analyzed, meta_res, save_path=os.path.join(self.figures_dir, "forest_plot.pdf"), effect_label=label)
            self.viz.plot_funnel(df_analyzed, effect_col="d_i", save_path=os.path.join(self.figures_dir, "funnel_plot.pdf"), effect_label=label)
            print(">>> Generated Forest Plot & Funnel Plot.")
        else:
            print(">>> [NOTE] Forest plot skipped (fewer than 2 quantitative studies with standardizable effects).")

        if self.profiler: self.profiler.stop("5. Meta-Analytic Visuals")
        return meta_res
