import os
import re
import sys
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def export_method_application_table(output_dir: str = "pipeline_results", force: bool = False):
    """Generates annex_method_application_matrix.tex containing Methodology vs Application Field Cross-Tabulation."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    fpath = os.path.join(tables_dir, "annex_method_application_matrix.tex")
    top_fpath = os.path.join(output_dir, "annex_method_application_matrix.tex")

    if not force and os.path.exists(fpath) and os.path.getsize(fpath) > 100:
        return

    pub_csv = os.path.join(output_dir, "data", "publication_dataset.csv")
    if not os.path.exists(pub_csv):
        pub_csv = os.path.join(output_dir, "publication_dataset.csv")
    if not os.path.exists(pub_csv):
        logger.warning(f"Could not find publication dataset in {output_dir}; returning empty.")
        return

    if os.path.exists(pub_csv):
        try:
            df = pd.read_csv(pub_csv)
            tex = []
            tex.append(r"\subsection{Methodology \texorpdfstring{$\times$}{x} Application Field Bipartite Mapping}")
            tex.append(r"\begin{table}[htbp]")
            tex.append(r"\caption{Methodology vs Application Field Cross-Tabulation}")
            tex.append(r"\label{tab:method_application}")
            tex.append(r"\scriptsize")
            tex.append(r"\setlength{\tabcolsep}{4pt}")
            tex.append(r"\begin{tabular}{p{0.30\linewidth} p{0.30\linewidth} r r}")
            tex.append(r"\toprule")
            tex.append(r"\textbf{Methodology / Technique} & \textbf{Application Field} & \textbf{Papers} & \textbf{Share (\%)} \\")
            tex.append(r"\midrule")

            titles = df["Title"].fillna("").astype(str).str.lower() if "Title" in df.columns else pd.Series([""]*len(df))
            abstracts = df["Abstract"].fillna("").astype(str).str.lower() if "Abstract" in df.columns else pd.Series([""]*len(df))
            text = titles + " " + abstracts

            re_deep = re.compile(r"\bdeep learning\b|\bcnn\b|\bconvolutional\b|\btransformer\w*|\bconformer\b|\bautoencoder\w*|\blatent representation|\bneural network\w*")
            re_spat = re.compile(r"\bcommon spatial\b|\bcsp\b|\bfbcsp\b|\briemannian\b|\bspatial filter")
            re_aper = re.compile(r"\baperiodic\b|1/f|\bspecparam\b|\bfooof\b|\birasa\b|\bstochastic resonance\b|\bpink noise\b|\bscale-free\b")
            re_bss = re.compile(r"\bica\b|\bindependent component\b|\bblind source\b|\bartifact removal\b|\bartifact correction\b|\bwavelet\w*|\bdenois\w*|\bfiltering\b|\bsuppression\b")

            re_rehab = re.compile(r"\bstroke\b|hemipares|neurorehab|motor recovery|upper[\s\-]limb|\bgait\b|exoskelet|orthos|\bfes\b|wheelchair|prosthes|prosthet|assistive robot")
            re_mi = re.compile(r"motor imagery|\bmi-bci\b|sensorimotor rhythm|mu rhythm|\berd/ers\b|\berd\b|\bers\b|movement intent|imagined movement|hand movement")
            re_ep = re.compile(r"\bssvep\b|\bp300\b|speller|steady[\s\-]state visual|evoked potential|visual evoked|event[\s\-]related potential|\boddball\b")
            re_aff = re.compile(r"\bemotion\b|affective|mental workload|\bworkload\b|\bfatigue\b|drowsiness|vigilance|cognitive load")
            re_nf = re.compile(r"neurofeedback|brain[\s\-]state|neuromodulation|closed[\s\-]loop|cognitive training|alpha training")

            methods = []
            apps = []
            for t in text:
                if re_deep.search(t):
                    m = "Deep Latent Decoding"
                elif re_spat.search(t):
                    m = "Spatial & Riemannian Filtering"
                elif re_aper.search(t):
                    m = "Aperiodic & Spectral Parameterization"
                elif re_bss.search(t):
                    m = "Linear BSS & Explicit Filtering"
                else:
                    m = "General Signal Processing"

                if re_rehab.search(t):
                    a = "Neurorehab & Assistive Robotics"
                elif re_mi.search(t):
                    a = "Motor Imagery & SMR"
                elif re_ep.search(t):
                    a = "Evoked Potentials (SSVEP / P300)"
                elif re_aff.search(t):
                    a = "Passive & Affective BCI"
                elif re_nf.search(t):
                    a = "Neurofeedback & Closed-Loop"
                else:
                    a = "General BCI & Neural Decoding"

                methods.append(m)
                apps.append(a)

            ct = pd.crosstab(pd.Series(methods, name="Methodology"), pd.Series(apps, name="Application Field"))
            unstacked = ct.unstack().reset_index(name="Count").sort_values("Count", ascending=False)
            total = unstacked["Count"].sum() if unstacked["Count"].sum() > 0 else 1

            for _, r in unstacked.head(15).iterrows():
                m_name = str(r["Methodology"]).replace("_", "\\_").replace("&", "\\&")
                a_name = str(r["Application Field"]).replace("_", "\\_").replace("&", "\\&")
                cnt = int(r["Count"])
                pct = (cnt / total) * 100.0
                tex.append(f"{m_name} & {a_name} & {cnt:,} & {pct:.1f}\\% \\\\")
            tex.append("\\bottomrule")
            tex.append("\\end{tabular}")
            tex.append("\\end{table}")
            with open(fpath, "w", encoding="utf-8") as f:
                f.write("\n".join(tex))
            with open(top_fpath, "w", encoding="utf-8") as f:
                f.write("\n".join(tex))
            logger.info(f"Generated {fpath} successfully!")
            return
        except Exception as e:
            logger.warning(f"Could not generate annex_method_application_matrix.tex: {e}")

    with open(fpath, "w", encoding="utf-8") as f:
        f.write("% Method-Application Annex\n\\subsection{Methodology vs Application}\n\\label{tab:method_application}\n")

if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "pipeline_results"
    export_method_application_table(out_dir, force=True)
