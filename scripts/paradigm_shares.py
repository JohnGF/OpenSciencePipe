"""Paradigm shares on the BCI-neurorehab subset (branch eeg-bci-neurorehab).

Implements the manuscript's 3-paradigm taxonomy as ORDERED regex rules
with word boundaries on acronyms (first hit wins — precedence documented
because broad P1 terms like 'filtering'/'denois' shadow DL papers;
see exporter method_application_exporter.py for the same effect).
"""
import re
import pandas as pd

SRC = "outputs/paper3_clean/data/publication_dataset_bci_neurorehab.csv"

P1 = [r"\bica\b", r"\bwavelet\w*", r"\bartifact removal\b", r"\bfiltering\b",
      r"\bsuppression\b", r"\bdenois\w*", r"\bblind source separation\b",
      r"\bbss\b", r"\biclabel\b"]
P2 = [r"\bdeep learning\b", r"\bcnn\b", r"\bconvolutional\b", r"\btransformer\w*",
      r"\bneural network\w*", r"\beegnet\b", r"\bdeepconvnet\b", r"\bgan\b",
      r"\bdiffusion\b", r"\bend-to-end\b", r"\blatent\b"]
P3 = [r"\baperiodic\b", r"1/f", r"\bspecparam\b", r"\bfooof\b", r"\birasa\b",
      r"\bscale-free\b", r"\bexcitation\b", r"\be/i balance\b", r"\bpink noise\b"]

P1_RE = re.compile("|".join(P1))
P2_RE = re.compile("|".join(P2))
P3_RE = re.compile("|".join(P3))


def paradigm(text: str) -> str:
    if P1_RE.search(text):
        return "P1_explicit_filtering"
    if P2_RE.search(text):
        return "P2_latent_decoding"
    if P3_RE.search(text):
        return "P3_noise_as_information"
    return "unclassified_general"


def main() -> None:
    df = pd.read_csv(SRC, usecols=["Title", "Abstract"])
    text = (df["Title"].fillna("") + " " + df["Abstract"].fillna("")).str.lower()
    labels = text.map(paradigm)
    n = len(labels)
    print(f"n={n} (exclusive, first-hit)")
    for k, c in labels.value_counts().items():
        print(f"{k}: {c} ({c / n:.1%})")
    print("any-mention (same term lists, no precedence):")
    for name, rx in [("P1", P1_RE), ("P2", P2_RE), ("P3", P3_RE)]:
        m = text.str.contains(rx, regex=True)
        print(f"{name}: {m.sum()} ({m.mean():.2%})")


if __name__ == "__main__":
    main()
