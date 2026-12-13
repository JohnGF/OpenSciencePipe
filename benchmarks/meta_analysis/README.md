# Meta-analysis agreement with metafor

This benchmark checks whether OpenSciencePipe reproduces `metafor` estimates when both tools receive the same study-level effects and sampling variances. It uses inverse-variance fixed-effect pooling and DerSimonian–Laird random-effects pooling with normal intervals. It exercises the numerical synthesis engine; it does not evaluate search, screening, extraction, study eligibility, risk of bias, or clinical interpretation.

| Fixture | Studies | Outcome |
|---|---:|---|
| BCG, log risk ratio | 13 | All compared metrics agree |
| Writing-to-learn interventions | 48 | All compared metrics agree |
| Synthetic zero heterogeneity | 4 | All compared metrics agree |
| Synthetic high-precision probe | 4 | All compared metrics agree, with the supplied variance preserved |

The BCG and writing-to-learn fixtures come from the R package datasets `dat.bcg` and `dat.bangertdrowns2004`. R computes study log risk ratios and sampling variances for the BCG example using `escalc(measure = "RR")`. The two tools receive the same resulting rows. This comparison uses a modern reanalysis and does not claim that the source publications used all of the reported estimators.

Each case compares the number of studies, pooled estimates, standard errors, confidence limits, Cochran's Q, I², and τ². The relative tolerance is 1e-8, with absolute tolerance 1e-10 for non-interval metrics and 1e-5 for interval limits. The latter accommodates OpenSciencePipe's rounded 1.96 multiplier. The high-precision probe supplies a positive variance of 0.00001. The previous implementation replaced it with 0.0001 and disagreed with metafor on nine metrics. The engine now preserves positive sampling variances. Agreement is limited to the tested inputs.

## Reproduce

From the repository root, with the regular OpenSciencePipe Python dependencies and R `metafor` installed:

```bash
uv run python benchmarks/meta_analysis/run.py --rscript /path/to/Rscript \
  --output /tmp/opensciencepipe-metafor-results.json
```

The runner writes a JSON report, including input hashes and both estimates. It exits unsuccessfully if any fixture disagrees or if OpenSciencePipe changes a supplied variance. The checked-in report was reproduced with `metafor` 5.0-1.

Sources: [metafor documentation and datasets](https://cran.r-project.org/web/packages/metafor/refman/metafor.html), [Viechtbauer (2010)](https://www.jstatsoft.org/article/view/v036i03).
