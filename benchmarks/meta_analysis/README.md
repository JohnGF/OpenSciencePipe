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

## Candidate extraction stress test

The 17 authored excerpts in [extraction_cases.json](extraction_cases.json) test the real abstract-text extractor on cases with known answers. They cover explicit standardized mean differences, primary outcomes preceded by competing estimates, alternate notation, and reports with no eligible standardized effect. Variance references are reported SE squared or, for the explicit symmetric 95% normal confidence interval, its half-width divided by the standard-normal 97.5th percentile and squared. A candidate is counted as a match only when it agrees within numerical tolerance. The pilot measures neither PDF parsing nor human extraction time.

```bash
uv run python benchmarks/meta_analysis/benchmark_extraction.py \
  --output /tmp/opensciencepipe-extraction-results.json
```

Among 13 excerpts with an eligible effect, seven candidate effects match, four are different, and two are missing. None of the 13 matched both the reference effect and the sampling variance. All four wrong point estimates selected a preceding estimate for a different outcome, follow-up, pilot, or cited study. Of four excerpts without an eligible effect, three led to abstention and one converted standalone classification accuracy to an effect proxy. The reviewed-effects workflow keeps suggestions separate from the final values supplied to the pooling engine.

These are deliberately selected synthetic cases. The counts measure behavior on this fixture and do not estimate accuracy on published studies or reviewer time saved. The [case-level results](extraction-results.json) retain the reference and candidate values so readers can reproduce and inspect the errors.
