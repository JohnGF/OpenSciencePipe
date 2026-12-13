# Run from this benchmark directory. The output is an anonymous RDS collection.
references <- read.delim("references.tsv", stringsAsFactors = FALSE)
# The two fixtures have different stable sort orders, so avoid joining fields
# by row position. Co-citation only uses the reference lists in this check.
M <- references
M$AU <- sprintf("FIXTURE AUTHOR %04d", seq_len(nrow(M)))
M$SR <- sprintf("SOURCE %04d", seq_len(nrow(M)))
M$TI <- M$SR
M$DI <- ""
M$UT <- M$SR
M$PY <- 2020
M$TC <- 0
M$SO <- "FIXTURE"
M$DT <- "ARTICLE"
M$J9 <- M$SO
M$JI <- M$SO
M$C1 <- ""
M$AU_CO <- ""
M$DE <- ""
M$ID <- ""
M$AB <- ""
class(M) <- c("bibliometrixDB", "data.frame")
rownames(M) <- M$SR
path <- commandArgs(trailingOnly = TRUE)[1L]
if (is.na(path)) stop("Provide the destination RDS path as the first argument")
saveRDS(M, path)
