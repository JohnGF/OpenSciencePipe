suppressPackageStartupMessages(library(bibliometrix))

args <- commandArgs(trailingOnly = TRUE)
mode <- args[3L]
analysis <- if (mode == "references") "co-citation" else "collaboration"
network <- if (mode == "references") "references" else "authors"
elapsed <- function() proc.time()[["elapsed"]]
start <- elapsed()
records <- read.delim(args[1L], stringsAsFactors = FALSE)
imported <- elapsed()
matrix <- biblioNetwork(
  records, analysis = analysis, network = network, n = NULL,
  sep = ";", short = FALSE, shortlabel = FALSE
)
constructed <- elapsed()
upper <- Matrix::summary(Matrix::triu(matrix, k = 1))
first <- rownames(matrix)[upper$i]
second <- colnames(matrix)[upper$j]
edges <- data.frame(
  source = pmin(first, second), target = pmax(first, second), weight = upper$x
)
edges <- edges[order(edges$source, edges$target), ]
write.table(edges, args[2L], quote = FALSE, row.names = FALSE, sep = ",")
finished <- elapsed()
cat(sprintf(
  '{"import_s":%.6f,"construct_s":%.6f,"export_s":%.6f,"version":"%s"}\n',
  imported - start, constructed - imported, finished - constructed,
  packageVersion("bibliometrix")
))
