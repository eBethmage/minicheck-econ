# Score examples/pairs.csv. Run from the minicheck-econ folder:  Rscript examples/example.R
source("r/minicheck_local.R")

pairs <- read.csv("examples/pairs.csv", fileEncoding = "UTF-8")
pairs$probability <- round(minicheck_score(pairs$claim, pairs$text), 3)
print(pairs[, c("probability", "expected", "claim")], right = FALSE)
