# Rscript examples/plot_condition.R EXPORT_DIR DRUG DOSE_UM CELLOSAURUS_ID PLOT_PNG
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 5L)
root <- args[[1L]]
drug <- args[[2L]]
dose <- as.numeric(args[[3L]])
line <- args[[4L]]
index <- read.csv(file.path(root, "prediction_index.csv"), stringsAsFactors = FALSE)
row <- index[index$drug == drug & index$dose_um == dose & index$cell_line_id == line, ]
stopifnot(nrow(row) == 1L)
cols <- paste0(c("plate6_response", "plate14_response", "baseline_response",
                 "cwrl_response"), "__", line)
x <- arrow::read_parquet(file.path(root, row$file), col_select = cols)
png(args[[5L]], width = 1260L, height = 700L, res = 140L)
par(mfrow = c(1, 2))
for (i in 1:2) {
  observed <- x[[cols[[i]]]]
  predicted <- x[[cols[[4L]]]]
  limits <- range(observed, predicted, finite = TRUE)
  plot(observed, predicted, pch = 16, cex = .35, col = "#275a7535",
       xlim = limits, ylim = limits, xlab = "Observed response", ylab = "CWRL prediction",
       main = paste(drug, dose, "uM", line, c("Plate 6", "Plate 14")[[i]], sep = " / "))
  abline(0, 1, col = "#a55032")
}
invisible(dev.off())
