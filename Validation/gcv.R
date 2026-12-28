# 在套件根目錄執行 Rscript --vanilla Validation/gcv.R [輸出目錄]，需 Swift 和 R。
# 以 R 逐點組出完整的平滑矩陣，核對兩種平滑方法的 GCV。另以 loess 的配適值與 trace.hat 核對。
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else tempfile("gcv")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
out <- normalizePath(out)
options(digits = 17, warn = 2)

run <- function(command, ...) {
  output <- system2(command, shQuote(c(...)), stdout = TRUE)
  stopifnot(is.null(attr(output, "status")))
  output
}
invisible(run("swift", "build", "-c", "release", "-j", "2"))
build <- tail(run("swift", "build", "-c", "release", "--show-bin-path"), 1)
objects <- Sys.glob(file.path(build, "StatSwift*.o"))
if (!length(objects)) objects <- Sys.glob(file.path(build, "StatSwift*.build", "*.swift.o"))
exe <- file.path(out, "gcv")
invisible(run("swiftc", "-O", "-I", build, "-I", file.path(build, "Modules"), "Validation/GCV.swift", objects, "-o", exe))

widths <- list(function(d) 0.75, function(d) 1.25, function(d) sort(d)[24], function(d) sort(d)[30],
               function(d) sort(d)[ceiling(0.8 * length(d))], max)
kernels <- list(gaussian = dnorm, uniform = function(u) as.numeric(abs(u) <= 1),
                tricube = function(u) pmax(0, 1 - abs(u)^3)^3)

# 局部線性的一列是加權最小平方截距對每筆反應的係數，以 QR 求解。
smoother <- function(x, kernel, width, linear) {
  t(vapply(x, function(t) {
    d <- abs(x - t)
    w <- kernel(d / width(d))
    if (!linear) return(w / sum(w))
    qr.coef(qr(sqrt(w) * cbind(1, x - t)), diag(sqrt(w)))[1, ]
  }, numeric(length(x))))
}

checks <- NULL
check <- function(label, actual, expected) {
  e <- data.frame(label, item = names(expected), actual, expected, error = abs(actual - expected))
  checks <<- rbind(checks, e)
}
data <- list(mtcars = data.frame(x = mtcars$wt, y = mtcars$mpg),
             faithful = data.frame(x = faithful$eruptions, y = faithful$waiting))
for (set in names(data)) {
  d <- data[[set]]
  n <- nrow(d)
  input <- file.path(out, paste0(set, ".csv"))
  write.csv(d, input, row.names = FALSE)
  swift <- read.table(text = run(exe, input), col.names = c("method", "kernel", "index", "score", "rss", "trace", "variance", "best"))
  stopifnot(nrow(swift) == 2 * length(kernels) * length(widths))
  for (method in c("constant", "linear")) for (kernel in names(kernels)) {
    expected <- t(vapply(widths, function(width) {
      H <- smoother(d$x, kernels[[kernel]], width, method == "linear")
      rss <- sum((d$y - H %*% d$y)^2)
      df <- n - sum(diag(H))
      c(score = n * rss / df^2, rss = rss, trace = sum(diag(H)), variance = rss / df)
    }, numeric(4)))
    s <- swift[swift$method == method & swift$kernel == kernel, ]
    stopifnot(s$index == seq_along(widths), s$best == which.min(expected[, "score"]))
    for (j in seq_along(widths)) {
      check(paste(set, method, kernel, j), unlist(s[j, colnames(expected)]), expected[j, ])
    }
  }
  # 最近 24 筆的 tricube 局部線性就是 span = 24/n 的一次 loess。
  m <- loess(y ~ x, d, span = 24 / n, degree = 1,
             control = loess.control(surface = "direct", statistics = "exact"))
  s <- swift[swift$method == "linear" & swift$kernel == "tricube" & swift$index == 3, ]
  check(paste(set, "loess"), c(s$rss, s$trace), c(rss = sum(residuals(m)^2), trace = m$trace.hat))
}
checks$relative <- checks$error / pmax(1, abs(checks$expected))
write.csv(checks, file.path(out, "checks.csv"), row.names = FALSE)
worst <- checks[which.max(checks$relative), ]
cat(sprintf("核對 %d 筆，最大絕對差 %.3g，最大 |差|/max(1, |r|) %.3g（%s %s）\n",
            nrow(checks), max(checks$error), worst$relative, worst$label, worst$item))
stopifnot(checks$relative <= 1e-12)
