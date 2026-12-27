# 在套件根目錄執行 Rscript --vanilla Validation/kernel-loess.R <輸出目錄>
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
out <- args[1]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
options(digits = 17)
d <- datasets::mtcars
x <- d$wt
y <- d$mpg
at <- (30:110) / 20
stopifnot(length(x) == 32, length(at) == 81)
write.csv(data.frame(x, y), file.path(out, "input.csv"), row.names = FALSE)

# 依觀察筆數取第 k 個距離，保留同距離的每一筆。
estimate <- function(t, x, y, kind, width) {
  a <- abs(x - t)
  h <- switch(width, fixed = 0.75, nearest = sort(a)[12L],
              fraction = sort(a)[ceiling(0.75 * length(x))])
  stopifnot(h > 0)
  u <- a / h
  w <- switch(kind, gaussian = dnorm(u), uniform = as.numeric(u <= 1),
              tricube = pmax(0, 1 - u^3)^3)
  stopifnot(sum(w) > 0)
  c(estimate = weighted.mean(y, w), bandwidth = h,
    contributing = sum(w > 0), effective = sum(w)^2 / sum(w^2))
}
result <- list()
loo <- list()
for (kernel in c("gaussian", "uniform", "tricube")) {
  for (width in c("fixed", "nearest", "fraction")) {
    key <- paste(kernel, width, sep = "-")
    pred <- t(vapply(at, estimate, numeric(4), x, y, kernel, width))
    result[[key]] <- data.frame(kernel, width, at, pred)
    held <- vapply(seq_along(x), function(i) {
      estimate(x[i], x[-i], y[-i], kernel, width)["estimate"]
    }, numeric(1))
    loo[[key]] <- data.frame(kernel, width, row = seq_along(x), prediction = held)
  }
}
# R 的 box 核以四分位距定義頻寬，給 2h 才對應半徑 h。
box <- ksmooth(x, y, kernel = "box", bandwidth = 1.5, x.points = at)
stopifnot(max(abs(box$y - result[["uniform-fixed"]]$estimate)) < 1e-12)
write.csv(do.call(rbind, result), file.path(out, "kernel.csv"), row.names = FALSE)
write.csv(do.call(rbind, loo), file.path(out, "loo.csv"), row.names = FALSE)

# span 0.75 時，32 筆資料的 LOESS 和最近 24 筆的 tricube 局部線性具有相同半徑。
predictCurve <- function(degree, family) {
  fit <- loess(mpg ~ wt, data = d, span = 0.75, degree = degree, family = family,
               control = loess.control(surface = "direct", statistics = "exact", iterations = 4))
  unname(predict(fit, newdata = data.frame(wt = at)))
}
curve <- data.frame(at, kernel = result[["tricube-fraction"]]$estimate,
                    linear = predictCurve(1, "gaussian"), quadratic = predictCurve(2, "gaussian"),
                    robust = predictCurve(1, "symmetric"))
write.csv(curve, file.path(out, "curves.csv"), row.names = FALSE)
print(curve[seq(1, 81, by = 10), ])
