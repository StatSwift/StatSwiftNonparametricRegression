# 在套件根目錄執行 Rscript --vanilla Validation/gam.R <輸出檔>，需 R 與 mgcv。
# 以 mgcv 產生 Tests/StatSwiftNonparametricRegressionTests/GAMReference.swift 的資料與參考值。
# 收斂條件調到 1e-12 左右，參考值才不會停在 mgcv 預設的 1e-7。
suppressPackageStartupMessages(library(mgcv))
options(digits = 17, warn = 1)
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else stdout()

num <- function(v) paste0("[", paste(vapply(v, function(a) format(a, digits = 17), ""), collapse = ","), "]")
fold <- function(s) gsub("(.{1,108}),", "\\1,\n            ", s)

# 模擬的 GAM 資料，四個自變數，第四個沒有作用。函數與 mgcv 的 gamSim(1) 相同，數值四捨五入到四位小數。
set.seed(20261228)
n <- 120
x <- matrix(round(runif(4 * n), 4), n)
f <- 2 * sin(pi * x[, 1]) + exp(2 * x[, 2]) +
  0.2 * x[, 3]^11 * (10 * (1 - x[, 3]))^6 + 10 * (10 * x[, 3])^3 * (1 - x[, 3])^10
group <- rep(0:1, length.out = n)
normal <- round(f + 1.5 * group + rnorm(n, sd = 2), 4)
trials <- rep(c(1, 3, 5, 8), length.out = n)
success <- rbinom(n, trials, plogis((f - 6) / 3))
exposure <- round(runif(n, 0.5, 2), 2)
counts <- rpois(n, exposure * exp(f / 7))
prior <- rep(c(1, 2, 0.5), length.out = n)
sim <- data.frame(x0 = x[, 1], x1 = x[, 2], x2 = x[, 3], x3 = x[, 4], group, normal, trials, success, exposure, counts, prior)
at <- rbind(c(0.1, 0.2, 0.3, 0.4), c(0.5, 0.5, 0.5, 0.5), c(0.93, 0.07, 0.61, 0.88), c(1.2, -0.1, 0.15, 0.5))
new <- data.frame(x0 = at[, 1], x1 = at[, 2], x2 = at[, 3], x3 = at[, 4], group = c(0, 1, 1, 0), exposure = c(1, 1.5, 1, 0.7))

four <- "s(x0, bs = 'cr', k = 8) + s(x1, bs = 'cr', k = 8) + s(x2, bs = 'cr', k = 12) + s(x3, bs = 'cr', k = 8)"
tight <- gam.control(epsilon = 1e-12, maxit = 500, mgcv.tol = 1e-13, newton = list(conv.tol = 1e-12, maxNstep = 5, maxSstep = 2, maxHalf = 30, use.svd = FALSE))

report <- function(name, fit, newdata, linear = 0) {
  p <- predict(fit, newdata, se.fit = TRUE)
  terms <- predict(fit, newdata, type = "terms", se.fit = TRUE)
  smooth <- seq_along(fit$smooth) + linear
  # mgcv 會縮放懲罰矩陣，除以 S.scale 才是原始單位的 λ。
  scales <- vapply(fit$smooth, function(s) s$S.scale, 0)
  part <- c(
    sprintf('name:"%s"', name),
    paste0("lambda:", num((if (length(fit$sp)) fit$sp else fit$full.sp) / scales)),
    paste0("termEDF:", num(vapply(fit$smooth, function(s) sum(fit$edf[s$first.para:s$last.para]), 0))),
    paste0("summary:", num(c(sum(fit$edf), fit$deviance, fit$sig2, fit$gcv.ubre))),
    paste0("parametric:", num(coef(fit)[seq_len(1 + linear)])),
    paste0("parametricError:", num(sqrt(diag(fit$Vp))[seq_len(1 + linear)])),
    paste0("linearPredictor:", num(p$fit)), paste0("standardError:", num(p$se.fit)),
    paste0("effect:", num(terms$fit[, smooth])), paste0("effectError:", num(terms$se.fit[, smooth])),
    paste0("fitted:", num(fitted(fit)[c(1, 7, 50, n)])))
  paste0("    GAMReference(", paste(vapply(part, fold, ""), collapse = ",\n        "), ")")
}

fits <- list()
for (method in c("REML", "GCV.Cp")) {
  run <- function(name, formula, ...) {
    outer <- c("outer", "newton")
    # 預測誤差準則可能有好幾個局部最小點，從不同的起點各求一次，取準則值最小的。
    starts <- list(NULL, list(sp = c(1, 1e4, 1e-2, 1e4), scale = 1))
    tried <- parallel::mclapply(starts, mc.cores = 2, function(s) gam(as.formula(formula), data = sim, method = method, optimizer = outer, control = tight, in.out = s, ...))
    fit <- tried[[which.min(vapply(tried, function(f) f$gcv.ubre, 0))]]
    fits[[paste(name, if (method == "REML") "restrictedLikelihood" else "predictionError")]] <<- fit
  }
  run("gaussian", paste("normal ~ group +", four), weights = prior)
  run("binomial", paste("success / trials ~", four), family = binomial, weights = trials)
  run("poisson", paste("counts ~ group + offset(log(exposure)) +", four), family = poisson)
}
fixed <- lapply(list("gaussian" = 1, "binomial" = 2, "poisson" = 3), function(i) {
  base <- fits[[i]]
  sp <- c(0.5, 20, 0.003, 1e4)
  arguments <- list(formula(base), data = sim, family = family(base), sp = sp, method = "REML", control = tight)
  if (i == 1) arguments$weights <- sim$prior
  if (i == 2) arguments$weights <- sim$trials
  do.call(gam, arguments)
})
names(fixed) <- paste(names(fixed), "fixed")

body <- vapply(names(c(fits, fixed)), function(k) {
  fit <- c(fits, fixed)[[k]]
  report(k, fit, new, linear = as.integer(!grepl("binomial", k)))
}, "")

# 單一自變數。cars 有重複的 x。
splineFits <- lapply(c("REML", "GCV.Cp"), function(method) {
  fit <- gam(dist ~ s(speed, bs = "cr", k = 10), data = cars, method = method, optimizer = c("outer", "newton"), control = tight)
  list(name = if (method == "REML") "restrictedLikelihood" else "predictionError",
       lambda = fit$sp / fit$smooth[[1]]$S.scale, edf = sum(fit$edf), variance = fit$sig2,
       fitted = unname(fitted(fit)), at = unname(predict(fit, data.frame(speed = c(3, 10.5, 21, 27)))))
})
# 平滑樣條用 Reinsch 的形式直接解 (W+λQR⁻¹Qᵀ)g=Wȳ，再以自然三次樣條內插，不經過 mgcv。
smoothing <- lapply(c(10, 700), function(l) {
  w <- rep(c(1, 2), 25)
  t <- sort(unique(cars$speed)); m <- length(t); h <- diff(t)
  N <- outer(cars$speed, t, "==") * 1
  Q <- matrix(0, m, m - 2); R <- matrix(0, m - 2, m - 2)
  for (j in seq_len(m - 2)) {
    Q[j + 0:2, j] <- c(1 / h[j], -1 / h[j] - 1 / h[j + 1], 1 / h[j + 1])
    R[j, j] <- (h[j] + h[j + 1]) / 3
    if (j > 1) R[j - 1, j] <- R[j, j - 1] <- h[j] / 6
  }
  A <- crossprod(N, w * N) + l * Q %*% solve(R, t(Q))
  g <- drop(solve(A, crossprod(N, w * cars$dist)))
  value <- drop(N %*% g)
  edf <- sum(diag(solve(A, crossprod(N, w * N))))
  # smooth.spline 把 x 換到 [0,1]、把權重除以平均。它的懲罰積分用 .3330 代替 1/3，所以只比到 1e-3。
  other <- smooth.spline(cars$speed, cars$dist, w = w, all.knots = TRUE, lambda = l / diff(range(t))^3 / mean(w))
  stopifnot(max(abs(predict(other, cars$speed)$y / value - 1)) < 1e-3, abs(other$df - edf) < 1e-3)
  list(name = "smoothing", lambda = l, edf = edf, variance = sum(w * (cars$dist - value)^2) / (50 - edf),
       fitted = value, at = splinefun(t, g, method = "natural")(c(3, 10.5, 21, 27)))
})
splines <- vapply(c(splineFits, smoothing), function(r) paste0(
  "    SplineReference(name:\"", r$name, "\",lambda:", format(r$lambda, digits = 17), ",\n        summary:", num(c(r$edf, r$variance)),
  ",\n        fitted:", fold(num(r$fitted)), ",\n        at:", num(r$at), ")"), "")

natural <- lm(dist ~ splines::ns(speed, knots = c(10, 15, 20), Boundary.knots = c(4, 25)), data = cars)

# 觀察很少時，準則在起點附近可能是凹的，或有好幾個局部最小點。
small <- list(
  list(family = poisson(), k = 6, x = list(c(4, 7:20, 22:25)), linear = rep(0:1, length.out = 19),
       y = c(2, 13, 16, 10, 26, 22, 21, 35, 46, 33, 36, 41, 64, 50, 51, 66, 54, 93, 85)),
  list(family = gaussian(), k = 5, linear = numeric(),
       y = c(0.51, 0.349, -0.922, 0.833, -0.601, -0.079, 1.091, -0.239, 0.79, -1.792, 1.426, -0.227, 2.476, 1.03),
       x = list(
         c(0.253, 0.252, 0.291, 0.754, 0.054, 0.442, 0.534, 0.193, 0.102, 0.354, 0.64, 0.14, 0.753, 0.805),
         c(2.035, -0.699, -0.042, 0.284, 2.11, -1.226, 0.658, -0.217, -2.689, 0.305, -0.248, 1.557, -2.477, -0.73))))
smalls <- vapply(small, function(d) {
  data <- data.frame(y = d$y); terms <- character()
  if (length(d$linear)) { data$z <- d$linear; terms <- "z" }
  for (j in seq_along(d$x)) { data[[paste0("x", j)]] <- d$x[[j]]; terms <- c(terms, sprintf("s(x%d, bs = 'cr', k = %d)", j, d$k)) }
  fit <- gam(as.formula(paste("y ~", paste(terms, collapse = " + "))), family = d$family, data = data,
             method = "REML", optimizer = c("outer", "newton"), control = tight)
  paste0("    SmallReference(poisson:", tolower(d$family$family == "poisson"), ",knots:", d$k, ",\n        y:", num(d$y),
         ",\n        x:[", paste(vapply(d$x, num, ""), collapse = ",\n           "), "],\n        linear:",
         if (length(d$linear)) paste0("[", num(d$linear), "]") else "[]",
         ",\n        summary:", num(c(fit$gcv.ubre, sum(fit$edf))), ",\n        fitted:", num(fitted(fit)), ")")
}, "")

columns <- paste0("    static let ", names(sim), ":[Double]=", vapply(sim, function(v) fold(num(v)), ""))
writeLines(c(
  paste0("// 由 Validation/gam.R 產生，", R.version.string, "，mgcv ", packageVersion("mgcv"), "。"),
  "// 自變數與反應是模擬資料，四捨五入到四位小數。", "",
  "enum GAMData {", columns, "}", "",
  "struct GAMReference: Sendable {", "    let name:String",
  "    /// 懲罰採原始單位的 λ、各平滑項的有效自由度。", "    let lambda,termEDF:[Double]",
  "    /// 總有效自由度、離差、尺度、準則值。", "    let summary:[Double]",
  "    let parametric,parametricError:[Double]",
  "    /// 四個預測點的線性預測值與標準誤。", "    let linearPredictor,standardError:[Double]",
  "    /// 四個平滑項在四個預測點的貢獻，依平滑項排列。", "    let effect,effectError:[Double]",
  "    /// 第 1、7、50、120 筆的反應平均。", "    let fitted:[Double]", "}", "",
  "let gamReferences:[GAMReference]=[", paste(body, collapse = ",\n"), "]", "",
  "/// R 內建的 cars。", "enum CarsData {",
  paste0("    static let speed:[Double]=", fold(num(cars$speed))), paste0("    static let dist:[Double]=", fold(num(cars$dist))), "}", "",
  "struct SplineReference: Sendable {", "    let name:String", "    let lambda:Double",
  "    /// 有效自由度與誤差變異。", "    let summary:[Double]", "    let fitted:[Double]",
  "    /// 在 3、10.5、21、27 的估計，頭尾在資料範圍外。", "    let at:[Double]", "}", "",
  "let splineReferences:[SplineReference]=[", paste(splines, collapse = ",\n"), "]", "",
  "/// 觀察很少的資料，以 REML 選平滑參數。", "struct SmallReference: Sendable {", "    let poisson:Bool", "    let knots:Int",
  "    let y:[Double]", "    let x,linear:[[Double]]", "    /// 準則值與總有效自由度。", "    let summary:[Double]", "    let fitted:[Double]", "}", "",
  "let smallReferences:[SmallReference]=[", paste(smalls, collapse = ",\n"), "]", "",
  "/// 不懲罰的自然樣條（splines::ns）：殘差平方和，在 4、12、25、30 的預測。",
  paste0("let naturalSplineReference:[Double]=", num(c(deviance(natural), suppressWarnings(predict(natural, data.frame(speed = c(4, 12, 25, 30)))))))), out)
