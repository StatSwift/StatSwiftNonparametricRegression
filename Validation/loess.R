# 產生 LOESS 測試的參考值。實際套件執行時不需要 R。以 R 4.3.3 的 stats::loess 執行：
#   Rscript Validation/loess.R
# surface="direct" 逐點求解，statistics="exact" 由完整平滑矩陣計算 delta。
options(warn=2)
show <- function(name, v) cat(name, ": [", paste(sprintf("%.17g", v), collapse=","), "]\n", sep="")

reference <- function(label, x, y, at, span, degree, weights=rep(1, length(x)), iterations=1) {
  d <- data.frame(x=x, y=y, w=weights)
  family <- if (iterations > 1) "symmetric" else "gaussian"
  control <- loess.control(surface="direct", statistics="exact", iterations=max(iterations, 1))
  m <- loess(y~x, d, weights=w, span=span, degree=degree, family=family, control=control)
  p <- predict(m, data.frame(x=at), se=TRUE)
  cat("\n#", label, "\n")
  show("fitted", m$fitted)
  show("summary (trace, enp, delta1, delta2, s, df)",
       c(m$trace.hat, m$enp, m$one.delta, m$two.delta, m$s, p$df))
  # 同時有先驗與穩健權重時，predict(se=TRUE) 的估計值漏掉先驗權重，因此取 se=FALSE 的估計值。
  show("estimate", predict(m, data.frame(x=at)))
  if (iterations > 1 && any(weights != 1)) show("estimate of predict(se=TRUE)", p$fit)
  show("standard error", p$se.fit)
  if (iterations > 1) show("robustness", m$robust)
  # 逐點信賴區間只用於 gaussian。自由度 p$df 是 one.delta^2/two.delta。
  if (iterations == 1) for (level in c(0.95, 0.999)) {
    t <- qt((1-level)/2, p$df, lower.tail=FALSE)
    show(paste("lower", level), p$fit-t*p$se.fit)
    show(paste("upper", level), p$fit+t*p$se.fit)
  }
  invisible(m)
}
points <- c(3, 4, 10.5, 15, 25, 27)
reference("cars, quadratic, span 0.75", cars$speed, cars$dist, points, 0.75, 2)
reference("cars, linear, span 0.5", cars$speed, cars$dist, points, 0.5, 1)
wide <- reference("cars, quadratic, span 1.5", cars$speed, cars$dist, points, 1.5, 2)
reference("cars, quadratic, span 0.75, symmetric 4", cars$speed, cars$dist, points, 0.75, 2, iterations=4)

# 人工資料：未排序、有並列的 x、兩個離群值，先驗權重不等。
x <- c(5, 0, 1, 1, 2, 3.5, 3.5, 3.5, 4, 6, 7, 7, 8, 9.5, 10, 11, 12, 12, 13, 14)
y <- c(4.1, 1.2, 1.9, 1.4, 2.8, 3.1, 3.9, 30, 3.6, 4.4, 3.7, 4.6, 3.2, 2.9, -20, 2.2, 1.1, 1.8, .7, .9)
w <- c(1, 2, .5, 1, 3, 1, 2, 1, .25, 1, 1.5, 1, 4, 1, 1, 2, 1, .5, 1, 3)
at <- c(-1, 0, 3.5, 6.2, 10, 15)
reference("outliers, linear, span 0.6, weights", x, y, at, 0.6, 1, w)
reference("outliers, quadratic, span 0.7, symmetric 4", x, y, at, 0.7, 2, iterations=4)
both <- reference("outliers, linear, span 0.6, weights, symmetric 4", x, y, at, 0.6, 1, w, 4)

# 核對 R 的實作規則：span>1 時半徑乘以 sqrt(span)，不是說明文件所寫的 span^(1/p)=span。
direct <- function(t, x, y, prior, q, stretch, degree) {
  h <- sort(abs(x-t))[q]*stretch
  k <- prior*pmax(0, 1-(abs(x-t)/h)^3)^3
  unname(coef(lm(y~poly(x-t, degree, raw=TRUE), weights=k, subset=k>0))[1])
}
cat("\n# span 1.5: R, sqrt(span), span\n")
show("fit", c(predict(wide, data.frame(x=15)),
              sapply(c(sqrt(1.5), 1.5), function(s) direct(15, cars$speed, cars$dist, rep(1, 50), 50, s, 2))))
cat("\n# weights and robustness: predict(se=FALSE), prior*robust, predict(se=TRUE), robust\n")
show("fit", c(predict(both, data.frame(x=3.5)), direct(3.5, x, y, w*both$robust, 12, 1, 1),
              predict(both, data.frame(x=3.5), se=TRUE)$fit, direct(3.5, x, y, both$robust, 12, 1, 1)))

# psi' 的平均為負：lowesp 仍以負倍數產生虛擬值，R 照樣輸出 s。StatSwift 不輸出標準誤。
x <- 0:8; y <- c(-.5, .9, -.4, -4.5, .5, 2.3, -.2, -.8, -1.4)
m <- loess(y~x, span=0.7, degree=1, family="symmetric",
           control=loess.control(surface="direct", statistics="exact", iterations=2))
c6 <- 6*median(abs(m$residuals))
cat("\n# mean psi', s of R, df\n")
show("value", c(mean((1-5*(m$residuals/c6)^2)*sqrt(m$robust)), m$s, m$one.delta^2/m$two.delta))
show("fitted", m$fitted)
