---
id: 01a2b621-ba47-77b2-9b05-a042bedeb318
key: kernel-regression
title: Nadaraya–Watson 核迴歸
implementation:
  package: StatSwiftNonparametricRegression
  api: KernelRegression.fit
  source: Sources/StatSwiftNonparametricRegression/KernelRegression.swift
  test: Tests/StatSwiftNonparametricRegressionTests/KernelRegressionTests.swift
  test_name: kernelRegression
references:
- "Nadaraya, E. A. (1964). On estimating regression. Theory of Probability and Its Applications, 9(1), 141–142. https://doi.org/10.1137/1109020"
- "R stats，ksmooth 的頻寬慣例。https://stat.ethz.ch/R-manual/R-devel/library/stats/html/ksmooth.html"
formula_cards: []
---

# Nadaraya–Watson 核迴歸

## 問題和適用條件

給定一維、等長、非空且有限的成對觀察，在位置 $t$ 估計條件平均 $E[Y\mid X=t]$。每列是一筆觀察。同一位置可有不同反應值。缺值須先依分析目的處理。

## 統計規則

取 $u_i=(x_i-t)/h$、$w_i=K(u_i)$，局部常數估計為

$$
\hat m(t)=\frac{\sum_i w_i y_i}{\sum_i w_i},
\qquad n_{\mathrm{eff}}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
$$

高斯核採 $\exp(-u^2/2)$，$h$ 是標準差。均勻核包含 $|u|=1$，tricube 採 $\max(0,1-|u|^3)^3$，端點權重為零。以共同倍數縮放權重不改變平均或 Kish 有效筆數。另列計算中權重正值的觀察筆數。

可指定固定正頻寬、第 $k$ 小絕對距離，或以 $k=\lceil fn\rceil$ 決定鄰居數。比例 $0<f\le 1$。同距離各算一筆，頻寬決定後套用完整核函數。高斯核也使用距離大於頻寬的觀察。若指定排除一列，先移除該列再求頻寬。距離為零時回報 `zeroBandwidth`，完全沒有正權重時回報 `insufficientSpread`。只有一個橫座標仍可估計平均。端點偏差可能較大，需要估計斜率時可用[局部線性迴歸](local-linear.md)。需要逐點區間時，可用 [LOESS](loess.md) 或 StatSwiftAdditiveModels 的[懲罰三次迴歸樣條](https://github.com/StatSwift/StatSwiftAdditiveModels/blob/main/docs/cards/penalized-cubic-spline.md)。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let m = try KernelRegression(x: [0, 1, 2, 3], y: [0, 2, 4, 6])
let r = try m.fit(at: 0, bandwidth: .fixed(2), kernel: .uniform)
print(r.estimate, r.contributingCount, r.effectiveCount) // 2、3、3
```

## 驗證依據

上例取前三列的平均。以 R 的直接加權平均、均勻核的 `ksmooth` 及 Python 的獨立加總，逐點比較 mtcars 的預測、頻寬與有效筆數。數值容許差為 $10^{-12}\max(1,|r|)$，其中 $r$ 是對照值，計數必須相同。另測重複位置、空鄰域、高斯遠尾與極端尺度。

[實作](../../Sources/StatSwiftNonparametricRegression/KernelRegression.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/KernelRegressionTests.swift) · [驗算](../../Validation/validate-kernel.py) · [留一選頻寬](kernel-regression-cv.md) · [GCV 選頻寬](local-regression-gcv.md)
