---
id: 01a2bc50-4a2b-725f-ac9c-21a2c041fca1
key: penalized-cubic-spline
title: 懲罰三次迴歸樣條與平滑樣條
implementation:
  package: StatSwiftNonparametricRegression
  api: PenalizedSplineFit
  source: Sources/StatSwiftNonparametricRegression/PenalizedSpline.swift
  test: Tests/StatSwiftNonparametricRegressionTests/PenalizedSplineTests.swift
  test_name: penalizedSpline
references:
- "Green, P. J., & Silverman, B. W. (1994). Nonparametric regression and generalized linear models: A roughness penalty approach. Chapman and Hall."
- "Wood, S. N. (2017). Generalized additive models: An introduction with R (2nd ed.). Chapman and Hall/CRC."
formula_cards: []
---

# 懲罰三次迴歸樣條與平滑樣條

## 問題和適用條件

以一條平滑曲線描述連續自變數 $x$ 和反應 $y$ 的關係，由資料決定曲線要多平滑。

模型是 $y_i=f(x_i)+\varepsilon_i$，誤差獨立，平均為零，變異數為 $\sigma^2/w_i$，權重 $w_i>0$ 已知。標準誤與區間另假設誤差接近常態。觀察值有正相關時，例如時間序列，曲線容易太曲折，這個入口不檢查相關。

$x$ 至少要有三個相異位置。反應是比例或計數，或有好幾個自變數時，用[廣義加成模型](generalized-additive-model.md)。

## 統計規則

曲線是自然三次樣條，最小化

$$
\sum_i w_i\,(y_i-f(x_i))^2+\lambda\int f''(x)^2\,dx .
$$

$\lambda=0$ 時是不懲罰的自然樣條，$\lambda$ 很大時是加權的直線迴歸。

**節點**。`.count(k)` 把 $k$ 個節點放在相異位置的等距分位數，含最小值與最大值，預設 $k=10$。`.at` 自行指定。`.everyPosition` 以每個相異位置為節點，所得的 $f$ 是所有二階可微函數中的最小解，也就是平滑樣條。節點數只設定曲線最多能多曲折，實際的平滑程度由 $\lambda$ 決定。

**基底與懲罰**。係數是節點上的函數值 $\beta_j=f(t_j)$。令 $h_j=t_{j+1}-t_j$。二階導數在兩端為零，在內部節點為 $B^{-1}D\beta$，其中 $D$ 每列是 $1/h_j,\,-1/h_j-1/h_{j+1},\,1/h_{j+1}$，$B$ 是對角為 $(h_j+h_{j+1})/3$、相鄰為 $h_{j+1}/6$ 的三對角矩陣。因此

$$
\int f''(x)^2\,dx=\beta^\top S\beta,\qquad S=D^\top B^{-1}D .
$$

這是積分的精確值。最外側節點以外，$f$ 沿切線延伸。

**平滑參數**。$\lambda$ 用 $x$ 原本的單位。$x$ 乘以 $c$ 時，相同的曲線對應 $c^3\lambda$。預設以限制概似選擇，另可用 GCV 或自行指定，見[選擇平滑參數](gam-smoothing-selection.md)。

**有效自由度與變異**。配適值可寫成 $\hat y=Hy$，有效自由度為 $\mathrm{tr}\,H$，含截距。誤差變異估計為

$$
\hat\sigma^2=\frac{\sum_i w_i\,(y_i-\hat y_i)^2}{n-\mathrm{tr}\,H}.
$$

**標準誤與區間**。採用貝氏共變異數 $\hat\sigma^2(X^\top WX+\lambda S)^{-1}$，以自由度 $n-\mathrm{tr}\,H$ 的 t 分位數計算逐點區間。理由與限制見[廣義加成模型](generalized-additive-model.md)。它把 $\lambda$ 視為已知，也不是整條曲線的同時信賴帶。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let x = [4.0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25]
let y = [2.0, 13, 16, 10, 26, 22, 21, 35, 46, 33, 36, 41, 64, 50, 51, 66, 54, 93, 85]
let m = try PenalizedSplineFit(x: x, y: y, knots: .count(8))
print(m.smoothingParameter, m.effectiveDegreesOfFreedom)
let p = try m.predict(at: 21)
print(p.mean, p.standardError as Any, try m.confidenceInterval(at: 21))

let s = try PenalizedSplineFit(x: x, y: y, knots: .everyPosition, smoothing: .fixed([50]))
print(s.effectiveDegreesOfFreedom)
```

有效自由度接近 2 表示曲線接近直線。`model` 是相同的模型，可以取得截距、置中的曲線與選擇準則的值。

相異位置少於節點數時拋出 `tooFewPositions`，此時可以減少節點或改用 `.everyPosition`。反應恰好在一條直線上時，沒有誤差可以決定 $\lambda$，自動選擇會拋出 `exactFit`。沒有殘差自由度時仍可預測，標準誤為 `nil`。

## 驗證依據

**R 對照**。資料是 `cars` 的 50 筆車速與煞車距離，有重複的車速。`Validation/gam.R` 以 mgcv 的 `bs = "cr"` 產生參考值。指定相同的 $\lambda$ 時，配適值、有效自由度、誤差變異以及四個位置的估計（兩個在資料範圍外），差都在 $10^{-11}\max(1,|r|)$ 以內，$r$ 是對照值。自動選擇 $\lambda$ 時差在 $10^{-6}\max(1,|r|)$ 以內。mgcv 會縮放懲罰矩陣，它的 `sp` 除以 `S.scale` 才等於這裡的 $\lambda$。

**平滑樣條**。`.everyPosition` 另和 Reinsch 公式的直接解比較，含不等權重，差在 $10^{-11}\max(1,|r|)$ 以內。R 的 `smooth.spline` 只比到相對差 $10^{-3}$，因為它計算懲罰積分時以 0.3330 代替 1/3。

**極端情形**。$\lambda=0$ 等於 R 的 `splines::ns` 迴歸，$\lambda$ 很大時等於 `lm`。另測節點以外的直線延伸，以及 $x$ 換單位、$y$ 平移與觀察順序。

這些是數值對照，不是形式化證明。

[實作](../../Sources/StatSwiftNonparametricRegression/PenalizedSpline.swift) · [基底](../../Sources/StatSwiftNonparametricRegression/CubicSplineBasis.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/PenalizedSplineTests.swift) · [R 對照](../../Validation/gam.R)
