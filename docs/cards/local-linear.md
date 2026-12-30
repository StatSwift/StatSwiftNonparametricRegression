---
id: 01a2990b-44ea-7270-a674-e2fd3e881be7
key: local-linear
title: 局部線性迴歸與自適應頻寬
implementation:
  package: StatSwiftNonparametricRegression
  api: LocalLinearSmoother.fit
  source: Sources/StatSwiftNonparametricRegression/LocalLinearSmoother.swift
  test: Tests/StatSwiftNonparametricRegressionTests/LocalLinearTests.swift
  test_name: localFit
references:
- Rice（2007），Mathematical Statistics and Data Analysis，第 3 版，第 14.7 節，圖 14.25 至 14.27。ISBN 0-534-39942-8。
formula_cards: []
---

# 局部線性迴歸與自適應頻寬

## 問題和適用條件

在某個自變數位置附近，如何由不同距離的觀察估計局部水準與斜率？

只處理一個自變數。同時估計好幾個自變數的平滑效果時，用 StatSwiftAdditiveModels 的[廣義加成模型](https://github.com/StatSwift/StatSwiftAdditiveModels/blob/main/docs/cards/generalized-additive-model.md)。

## 統計規則

令 $u_i=(x_i-x_0)/h$。以核函數 $K(u_i)$ 為權重，最小化 $\sum_i K(u_i)(y_i-a-bu_i)^2$。截距 a 為局部估計值，原尺度的斜率為 b/h。可固定 h，或取訓練集中的第 k 小距離。

高斯、等權和 tricube 三種核對邊界的處理不同。同距離者使用同一權重。頻寬須為正，且有正權重的橫座標至少有兩個相異值。輸出的有效筆數是核權重的平方和所決定的 Kish 有效筆數。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let m = try LocalLinearSmoother(x:[0,1,1,2,4,5],y:[1,2,3,1,6,9])
let r = try m.fit(at:1.5,bandwidth:.fixed(2))
print(r.estimate,r.slope,r.effectiveCount)
```

## 驗證依據

以獨立加權最小平方重算截距約 2.51549622 和斜率約 1.24661062。另檢查平移、重複位置、固定頻寬邊界，以及完整直線可重建。

[實作](../../Sources/StatSwiftNonparametricRegression/LocalLinearSmoother.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/LocalLinearTests.swift) · [留一選頻寬](local-linear-cv.md) · [GCV 選頻寬](local-regression-gcv.md)
