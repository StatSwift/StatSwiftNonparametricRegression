---
id: 01a2990b-44eb-7282-ab8c-fe32742363fe
key: local-linear-cv
title: 逐筆刪除的局部迴歸頻寬選擇
implementation:
  package: StatSwiftNonparametricRegression
  api: LocalLinearSmoother.crossValidation
  source: Sources/StatSwiftNonparametricRegression/CrossValidation.swift
  test: Tests/StatSwiftNonparametricRegressionTests/LocalLinearTests.swift
  test_name: leaveOneOut
references:
- Rice（2007），Mathematical Statistics and Data Analysis，第 3 版，第 14.7 節，第 590 頁，圖 14.28。ISBN 0-534-39942-8。
formula_cards: []
---

# 逐筆刪除的局部迴歸頻寬選擇

## 問題和適用條件

如何用相同一批驗證點比較多個局部線性平滑頻寬，並保留無法預測的情況？

## 統計規則

每次移除一筆，依剩下 n−1 筆決定半徑。固定這個半徑時，以全資料配適值和自身權重 H 得留一預測 $(\hat y_i-H_{ii}y_i)/(1-H_{ii})$。高槓桿時直接刪除後重算。以所有留一預測的誤差平方和排序。

候選中任一點沒有足夠的局部資料時，保留失敗筆數，該候選不參加排名。對時間序列而言，逐點刪除的誤差不能視為未來時段的預測誤差。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let m = try LocalLinearSmoother(x:[0,1,1,2,4,5],y:[1,2,3,1,6,9])
let c = try m.crossValidation([.fraction(0.5),.fraction(0.8),.fraction(1)])
print(c.bestIndex as Any,c.best?.sumSquaredError as Any)
```

## 驗證依據

以六筆重複橫座標的小樣本，逐一移除每一列重新建模。另核對 1,740 筆車道資料的候選比例。0.28 對應誤差平方和 0.41981625，與印本圖示不同。

[實作](../../Sources/StatSwiftNonparametricRegression/CrossValidation.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/LocalLinearTests.swift)
