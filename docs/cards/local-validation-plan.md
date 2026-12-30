---
id: 01a2c43e-6d08-71f6-9df6-dad3b68c4258
key: local-validation-plan
title: 按組別及時間切分的局部迴歸交叉驗證
implementation:
  package: StatSwiftNonparametricRegression
  api: LocalValidationPlan.evaluate
  source: Sources/StatSwiftNonparametricRegression/LocalValidationPlan.swift
  test: Tests/StatSwiftNonparametricRegressionTests/LocalInferenceTests.swift
  test_name: groupedAndTimedValidation
references:
- "Opsomer, Wang & Yang (2001). Nonparametric regression with correlated errors. https://doi.org/10.1214/ss/1009213287"
formula_cards: []
---

# 按組別及時間切分的局部迴歸交叉驗證

## 問題和適用條件

新受試者預測採 `leaveOneGroupOut`，每次留下整組。補估時間序列內一段觀察採 `timeBlocks`，允許使用兩側資訊。預測未來採 `rollingOrigin`，訓練集只包含過去。空窗長度需依相依性與預測目標選定，無法保證誤差獨立。若資料另需標準化或插補，應在每一折的訓練資料內估計轉換參數。

## 統計規則

時間依相異時間點排序，提供的區塊長度、預測期及空窗以不同時間點的個數計算。同時刻的觀察放在一起。區塊驗證在兩側留空，滾動驗證在測試期前留空，訓練窗逐次擴張。最後一折可以較短。空訓練集或空測試集會拋出錯誤。

逐折重建[核迴歸](kernel-regression.md)或[局部直線](local-linear.md)，每折單獨決定鄰居與比例頻寬。以所有測試列的預測誤差平方和選擇候選，每列等權，樣本較多的組別因而占比更高。只要一筆無法預測，該候選就失去資格。同分取第一個。輸出的預測值沿用原始列序，未受測或失敗的列為 `nil`。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let t = [4.0, 0, 1, 1, 2, 3, 5]
let p = try LocalValidationPlan.rollingOrigin(times: t, initialTraining: 2, horizon: 2, gap: 1)
let search = try p.evaluate(x: t, y: [4, 1, 2, 3, 2, 4, 6], method: .localLinear,
                            bandwidths: [.fixed(2), .fixed(4)])
print(p.folds[0].training, p.folds[0].test, search.best as Any)
```

## 驗證依據

上述首折用時間 0、1，略過 2，預測 3、4。依原始列序，訓練索引為 1、2、3，測試索引為 0、5。另測未排序時間、重複時間、跨組隔離、兩側空窗、鄰居數過多、同分及無法形成切分。

以 `nestedCrossValidation` 進行雙層驗證時，內層計畫只處理外層訓練列，採該子集的局部索引。每一外折獨立選頻寬、重新配適，再預測外層保留列。只有所有指定的測試列均成功時才提供整體均方誤差。
