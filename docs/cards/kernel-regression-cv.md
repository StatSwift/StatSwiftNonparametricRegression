---
id: 01a2b626-59a5-7494-9743-3a6d45b82ab2
key: kernel-regression-cv
title: 核迴歸的留一交叉驗證
implementation:
  package: StatSwiftNonparametricRegression
  api: KernelRegression.crossValidation
  source: Sources/StatSwiftNonparametricRegression/KernelRegression.swift
  test: Tests/StatSwiftNonparametricRegressionTests/KernelRegressionTests.swift
  test_name: kernelLeaveOneOut
references:
- "Nadaraya–Watson 核估計與頻寬選擇。https://egarpor.github.io/NP-EAFIT/reg-kre.html"
formula_cards: []
---

# 核迴歸的留一交叉驗證

## 問題和適用條件

至少兩筆有限配對觀察，指定同一種核函數和非空的候選頻寬集合。比較逐筆刪除後預測該筆反應的誤差。此處以列為驗證單位。群聚、重複量測或有時間相依的資料可能需要分組或依時間切分。

## 統計規則

對每一筆 $i$，將它從訓練集移除，保留其他同位置觀察，依 $n-1$ 筆重新求頻寬與[核迴歸估計](kernel-regression.md)。候選分數為

$$
S(h)=\sum_{i=1}^n \big(y_i-\hat m_{-i,h}(x_i)\big)^2.
$$

選擇所有列都能預測且分數最小的候選。同分取輸入較早者。候選的鄰居數不能超過 $n-1$。零頻寬或空鄰域會列入失敗筆數，該候選分數為 `nil`。全部失敗時沒有最佳候選。單獨呼叫 `leaveOneOut` 遇到這些情形會拋錯。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let m = try KernelRegression(x: [2, 0, 0, 4], y: [3, 1, 5, 11])
let cv = try m.crossValidation([.fixed(1), .fixed(2)], kernel: .uniform)
print(cv.scores.map(\.failed)) // [2, 0]
if let best = cv.best { print(try m.leaveOneOut(best.bandwidth, kernel: .uniform)) }
```

## 驗證依據

上例頻寬 2 的四筆預測依序為 $17/3,4,2,3$。另以實際刪除資料列後重新建立模型，核對三種核及三種頻寬規則。R 與 Python 各自重算 mtcars 全部 32 筆留一預測，數值容許差為 $10^{-12}\max(1,|r|)$。另測同分、候選全部失敗與平方和溢位。

[實作](../../Sources/StatSwiftNonparametricRegression/KernelRegression.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/KernelRegressionTests.swift) · [獨立驗算](../../Validation/kernel-loess.R)
