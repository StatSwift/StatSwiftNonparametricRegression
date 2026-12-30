---
id: 01a2c43e-6d08-7fb9-ae4a-8fda9f67d2c4
key: local-inference
title: 局部線性的等價權重與殘差自由度
implementation:
  package: StatSwiftNonparametricRegression
  api: LocalLinearSmoother.equivalentWeights
  source: Sources/StatSwiftNonparametricRegression/LocalInference.swift
  test: Tests/StatSwiftNonparametricRegressionTests/LocalInferenceTests.swift
  test_name: localEndpointCovariance
other_implementations:
- package: StatSwiftNonparametricRegression
  api: LocalSmoothingMethod.residualDiagnostics
  source: Sources/StatSwiftNonparametricRegression/LocalInference.swift
  test: Tests/StatSwiftNonparametricRegressionTests/LocalInferenceTests.swift
  test_name: localResidualFreedom
references:
- "Rice（2007），Mathematical Statistics and Data Analysis，第 3 版，第 14.7 節。"
formula_cards: []
---

# 局部線性的等價權重與殘差自由度

## 問題和適用條件

在固定設計、給定頻寬及核函數時，估計曲線水準和斜率的抽樣變異數。標準誤未涵蓋平滑偏誤或由反應值選頻寬的額外不確定性。局部線性允許負的等價權重，Kish 有效筆數不足以推出截距的標準誤。

## 統計規則

沿用[局部線性迴歸](local-linear.md)的記號。令 $u_i=(x_i-t)/h$、$w_i=K(u_i)$、$W=\sum w_i$、$c=\sum w_i u_i/W$、$D=\sum w_i(u_i-c)^2$。微分加權最小平方法的目標函數可得原尺度斜率係數 $b_i=w_i(u_i-c)/(Dh)$，截距係數 $a_i=w_i/W-chb_i$。排除某列後重算頻寬，該列輸出兩個零。令 $A$ 兩列分別為 $a^T,b^T$。若各列誤差彼此獨立且變異數為 $v_i$，共變異矩陣為 $A\,\mathrm{diag}(v_i)A^T$。

在訓練點逐一計算截距係數組成 $H$，局部常數時則用正規化後的核權重。殘差自由度為
$$
\delta_1=\|I-H\|_F^2=n-2\operatorname{tr}(H)+\|H\|_F^2.
$$
同方差且誤差不相關時，$E(\mathrm{RSS})=\|(I-H)m\|^2+\sigma^2\delta_1$，其中 $m$ 為真實平均向量。偏誤可忽略時以 $\mathrm{RSS}/\delta_1$ 估計噪音變異。當 $\delta_1\le n\epsilon$，估計為 `nil`。這個診斷與 [GCV](local-regression-gcv.md) 分別提供，保留原先 GCV 的分母。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let x = [0.0, 1, 2], y = [0.0, 1, 0]
let m = try LocalLinearSmoother(x: x, y: y)
let w = try m.equivalentWeights(at: 0, bandwidth: .fixed(2), kernel: .uniform)
let d = try LocalSmoothingMethod.localLinear.residualDiagnostics(
    x: x, y: y, bandwidth: .fixed(2), kernel: .uniform)
if let v = d.noiseVariance {
    let c = try w.covariance(noiseVariance: v)
    print(c.interceptStandardError, c.slopeStandardError, c.interceptSlopeCovariance)
}
```

## 驗證依據

取位置 0、1、2，均勻核在第一點納入全部觀察，截距係數為 $(5/6,1/3,-1/6)$，斜率係數為 $(-1/2,0,1/2)$。單位變異數下兩者的共變異數為 $-1/2$。另檢查排除列、重複位置、三種核的線性重建，以及兩點的非投影矩陣 $H$ 與完全內插。

若誤差相關，可傳入矩形因子 L，使 Ω = LLᵀ。用 `covariance(errorFactor:)` 算出 (AL)(AL)ᵀ，不須先建立 n × n 的 Ω。列順序須與觀察一致，若是估計的 Ω，結果為代入值。
