---
id: 01a2ba9c-0612-7973-8345-ecb289d93704
key: local-regression-gcv
title: 以廣義交叉驗證選擇局部迴歸的頻寬
implementation:
  package: StatSwiftNonparametricRegression
  api: KernelRegression.generalizedCrossValidation
  source: Sources/StatSwiftNonparametricRegression/KernelRegression.swift
  test: Tests/StatSwiftNonparametricRegressionTests/GeneralizedCrossValidationTests.swift
  test_name: gcvMatrix
other_implementations:
- package: StatSwiftNonparametricRegression
  api: LocalLinearSmoother.generalizedCrossValidation
  source: Sources/StatSwiftNonparametricRegression/GeneralizedCrossValidation.swift
  test: Tests/StatSwiftNonparametricRegressionTests/GeneralizedCrossValidationTests.swift
  test_name: gcvMatrix
references:
- "Craven, P., & Wahba, G. (1979). Smoothing noisy data with spline functions: Estimating the correct degree of smoothing by the method of generalized cross-validation. Numerische Mathematik, 31, 377–403. https://doi.org/10.1007/BF01404567"
- "Golub, G. H., Heath, M., & Wahba, G. (1979). Generalized cross-validation as a method for choosing a good ridge parameter. Technometrics, 21(2), 215–223. https://doi.org/10.1080/00401706.1979.10489751"
- "Opsomer, J., Wang, Y., & Yang, Y. (2001). Nonparametric regression with correlated errors. Statistical Science, 16(2), 134–153. https://doi.org/10.1214/ss/1009213287"
formula_cards: []
---

# 以廣義交叉驗證選擇局部迴歸的頻寬

## 問題和適用條件

給定有限的成對觀察、一種核函數與一組候選頻寬，為[核迴歸](kernel-regression.md)或[局部線性迴歸](local-linear.md)選一個頻寬，並估計殘差變異。

這個準則假設 $y_i=m(x_i)+\varepsilon_i$，誤差的平均為零、變異數同為 $\sigma^2$，而且彼此不相關。**觀察值有正相關時，例如時間序列，GCV 會傾向選太小的頻寬**，因為相鄰誤差的共同起伏會被當成曲線的起伏。此時分數最小的候選可能幾乎沒有平滑，殘差變異也可能低估。這個入口不檢查相關，也不修正。

需要逐筆刪除的預測誤差時，用核迴歸或局部線性的留一驗證，見[核迴歸的留一交叉驗證](kernel-regression-cv.md)與[局部線性的留一交叉驗證](local-linear-cv.md)。

樣條與加成模型的平滑參數也可以用 GCV 選擇，見 StatSwiftAdditiveModels 的[選擇平滑參數](https://github.com/StatSwift/StatSwiftAdditiveModels/blob/main/docs/cards/gam-smoothing-selection.md)。

## 統計規則

固定頻寬規則後，完整樣本的配適值可寫成 $\hat y=H_hy$。第 $i$ 列是在 $x_i$ 估計時各筆反應的係數。令 $\mathrm{RSS}(h)=\sum_i(y_i-\hat y_i)^2$，則

$$
\mathrm{GCV}(h)=\frac{n\,\mathrm{RSS}(h)}{(n-\mathrm{tr}\,H_h)^2},
\qquad \hat\sigma^2(h)=\frac{\mathrm{RSS}(h)}{n-\mathrm{tr}\,H_h}.
$$

選擇分數最小的候選，同分取輸入較早者。$\hat\sigma^2$ 含有平滑偏誤造成的殘差，偏誤明顯時會高估 $\sigma^2$。

**頻寬**。每個候選都使用全部 $n$ 筆，不刪除任何觀察。`.nearest(k)` 與 `.fraction(f)` 的距離包含該位置自己的觀察，與在 $x_i$ 呼叫 `fit` 相同。留一驗證則從其他 $n-1$ 筆計算，所以同一個 `.nearest(k)` 在兩種準則下的半徑不同。鄰居數不能超過 $n$。

**內插**。$n-\mathrm{tr}\,H_h\le 10^{-6}n$ 時，曲線幾乎通過每一筆觀察，這個候選不參與選擇。分數與殘差變異是 `nil`，殘差平方和與跡照樣回報。

**無法估計**。有任何一點的頻寬為零，或局部線性在該點沒有兩個相異位置時，`failed` 是無法估計的筆數，其他輸出都是 `nil`，也不參與選擇。高斯權重小到 `Double` 無法表示時，視同沒有權重。

沒有合格的候選時，`best` 是 `nil`，不拋錯。候選是空集合或頻寬無效時拋出 `invalidBandwidth`，平方和或分數溢位時拋出 `numericalFailure`。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let x = [0.0, 1, 2, 3, 4, 5, 6, 7], y = [1.0, 2, 2, 4, 3, 5, 5, 7]
let m = try KernelRegression(x: x, y: y)
let search = try m.generalizedCrossValidation([.fixed(0.1), .fixed(0.8), .fixed(3)])
print(search.scores.map { $0.score == nil }) // [true, false, false]
if let best = search.best, let variance = best.residualVariance {
    let r = try m.fit(at: 3.5, bandwidth: best.bandwidth)
    print(r.estimate, (variance / r.effectiveCount).squareRoot())
}
```

第一個候選只剩每個位置自己的觀察，視為內插。最後一行的第二個數是 3.5 處的逐點標準誤。核迴歸的係數平方和是 $1/n_{\mathrm{eff}}$，所以在上述誤差假設下可用 $\sqrt{\hat\sigma^2/n_{\mathrm{eff}}}$。它不含平滑偏誤，也不含選擇頻寬的不確定性。局部線性的 `effectiveCount` 只來自核權重，不是係數平方和的倒數，不能這樣代入。

## 驗證依據

**手算與定義**。三筆資料的各項輸出與手算相同。另以三種核、五個頻寬與含重複橫座標的八筆資料，直接組出 $H_h$，逐項核對兩種平滑方法，容許差為 $10^{-12}\max(1,|r|)$，$r$ 是對照值。

**接近內插**。程式直接計算每筆的 $1-H_{ii}$ 與殘差，不以兩個相近的數相減。$n-\mathrm{tr}\,H$ 小到約 $6\times10^{-5}$ 時，殘差平方和、殘差變異與分數對 80 位十進位計算的相對差小於 $10^{-13}$。

**R 對照**。`Validation/gcv.R` 以 R 逐點求出完整的 $H_h$，核對 `mtcars` 32 筆與 `faithful` 272 筆，共兩種方法、三種核與六個頻寬。另以 R 的 `loess` 核對最近 24 筆的 tricube 局部線性。292 筆數值的差都不超過 $4\times10^{-15}\max(1,|r|)$，選出的候選也相同。這些是數值對照，不是形式化證明。

**邊界**。另測常數反應、一筆與兩筆資料、內插、部分與全部候選失敗、同分、溢位、列序與平移。

[核迴歸的實作](../../Sources/StatSwiftNonparametricRegression/KernelRegression.swift) · [局部線性的實作](../../Sources/StatSwiftNonparametricRegression/GeneralizedCrossValidation.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/GeneralizedCrossValidationTests.swift) · [R 對照](../../Validation/gcv.R)
