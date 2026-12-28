---
id: 01a2bc50-4a2e-7e5b-ab2c-f798147b7dc1
key: gam-smoothing-selection
title: 選擇加成模型的平滑參數
implementation:
  package: StatSwiftNonparametricRegression
  api: GAMCriterion
  source: Sources/StatSwiftNonparametricRegression/AdditiveModelCore.swift
  test: Tests/StatSwiftNonparametricRegressionTests/GAMTests.swift
  test_name: gamAutomatic
references:
- "Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric generalized linear models. Journal of the Royal Statistical Society: Series B, 73(1), 3–36. https://doi.org/10.1111/j.1467-9868.2010.00749.x"
- "Wood, S. N. (2017). Generalized additive models: An introduction with R (2nd ed.). Chapman and Hall/CRC."
- "Craven, P., & Wahba, G. (1979). Smoothing noisy data with spline functions: Estimating the correct degree of smoothing by the method of generalized cross-validation. Numerische Mathematik, 31, 377–403. https://doi.org/10.1007/BF01404567"
formula_cards: []
---

# 選擇加成模型的平滑參數

## 問題和適用條件

為[廣義加成模型](generalized-additive-model.md)與[懲罰三次迴歸樣條](penalized-cubic-spline.md)的每個平滑項選一個 $\lambda_j\ge 0$。

兩種準則都假設誤差彼此獨立。資料有正相關時會傾向選太小的 $\lambda$。`predictionError` 在樣本小時變動較大，而且常有好幾個局部最小點，所以預設是 `restrictedLikelihood`。

## 統計規則

符號與[廣義加成模型](generalized-additive-model.md)相同。令 $D_p$ 為懲罰離差的最小值，$M$ 為不受懲罰的係數個數，即截距、線性項與每個平滑項的一次項。$|S_\lambda|_+$ 是非零特徵值的乘積。

**限制概似**。以 `.automatic(.restrictedLikelihood)` 指定。`gaussian` 將 $\phi$ 代入最大值 $D_p/(n-M)$，最小化負的對數限制概似

$$
\frac{n-M}{2}\left(\log\frac{2\pi D_p}{n-M}+1\right)
+\frac12\log|X^\top WX+S_\lambda|-\frac12\log|S_\lambda|_+-\frac12\sum_i\log w_i .
$$

`binomial` 與 `poisson` 的尺度為 1，用 Laplace 近似，$\ell_s$ 是飽和模型的對數概似：

$$
\frac{D_p}{2}-\ell_s+\frac12\log|X^\top WX+S_\lambda|-\frac12\log|S_\lambda|_+-\frac M2\log 2\pi .
$$

**預測誤差**。以 `.automatic(.predictionError)` 指定。`gaussian` 的 $\phi$ 未知，用廣義交叉驗證。其他分配的尺度已知，用不偏風險估計：

$$
\mathrm{GCV}=\frac{nD}{(n-\tau)^2},\qquad \mathrm{UBRE}=\frac Dn+\frac{2\tau}{n}-1 .
$$

$n-\tau\le10^{-6}n$ 的候選幾乎通過每一筆觀察，不參與選擇。

**搜尋**。變數是 $\log\lambda_j$，梯度由公式計算，包含權重隨 $\lambda$ 的改變。先在間隔 3 的格點上找起點。兩個平滑項時計算全部格點，三項以上時先把所有 $\lambda_j$ 一起平移，再逐一改變各項，直到沒有進步。每個起點都以 BFGS 求解，取準則值最小者。這能避開多數較差的局部最小點，**不保證找到全域最小**。`score` 是選定處的準則值。

梯度的絕對值小於 $10^{-7}+10^{-10}n$ 時停止。配適值幾乎是 0 或 1 時，捨入誤差可能使梯度到不了這個門檻，此時準則值不再下降且梯度小於 $10^{-5}+10^{-10}n$ 也算收斂。

**搜尋範圍**。$\lambda_j$ 停在範圍邊界時，`atSearchLimit` 為真。停在上限表示該項是直線，再大結果也不變。停在下限表示幾乎沒有懲罰，要檢查資料。`binomial` 的成功與失敗幾乎可以分開時，準則可能選到很小的 $\lambda$，曲線會很陡，此時不要解讀標準誤。

不同節點的模型，以及線性項不同的模型，不能用限制概似比較。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let x = (0..<30).map { Double($0) / 3 }
let y = x.enumerated().map { i, v in v * (10 - v) / 5 + [0.6, -0.4, 0.1, -0.7, 0.5][i % 5] }
for c in GAMCriterion.allCases {
    let m = try GAMFit(y: y, smooths: [GAMSmooth(x)], smoothing: .automatic(c))
    print(c, m.score as Any, m.smooths[0].smoothingParameter, m.effectiveDegreesOfFreedom)
}
let fixed = try GAMFit(y: y, smooths: [GAMSmooth(x)], smoothing: .fixed([1]))
print(fixed.effectiveDegreesOfFreedom, fixed.score as Any)
```

最後一行的 `score` 是 `nil`，因為沒有使用準則。兩種準則的值不能互相比較。

搜尋沒有收斂時拋出 `smoothingNotConverged`，每個起點都無法配適時拋出 `notConverged`，反應恰好落在模型上時拋出 `exactFit`。`.fixed` 的個數不對或有負數時拋出 `invalidSmoothingParameters`。

## 驗證依據

**R 對照**。三種分配與兩種準則共六個四變數模型，和 mgcv 1.9.1 的 `method = "REML"` 與 `"GCV.Cp"` 比較。準則值的差在 $10^{-9}\max(1,|r|)$ 以內，$r$ 是對照值。有效自由度大於 1 的項，$\log\lambda$ 的差小於 $10^{-5}$。其餘輸出的差在 $3\times10^{-6}\max(1,|r|)$ 以內，這個大小來自兩邊搜尋的停止條件。

**局部最小點**。上面的 `poisson` 資料用 UBRE 時，mgcv 從預設起點停在 0.3251，換起點後得到 0.2896，和本套件相同。`Validation/gam.R` 因此從兩個起點各求一次，取較小者。

**觀察很少**。19 筆與 14 筆的兩組資料以 REML 核對準則值、有效自由度與配適值。前者的準則在起點附近是凹的，後者有較差的局部最小點。

這些是數值對照，不是形式化證明，也不表示某一種準則在其他資料上較好。

[實作](../../Sources/StatSwiftNonparametricRegression/AdditiveModelCore.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/GAMTests.swift) · [R 對照](../../Validation/gam.R)
