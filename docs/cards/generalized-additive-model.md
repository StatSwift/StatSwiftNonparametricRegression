---
id: 01a2bc50-4a2d-7761-a162-f77429397015
key: generalized-additive-model
title: 廣義加成模型
implementation:
  package: StatSwiftNonparametricRegression
  api: GAMFit
  source: Sources/StatSwiftNonparametricRegression/GeneralizedAdditiveModel.swift
  test: Tests/StatSwiftNonparametricRegressionTests/GAMTests.swift
  test_name: gamFixed
references:
- "Wood, S. N. (2017). Generalized additive models: An introduction with R (2nd ed.). Chapman and Hall/CRC."
- "Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric generalized linear models. Journal of the Royal Statistical Society: Series B, 73(1), 3–36. https://doi.org/10.1111/j.1467-9868.2010.00749.x"
- "Marra, G., & Wood, S. N. (2012). Coverage properties of confidence intervals for generalized additive model components. Scandinavian Journal of Statistics, 39(1), 53–74."
formula_cards: []
---

# 廣義加成模型

## 問題和適用條件

反應的平均隨好幾個連續自變數平滑地變化，各自的形狀未知，效果相加。估計每個自變數的曲線，以及其他數值自變數的線性效果。

$$
g(\mu_i)=o_i+\alpha+\sum_l\gamma_l z_{il}+\sum_j f_j(x_{ij})
$$

$o_i$ 是已知的 offset。各筆反應在給定自變數後獨立。分配與連結固定成對：

| 分配 | 連結 | 權重 $w_i$ | 變異數 |
|---|---|---|---|
| `gaussian` | 恆等 | 先驗權重 | $\phi/w_i$ |
| `binomial` | logit | 試驗次數，反應是成功比例 | $\mu_i(1-\mu_i)/w_i$ |
| `poisson` | log | 先驗權重，通常為 1 | $\mu_i/w_i$ |

`binomial` 與 `poisson` 的尺度固定為 1，資料過度離散時標準誤會太小。模型沒有交互作用。兩個自變數高度相關時，各自的曲線不容易區分，這個入口不提供診斷。類別自變數要先轉成數值欄。不支援缺值與零權重。

## 統計規則

每個 $f_j$ 是[懲罰三次迴歸樣條](penalized-cubic-spline.md)。為了能和截距區分，$f_j$ 在觀察位置的總和為零，$\sum_i f_j(x_{ij})=0$，這裡不加權。

**估計**。令 $D(\beta)$ 為離差，`gaussian` 時是加權殘差平方和。係數最小化懲罰離差

$$
D(\beta)+\sum_j\lambda_j\int f_j''(x)^2\,dx .
$$

`gaussian` 直接求解。其他分配用迭代再加權最小平方，懲罰離差變大時把步長減半。每一步都對設計矩陣與懲罰合併後的矩陣做 QR 分解，不計算 $X^\top WX$。

**有效自由度**。令 $S_\lambda=\sum_j\lambda_jS_j$，$F=(X^\top WX+S_\lambda)^{-1}X^\top WX$，$W$ 是收斂時的權重。模型的有效自由度為 $\tau=\mathrm{tr}\,F$，各項的有效自由度是 $F$ 對應的對角元素和，通常介於 1 與節點數減 1。等於 1 時該項是直線。

**尺度**。`gaussian` 為 $\hat\phi=D/(n-\tau)$，其他分配為 1。

**標準誤與區間**。把懲罰看成 $\beta$ 的先驗，後驗的共變異數為

$$
V=\hat\phi\,(X^\top WX+S_\lambda)^{-1}.
$$

它包含平滑偏誤的平均影響，所以區間在整個自變數範圍的平均涵蓋率接近名目水準，個別位置可能偏高或偏低。`gaussian` 用自由度 $n-\tau$ 的 t 分位數，其他分配用常態分位數。反應平均的區間先在線性預測值的尺度計算，再轉換兩端。這些結果把 $\lambda$ 視為已知。單一平滑項的標準誤不含截距的不確定性，該項接近直線時，在平均位置附近會很窄。

**可辨識性**。設計矩陣的欄線性相依時拋出 `notIdentifiable`，例如同一個自變數放進兩個平滑項，或線性項是常數。係數個數不能超過觀察筆數。

$\lambda$ 的選法見[選擇平滑參數](gam-smoothing-selection.md)。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let hours = (0..<40).map { Double($0 % 10) }, dose = (0..<40).map { Double($0 * 7 % 40) / 4 }
let group = (0..<40).map { Double($0 % 2) }
let noise = [1.0, -1, 0, 2, -2, 0, 1]
var count = [Double]()
for i in 0..<40 {
    let mean = 3 + hours[i] * (9 - hours[i]) / 4 + dose[i] / 3
    count.append((mean + noise[i % 7]).rounded())
}
let m = try GAMFit(y: count, smooths: [GAMSmooth(hours, knots: .count(6)), GAMSmooth(dose, knots: .count(6))],
                   linear: [group], family: .poisson)
print(m.smooths.map(\.effectiveDegreesOfFreedom), m.linearCoefficients)
let point = GAMPoint(smooths: [4.5, 5], linear: [1])
print(try m.predict(at: point).mean, try m.confidenceInterval(at: point))
print(try m.effect(ofSmooth: 0, at: 4.5), try m.effectInterval(ofSmooth: 0, at: 4.5))
```

`effect` 是該項對線性預測值的貢獻，以觀察位置的平均為零。`poisson` 時取指數，就是相對於平均水準的倍數。預測點在資料範圍外時沿直線延伸，標準誤沒有反映外推的風險。

`binomial` 的反應是比例，權重是試驗次數。只有 0 與 1 的資料不必給權重。成功與失敗可以完全分開時，不懲罰的模型沒有有限解，會拋出 `notConverged`。

## 驗證依據

**R 對照**。`Validation/gam.R` 產生 120 筆模擬資料，有四個自變數、一個二元欄、先驗權重、不同的試驗次數與 offset。以 mgcv 1.9.1 的 `bs = "cr"` 配適三種分配，各有三組平滑參數，共九個模型。指定相同的 $\lambda$ 時，係數、標準誤、有效自由度、離差、尺度、四個點的線性預測值與各項的貢獻，差都在 $10^{-9}\max(1,|r|)$ 以內，$r$ 是對照值。其中一個點有兩個自變數在資料範圍外。

**定義**。另核對各平滑項的總和為零、各項相加等於線性預測值、區間端點的轉換，以及 $\lambda$ 的兩個極端。

**邊界**。另測不合法的輸入、節點太多、線性相依、完全分開、沒有殘差自由度與恰好落在模型上的資料。

跨軟體的吻合只表示兩邊計算相同的量，不是涵蓋率的驗證。

[實作](../../Sources/StatSwiftNonparametricRegression/GeneralizedAdditiveModel.swift) · [估計](../../Sources/StatSwiftNonparametricRegression/AdditiveModelCore.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/GAMTests.swift) · [R 對照](../../Validation/gam.R)
