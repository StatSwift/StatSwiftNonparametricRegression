---
id: 01a2ac22-6d8e-7bf3-b4a7-e6ca221f0eab
key: loess
title: LOESS 局部多項式迴歸
implementation:
  package: StatSwiftNonparametricRegression
  api: LoessFit
  source: Sources/StatSwiftNonparametricRegression/Loess.swift
  test: Tests/StatSwiftNonparametricRegressionTests/LoessTests.swift
  test_name: loessReference
references:
- Cleveland（1979），Robust Locally Weighted Regression and Smoothing Scatterplots，Journal of the American Statistical Association 74，829–836。
- Cleveland 與 Devlin（1988），Locally Weighted Regression，An Approach to Regression Analysis by Local Fitting，Journal of the American Statistical Association 83，596–610。
- R 4.3.3 的 stats::loess，原始碼 loess.R、loessc.c 與 loessf.f，https://github.com/wch/r-source/tree/tags/R-4-3-3/src/library/stats/src
formula_cards: []
---

# LOESS 局部多項式迴歸

## 問題和適用條件

如何以鄰近觀察的一次或二次多項式估計平滑的迴歸函數，並給出標準誤與逐點信賴區間？

輸入是一個連續預測變數 x、反應 y，以及選用的先驗權重 $w_i>0$。推論假設各筆誤差獨立，變異數為 $\sigma^2/w_i$，而且局部多項式的偏誤可以忽略。`gaussian` 另假設誤差接近常態。`symmetric` 用於對稱、長尾的誤差，標準誤是近似值。span 視為事先指定，標準誤不含選擇 span 的不確定性。

不支援多個預測變數、缺值與零權重。有好幾個預測變數，或反應是比例或計數時，用 StatSwiftAdditiveModels 的[廣義加成模型](https://github.com/StatSwift/StatSwiftAdditiveModels/blob/main/docs/cards/generalized-additive-model.md)。一個預測變數而要由資料決定平滑程度時，可用[懲罰三次迴歸樣條](https://github.com/StatSwift/StatSwiftAdditiveModels/blob/main/docs/cards/penalized-cubic-spline.md)。

## 統計規則

**鄰域**。$q=\min(n,\lfloor n\cdot\text{span}+10^{-5}\rfloor)$，$d_q(x_0)$ 是第 q 小的 $|x_i-x_0|$，並列者各算一筆。半徑為 $h=d_q\sqrt{\max(1,\text{span})}$。這與 [局部線性迴歸](local-linear.md)的 `LocalBandwidth.fraction` 不同，後者取 $\lceil fm\rceil$ 且比例不能大於 1。例如 10 筆資料、比例 0.55 時，LOESS 取 5 筆，`.fraction` 取 6 筆。

**局部配適**。令 $u_i=(x_i-x_0)/h$，以 $w_ir_i(1-|u_i|^3)^3$ 為權重做 p 次多項式的最小平方，p 為 1 或 2。$|u_i|\ge 1$ 的權重為零。估計值是多項式在 $x_0$ 的值，為反應的線性組合 $\hat y(x_0)=\sum_i l_i(x_0)y_i$。

**穩健迭代**。`gaussian` 的 $r_i=1$，只配適一次。`symmetric(iterations:)` 的次數包含第一次，預設為 4。每次由前次殘差 $e_i$ 取 $c=6\,\text{median}|e_i|$，$|e_i|\le 0.001c$ 時 $r_i=1$，$|e_i|>0.999c$ 時 $r_i=0$，其他為 $(1-(e_i/c)^2)^2$。這裡的殘差不乘先驗權重。次數固定，不檢查是否收斂。

**平滑矩陣**。L 由第一次配適得到，含先驗權重，不含穩健權重。

$$
\delta_1=\text{tr}\,(I-L)(I-L)^\top,\qquad \delta_2=\text{tr}\,((I-L)(I-L)^\top)^2
$$

等價參數數是 $\text{tr}(L^\top L)$，另外輸出 $\text{tr}(L)$。

**殘差標準誤**。`gaussian` 為 $s=\sqrt{\sum_i w_ie_i^2/\delta_1}$。`symmetric` 先令 $v_i=\sqrt{w_i}\,e_i/(6\,\text{median}_j\sqrt{w_j}|e_j|)$，再計算虛擬值

$$
\tilde y_i=\hat y_i+\frac{r_ie_i}{m},\qquad m=\frac1n\sum_j\sqrt{r_j}\,(1-5v_j^2)
$$

以 L 配適 $\tilde y$，用它的殘差代替 $e_i$。m 估計 bisquare 的 $\psi'$ 的平均，m 不為正時不輸出標準誤。

**預測**。標準誤是 $s\sqrt{\sum_i l_i(x_0)^2/w_i}$，其中 $l_i$ 使用最後一次的 $w_ir_i$。

**逐點信賴區間**。只在 `gaussian` 提供。信賴水準為 $1-\alpha$ 時，區間是

$$
\hat y(x_0)\pm t_{1-\alpha/2,\,\nu}\,s\sqrt{\sum_i l_i(x_0)^2/w_i},\qquad \nu=\delta_1^2/\delta_2
$$

ν 不取整。區間針對平均反應，不是新觀察值。每個位置各自計算，不是整條曲線的同時信賴帶。

`symmetric` 保留標準誤，但不提供區間。它的 s 來自虛擬值，$l_i(x_0)$ 又含有由反應估出的穩健權重，因此標準誤只是近似值，不能保證 t 區間的涵蓋率。

**無法計算時**。

| 情形 | 結果 |
|---|---|
| $d_q=0$，例如並列筆數不少於 q | `LocalRegressionError.zeroBandwidth` |
| 有正權重的相異位置不多於 p 個，或正交化後某一欄的長度不超過原長度的 100ε 倍 | `LocalRegressionError.insufficientSpread` |
| q 小於 1、span 不是有限正數 | `LocalRegressionError.invalidBandwidth` |
| 過半的殘差在捨入誤差 $64\varepsilon\max|y_i|$ 以內，其他殘差不是 | `LoessError.zeroRobustScale` |
| 穩健配適次數小於 2 | `LoessError.invalidIterations` |
| $\delta_1\le n\varepsilon$，每一點都被完全配適 | 保留配適值，標準誤與自由度為 `nil`，求區間時丟出 `LoessError.noResidualDegreesOfFreedom` |
| 穩健配適的 m 不為正 | 保留配適值與自由度，標準誤為 `nil` |
| 對穩健配適求信賴區間 | `LoessError.robustInterval` |
| 信賴水準不在 0 與 1 之間 | `LoessError.invalidLevel` |

全部殘差都在捨入誤差以內時，穩健權重為 1。

## 使用範例

```swift
import StatSwiftNonparametricRegression
let x = [0.0,1,1,2,3.5,4,6,7,8,9.5,10,12]
let y = [1.2,1.9,1.4,2.8,3.1,3.6,4.4,3.7,3.2,2.9,20,1.1]
let m = try LoessFit(x:x,y:y,span:0.75,degree:.linear)
print(m.traceHat,m.equivalentParameters,m.degreesOfFreedom as Any)
let p = try m.predict(at:5)
print(p.estimate,p.standardError as Any)
let band = try m.confidenceInterval(at:[2,5,8],level:0.95)
print(band)

let robust = try LoessFit(x:x,y:y,span:0.75,degree:.linear,family:.symmetric())
print(robust.robustnessWeights,try robust.predict(at:5).estimate)
```

第 11 筆是離群值，穩健權重會降低它的影響。t 分位數由 StatSwiftDistributions 計算。`predict` 與 `confidenceInterval` 可以在資料範圍外求值，外插的誤差不反映在標準誤與區間裡。

## 驗證依據

- [Validation/loess.R](../../Validation/loess.R) 以 R 4.3.3 的 `loess(…, control = loess.control(surface = "direct", statistics = "exact"))` 產生參考值。七組設定包含 cars 資料、並列 x、離群值、先驗權重、一次與二次、span 大於 1，以及穩健迭代。配適值、兩個跡、兩個 delta、標準誤、自由度與穩健權重的容許誤差為 $10^{-12}\max(1,|\text{參考值}|)$。
- 四組非穩健設定另以 R 的 `predict(se = TRUE)` 與 `qt` 計算 95% 與 99.9% 的逐點區間，容許誤差相同。
- 一次、無穩健迭代且先驗權重相等時，在 cars 與含並列 x 的資料上，以三種 span 和 `LocalLinearSmoother` 的 `.nearest(q)`、`.tricube` 比較。頻寬與有正權重的筆數完全相同，估計值的容許誤差為 $10^{-12}$。
- 另以解析性質檢查：重建二次多項式、大平移，以及權重乘上常數。

每個位置用 QR 直接求解，不形成交叉乘積矩陣，也不用 kd 樹內插。R 預設的 `surface = "interpolate"` 與 `statistics = "approximate"` 是近似值，會與這裡不同。建立模型時逐對計算平滑矩陣的列，時間最多隨 n 的三次方增加，記憶體隨 n 的平方增加。

和 R 的差異：

- span 大於 1 時，R 的說明文件寫半徑乘以 $\text{span}^{1/p}$，p 是預測變數的個數，一個變數時就是 span。R 的程式把距離平方乘以 span，實際倍數是 $\sqrt{\text{span}}$。這裡依程式的行為。
- 同時有先驗與穩健權重時，R 的 `predict(se = TRUE)` 估計值只用穩健權重，和 `predict(se = FALSE)` 與配適值不一致。這裡兩種權重都用，與後者相同。
- 局部秩不足時，R 改用廣義反矩陣並發出警告。這裡丟出錯誤。
- $\psi'$ 的平均為負時，R 仍以負倍數產生虛擬值並回報 s。這裡回傳 `nil`。
- R 對穩健配適仍可由 `predict(se = TRUE)` 的標準誤與自由度自行組成區間。這裡只給標準誤，求區間時丟錯。

[實作](../../Sources/StatSwiftNonparametricRegression/Loess.swift) · [測試](../../Tests/StatSwiftNonparametricRegressionTests/LoessTests.swift)
