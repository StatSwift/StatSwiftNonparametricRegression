# StatSwiftNonparametricRegression

以 Swift 6 和 macOS 14 以上配適平滑曲線。前三種方法與懲罰樣條處理單一自變數，廣義加成模型處理好幾個自變數。所有方法都接受一一對應的有限觀察。相同位置可以有多筆資料。

| 想估計的量 | 公開入口 | 選項 |
|---|---|---|
| 鄰近觀察的加權平均 | [KernelRegression](docs/cards/kernel-regression.md) | Nadaraya–Watson 局部常數、三種核、[留一選頻寬](docs/cards/kernel-regression-cv.md)、[GCV 選頻寬](docs/cards/local-regression-gcv.md) |
| 局部水準與斜率 | [LocalLinearSmoother](docs/cards/local-linear.md) | 局部直線、三種核、[留一選頻寬](docs/cards/local-linear-cv.md)、[GCV 選頻寬](docs/cards/local-regression-gcv.md) |
| 曲線、標準誤與逐點信賴區間 | [LoessFit](docs/cards/loess.md) | 一次或二次、先驗權重、穩健迭代。穩健配適不提供區間 |
| 由資料決定平滑程度的曲線 | [PenalizedSplineFit](docs/cards/penalized-cubic-spline.md) | 懲罰三次迴歸樣條、平滑樣條、[REML 或 GCV 選平滑參數](docs/cards/gam-smoothing-selection.md) |
| 好幾個自變數的平滑效果 | [GAMFit](docs/cards/generalized-additive-model.md) | 常態、二項、卜瓦松，線性項、權重、offset、逐點區間 |

## 同一份資料比較三種局部方法

```swift
import StatSwiftNonparametricRegression

let x = [0.0, 1, 2, 3, 4, 5]
let y = [0.0, 2, 4, 6, 8, 10]
let kernel = try KernelRegression(x: x, y: y)
let line = try LocalLinearSmoother(x: x, y: y)
let loess = try LoessFit(x: x, y: y, span: 1, degree: .linear)

let mean = try kernel.fit(at: 0, bandwidth: .fixed(2), kernel: .uniform)
let local = try line.fit(at: 0, bandwidth: .fixed(2), kernel: .uniform)
print(mean.estimate, local.estimate, try loess.predict(at: 0).estimate)
```

端點 0 的均勻核納入前三筆，反應平均為 2。局部直線和一次 LOESS 沿著直線估計端點，結果接近 0。若只剩一個不同的橫座標，仍可估計局部平均。

## 留一交叉驗證與整條曲線

```swift
import StatSwiftNonparametricRegression

let m = try KernelRegression(x: [0, 1, 1, 2, 4, 5], y: [1, 2, 3, 1, 6, 9])
let search = try m.crossValidation([.fixed(1), .nearest(3), .fraction(0.8)], kernel: .gaussian)
if let best = search.best {
    let curve = try m.fit(at: [1.5, 2, 3], bandwidth: best.bandwidth)
    print(curve.map(\.estimate), curve.map(\.effectiveCount))
}
```

`fit(at:bandwidth:kernel:excluding:)` 的排除索引沿用原始列序。留一驗證每次移除一筆後重新選取頻寬，保留其他同位置觀察。每個候選都列出失敗次數，只有全部可預測者才能獲選。高斯核使用相對權重，均勻核包含邊界，tricube 在邊界權重為零。

## 重現驗算

在套件根目錄執行 `swift test`。執行 `python3 Validation/validate-kernel.py` 可另以 R 和 Python 核對 `mtcars` 的 32 筆車重與油耗資料。加上 `--out <目錄>` 可保留輸入、曲線和逐項誤差。驗算涵蓋 81 個預測位置、9 種核與頻寬組合，以及每一筆留一預測。一次 LOESS 採 span 0.75 和 tricube 時，另與最近 24 筆的局部線性估計核對。

執行 `Rscript --vanilla Validation/gcv.R` 可用 R 獨立組出的平滑矩陣與 `loess` 核對 GCV，資料是 `mtcars` 與 `faithful`。

執行 `Rscript --vanilla Validation/gam.R <輸出檔>` 可用 R 的 mgcv 重新產生懲罰樣條與廣義加成模型的參考值，約需一分鐘。mgcv 會警告內層迭代沒有收斂，因為腳本把收斂條件設得比預設嚴很多。

實際配適不需要 R 或 Python。Swift 套件相依為 [StatSwiftMatrixCore](https://github.com/StatSwift/StatSwiftMatrixCore) 與 [StatSwiftDistributions](https://github.com/StatSwift/StatSwiftDistributions)，後者提供 LOESS、懲罰樣條與加成模型所需的分位數和 log gamma。

## 在一個位置估計反應與斜率

```swift
import StatSwiftNonparametricRegression

let model = try LocalLinearSmoother(x:[0,1,1,2,4,5], y:[1,2,3,1,6,9])
let r = try model.fit(at:1.5,bandwidth:.fixed(2),kernel:.gaussian)
print(r.estimate,r.slope,r.contributingCount,r.effectiveCount)
let curve = try model.fit(at:[1.5,2,3],bandwidth:.fraction(0.8))
print(curve.map(\.estimate))
```

[局部線性估計](docs/cards/local-linear.md)以查詢位置當作零點，因此截距就是該處的估計。斜率使用原始橫座標的單位。`effectiveCount` 是核權重的 Kish 有效筆數，與有正權重的筆數分開記錄。

| 頻寬 | 計算方式 |
|---|---|
| `.fixed(h)` | 指定正數 h，單位和 x 相同 |
| `.nearest(k)` | 訓練集中第 k 小的絕對距離 |
| `.fraction(f)` | 以當次訓練集大小 m 取 k = ⌈fm⌉ |

`.gaussian` 以 h 為標準差。`.uniform` 包含距離恰等於 h 的全部觀察。`.tricube` 在邊界的權重為零。當第 k 小距離為零時會回報 `zeroBandwidth`。有正權重的不同位置少於兩個時，斜率無法辨識。

## 比較候選頻寬

```swift
import StatSwiftNonparametricRegression

let m = try LocalLinearSmoother(x:[0,1,1,2,4,5], y:[1,2,3,1,6,9])
let search = try m.crossValidation([.fraction(0.5),.fraction(0.8),.fraction(1)])
for r in search.scores { print(r.bandwidth,r.failed,r.sumSquaredError as Any) }
if let best = search.best { print(try m.leaveOneOut(best.bandwidth)) }
```

[留一交叉驗證](docs/cards/local-linear-cv.md)每次只抽走一列。相同橫座標的其他觀察留在訓練集。頻寬依刪除後的距離和 n−1 筆重新決定。失敗的候選保留失敗筆數，只在所有列均可預測的候選中選擇最小平方誤差和。若全部失敗，`best` 為 `nil`。

## 以廣義交叉驗證選頻寬

```swift
import StatSwiftNonparametricRegression

let m = try KernelRegression(x: [0, 1, 2, 3, 4, 5, 6, 7], y: [1, 2, 2, 4, 3, 5, 5, 7])
let search = try m.generalizedCrossValidation([.fixed(0.8), .fixed(1.5), .fixed(3)])
for r in search.scores { print(r.bandwidth, r.score as Any, r.trace as Any, r.residualVariance as Any) }
if let best = search.best { print(try m.fit(at: 3.5, bandwidth: best.bandwidth).estimate) }
```

`KernelRegression` 與 `LocalLinearSmoother` 都有 `generalizedCrossValidation(_:kernel:)`。[GCV](docs/cards/local-regression-gcv.md) 以完整樣本計算 n·RSS/(n − tr H)²，其中 H 是平滑矩陣。每個候選回報分數、殘差平方和、tr H，以及殘差變異 RSS/(n − tr H)。內插的候選，以及有任何一點無法估計的候選，沒有分數，也不參與選擇。沒有合格的候選時，`best` 為 `nil`。

GCV 假設誤差彼此不相關。觀察值有正相關時，例如時間序列，它會傾向選太小的頻寬。

## 以 LOESS 估計曲線、標準誤與信賴區間

```swift
import StatSwiftNonparametricRegression

let x = [0.0,1,1,2,3.5,4,6,7,8,9.5,10,12]
let y = [1.2,1.9,1.4,2.8,3.1,3.6,4.4,3.7,3.2,2.9,20,1.1]
let m = try LoessFit(x:x,y:y,span:0.75,degree:.linear)
let p = try m.predict(at:5)
print(p.estimate,p.standardError as Any,try m.confidenceInterval(at:5,level:0.95))

let robust = try LoessFit(x:x,y:y,span:0.75,degree:.linear,family:.symmetric())
print(try robust.predict(at:5).estimate,robust.robustnessWeights)
```

[LOESS](docs/cards/loess.md)以 tricube 權重做一次或二次局部多項式，每個位置直接求解，不做內插。可加先驗權重。預設是二次、span 0.75、`.gaussian`。

| 入口 | 內容 |
|---|---|
| `LoessFit(x:y:weights:span:degree:family:)` | 配適值、殘差、穩健權重、平滑矩陣的跡、等價參數數、δ₁、δ₂、殘差標準誤 |
| `LoessFit.predict(at:)` | 任一位置的估計值與標準誤 |
| `LoessFit.confidenceInterval(at:level:)` | 平均反應的逐點信賴區間，只用於 `.gaussian`，穩健配適會丟錯 |
| `LoessFit.degreesOfFreedom` | t 區間的自由度 δ₁²/δ₂ |
| `.symmetric(iterations:)` | bisquare 穩健配適，次數包含第一次，預設 4 |

span 小於 1 時取 ⌊n·span + 10⁻⁵⌋ 筆，與 R 的 `loess` 相同，和 `.fraction` 的向上取整不同。span 大於 1 時使用全部觀察，半徑再乘以 √span。

## 懲罰樣條與廣義加成模型

```swift
import StatSwiftNonparametricRegression

let speed = [4.0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25]
let distance = [2.0, 13, 16, 10, 26, 22, 21, 35, 46, 33, 36, 41, 64, 50, 51, 66, 54, 93, 85]
let curve = try PenalizedSplineFit(x: speed, y: distance)
print(curve.effectiveDegreesOfFreedom, try curve.confidenceInterval(at: 21))

let night = speed.indices.map { Double($0 % 2) }
let m = try GAMFit(y: distance, smooths: [GAMSmooth(speed, knots: .count(6))], linear: [night], family: .poisson)
print(m.linearCoefficients, try m.predict(at: GAMPoint(smooths: [21], linear: [1])).mean)
```

[懲罰樣條](docs/cards/penalized-cubic-spline.md)先放足夠的節點，再懲罰曲線的彎曲程度，所以不必選頻寬。[廣義加成模型](docs/cards/generalized-additive-model.md)把好幾條這樣的曲線相加，反應可以是連續值、比例或計數。

| 入口 | 內容 |
|---|---|
| `SplineKnots` | `.count(k)` 放在分位數，`.at` 自行指定，`.everyPosition` 是平滑樣條 |
| `GAMSmoothing` | `.automatic(.restrictedLikelihood)` 是預設，另有 `.automatic(.predictionError)` 與 `.fixed` |
| `GAMFit.predict(at:)`、`confidenceInterval(at:level:)` | 反應平均、線性預測值的標準誤與逐點區間 |
| `GAMFit.effect(ofSmooth:at:)`、`effectInterval(ofSmooth:at:level:)` | 一個自變數的置中曲線與逐點區間 |

目前沒有張量積、隨機效果、平滑項的 p 值與其他分配。

## Rice 的 1,740 筆車道資料

[StatSwiftDataFrame](https://github.com/StatSwift/StatSwiftDataFrame/blob/main/Examples/TextbookData.md) 提供配套檔的準備方式。可設定 `STATSWIFT_FLOW_OCC` 為準備完成的 `rice/flow-occ.tsv` 路徑，再執行 `swift test -c release --filter traffic`。例題、圖上讀值與逐點檢查收在 [StatSwiftExamples](https://github.com/StatSwift/StatSwiftExamples)。

第 590 頁圖 14.28 的最低點為 0.28。使用內文的最近鄰半徑作為高斯標準差，以第 1 車道預測第 3 車道，在 0.05 至 0.80 間每次加 0.01，重算的最低點是 0.05。改用 0.001 至 0.05 的細網格，能預測全部觀察者中最低的是 0.009。這些是指定候選集合與實作規則下的結果，保留與圖形不同的事實。
