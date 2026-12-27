# StatSwiftNonparametricRegression

以 Swift 配適局部線性模型與 LOESS，並用逐筆刪除的預測誤差選局部線性模型的頻寬。套件依賴 [StatSwiftMatrixCore](https://github.com/StatSwift/StatSwiftMatrixCore) 與 [StatSwiftDistributions](https://github.com/StatSwift/StatSwiftDistributions)，後者只用於 t 分位數。使用 Swift 6.0 以上和 macOS 14 以上，在根目錄執行 `swift test`。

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

## Rice 的 1,740 筆車道資料

[StatSwiftDataFrame](https://github.com/StatSwift/StatSwiftDataFrame/blob/main/Examples/TextbookData.md) 提供配套檔的準備方式。可設定 `STATSWIFT_FLOW_OCC` 為準備完成的 `rice/flow-occ.tsv` 路徑，再執行 `swift test -c release --filter traffic`。例題、圖上讀值與逐點檢查收在 [StatSwiftExamples](https://github.com/StatSwift/StatSwiftExamples)。

第 590 頁圖 14.28 的最低點為 0.28。使用內文的最近鄰半徑作為高斯標準差，以第 1 車道預測第 3 車道，在 0.05 至 0.80 間每次加 0.01，重算的最低點是 0.05。改用 0.001 至 0.05 的細網格，能預測全部觀察者中最低的是 0.009。這些是指定候選集合與實作規則下的結果，保留與圖形不同的事實。
