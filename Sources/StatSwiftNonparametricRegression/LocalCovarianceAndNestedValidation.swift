import Foundation
import StatSwiftMatrixCore

extension LocalLinearWeights {
    /// 指定誤差共變異矩陣 Ω 的因子 L，滿足 Ω = LLᵀ。L 可為 n × r 的矩形矩陣，
    /// 允許秩不足與完全相關，列序必須和原始觀察相同。傳入的是因子，不能直接代入 Ω。
    ///
    /// 設截距與斜率的等價權重為 A 的兩列，計算 (AL)(AL)ᵀ，避免建立 n × n 矩陣。
    /// 僅傳遞給定誤差模型下的條件變異，未包含估計 Ω 或選頻寬的額外不確定性。
    public func covariance(errorFactor factor: [[Double]]) throws -> LocalLinearCovariance {
        guard let rank = factor.first?.count, rank > 0, factor.count == intercept.count,
              factor.allSatisfy({ $0.count == rank && $0.allSatisfy(\.isFinite) })
        else { throw LocalRegressionError.invalidData }

        var aa = MatrixAccumulator(), ab = MatrixAccumulator(), bb = MatrixAccumulator()
        for j in 0..<rank {
            try Task.checkCancellation()
            var a = MatrixAccumulator(), b = MatrixAccumulator()
            for i in intercept.indices {
                a.addProduct(intercept[i], factor[i][j])
                b.addProduct(slope[i], factor[i][j])
            }
            aa.addProduct(a.value, a.value)
            ab.addProduct(a.value, b.value)
            bb.addProduct(b.value, b.value)
        }
        guard aa.value.isFinite, ab.value.isFinite, bb.value.isFinite
        else { throw LocalRegressionError.numericalFailure }
        return .init(interceptVariance: aa.value, interceptSlopeCovariance: ab.value,
                     slopeVariance: bb.value)
    }
}

public struct LocalNestedSelection: Sendable, Equatable {
    /// 外折索引沿用原始列序，內折的第 j 列對應到 outer.training[j]。
    public let outer: LocalValidationFold
    public let inner: LocalValidationResult
    public var bandwidth: LocalBandwidth? { inner.best?.bandwidth }
    /// 內層沒有合格頻寬，或外折某一列無法估計時，該折不回報部分平方和。
    public let failed: Int
    public let sumSquaredError: Double?
}

public struct LocalNestedValidation: Sendable, Equatable {
    public let selections: [LocalNestedSelection]
    /// 原始列序。未安排外折測試或估計失敗的觀察為 nil。
    public let predictions: [Double?]
    public let testCount, failed: Int
    /// 全部外折成功時才提供，每個受測觀察等權。
    public let sumSquaredError: Double?
    public var meanSquaredError: Double? { sumSquaredError.map { $0 / Double(testCount) } }
}

extension LocalValidationPlan {
    /// 每個外折獨立選頻寬。innerPlan 只接收外折訓練列的原始索引，回傳的計畫
    /// 須使用這些列的局部索引。日期與組別可依這些索引抽取，避免以全資料選頻寬。
    ///
    ///     let result = try outer.nestedCrossValidation(
    ///         x: x, y: y, method: .localLinear, bandwidths: [.fixed(1), .fixed(2)]
    ///     ) { rows in
    ///         try LocalValidationPlan.leaveOneGroupOut(rows.map { person[$0] })
    ///     }
    ///
    /// 若目標是預測未來，內外層都應使用 rollingOrigin。呼叫端負責在切分內準備
    /// 預測變數，且不可依外折測試反應選擇候選或建構內折。
    public func nestedCrossValidation(x: [Double], y: [Double], method: LocalSmoothingMethod,
                                      bandwidths: [LocalBandwidth], kernel: LocalKernel = .gaussian,
                                      innerPlan: ([Int]) throws -> LocalValidationPlan) throws
        -> LocalNestedValidation {
        guard x.count == count, y.count == count, x.allSatisfy(\.isFinite), y.allSatisfy(\.isFinite)
        else { throw LocalRegressionError.invalidData }
        guard !bandwidths.isEmpty else { throw LocalRegressionError.invalidBandwidth }
        var predictions = [Double?](repeating: nil, count: count)
        var total = MatrixAccumulator(), failed = 0, tests = 0
        var selections = [LocalNestedSelection]()
        for outer in folds {
            try Task.checkCancellation()
            let ids = outer.training
            let inner = try innerPlan(ids)
            guard inner.count == ids.count else { throw LocalRegressionError.invalidData }
            let tx = ids.map { x[$0] }, ty = ids.map { y[$0] }
            let search = try inner.evaluate(x: tx, y: ty, method: method,
                                            bandwidths: bandwidths, kernel: kernel)
            tests += outer.test.count
            guard let width = search.best?.bandwidth else {
                failed += outer.test.count
                selections.append(.init(outer: outer, inner: search,
                                        failed: outer.test.count, sumSquaredError: nil))
                continue
            }
            let predict: (Double) throws -> Double
            switch method {
            case .kernel:
                let model = try KernelRegression(x: tx, y: ty)
                predict = { try model.fit(at: $0, bandwidth: width, kernel: kernel).estimate }
            case .localLinear:
                let model = try LocalLinearSmoother(x: tx, y: ty)
                predict = { try model.fit(at: $0, bandwidth: width, kernel: kernel).estimate }
            }
            var loss = MatrixAccumulator(), missing = 0
            for i in outer.test {
                do {
                    let value = try predict(x[i])
                    predictions[i] = value
                    let residual = y[i] - value
                    loss.addProduct(residual, residual)
                } catch LocalRegressionError.insufficientSpread, LocalRegressionError.zeroBandwidth {
                    missing += 1
                }
            }
            guard loss.value.isFinite else { throw LocalRegressionError.numericalFailure }
            selections.append(.init(outer: outer, inner: search, failed: missing,
                                    sumSquaredError: missing == 0 ? loss.value : nil))
            total.add(loss.value)
            failed += missing
        }
        guard total.value.isFinite else { throw LocalRegressionError.numericalFailure }
        return .init(selections: selections, predictions: predictions, testCount: tests,
                     failed: failed, sumSquaredError: failed == 0 ? total.value : nil)
    }
}
