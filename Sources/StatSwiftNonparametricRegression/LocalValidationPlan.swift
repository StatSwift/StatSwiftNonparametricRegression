import Foundation
import StatSwiftMatrixCore

public struct LocalValidationFold: Sendable, Equatable {
    /// 原始列索引。留空窗的觀察不在 training 或 test。
    public let training, test: [Int]
}

public struct LocalValidationScore: Sendable, Equatable {
    public let bandwidth: LocalBandwidth
    /// 以原始列序回傳。沒有安排測試或無法估計的列為 nil。
    public let predictions: [Double?]
    public let failed: Int
    public let sumSquaredError: Double?
}

public struct LocalValidationResult: Sendable, Equatable {
    public let scores: [LocalValidationScore]
    public let bestIndex: Int?
    public var best: LocalValidationScore? { bestIndex.map { scores[$0] } }
}

/// 先按人或時間決定訓練列和測試列，再在每一折內重新選鄰居。
public struct LocalValidationPlan: Sendable, Equatable {
    public let count: Int
    public let folds: [LocalValidationFold]

    private init(count: Int, folds: [LocalValidationFold]) throws {
        guard !folds.isEmpty, folds.allSatisfy({ !$0.training.isEmpty && !$0.test.isEmpty }) else {
            throw LocalRegressionError.invalidData
        }
        self.count = count
        self.folds = folds
    }

    /// 依首次出現順序，每次保留一整組做測試。
    public static func leaveOneGroupOut<Group: Hashable>(_ groups: [Group]) throws -> Self {
        var seen = Set<Group>()
        var folds = [LocalValidationFold]()
        for g in groups where seen.insert(g).inserted {
            folds.append(.init(training: groups.indices.filter { groups[$0] != g },
                               test: groups.indices.filter { groups[$0] == g }))
        }
        return try Self(count: groups.count, folds: folds)
    }

    /// 區塊兩側都能用於訓練，適合補估區間內的觀察。間隔以不同時間點的個數表示。
    public static func timeBlocks(times: [Double], blockSize: Int, gap: Int = 0) throws -> Self {
        try timePlan(times, initial: nil, block: blockSize, gap: gap)
    }

    /// 擴張訓練窗，只用過去。initialTraining 不包含第一個留空窗。最後一折可短於 horizon。
    public static func rollingOrigin(times: [Double], initialTraining: Int, horizon: Int = 1,
                                     gap: Int = 0) throws -> Self {
        guard initialTraining > 0 else { throw LocalRegressionError.invalidData }
        return try timePlan(times, initial: initialTraining, block: horizon, gap: gap)
    }

    private static func timePlan(_ times: [Double], initial: Int?, block: Int, gap: Int) throws -> Self {
        guard times.allSatisfy(\.isFinite), block > 0, gap >= 0 else { throw LocalRegressionError.invalidData }
        let unique = Set(times).sorted(), n = unique.count
        guard gap < n, (initial ?? 0) < n - gap else { throw LocalRegressionError.invalidData }
        let rank = Dictionary(uniqueKeysWithValues: unique.enumerated().map { ($0.element, $0.offset) })
        let r = times.compactMap { rank[$0] }
        var start = initial.map { $0 + gap } ?? 0
        var folds = [LocalValidationFold]()
        while start < n {
            let end = start + min(block, n - start)
            let after = end + min(gap, n - end)
            let train = r.indices.filter { r[$0] < start - gap || (initial == nil && r[$0] >= after) }
            let test = r.indices.filter { (start..<end).contains(r[$0]) }
            folds.append(.init(training: train, test: test))
            start = end
        }
        return try Self(count: times.count, folds: folds)
    }

    public func evaluate(x: [Double], y: [Double], method: LocalSmoothingMethod,
                         bandwidths: [LocalBandwidth], kernel: LocalKernel = .gaussian) throws
        -> LocalValidationResult {
        guard x.count == count, y.count == count, x.allSatisfy(\.isFinite), y.allSatisfy(\.isFinite)
        else { throw LocalRegressionError.invalidData }
        guard !bandwidths.isEmpty else { throw LocalRegressionError.invalidBandwidth }
        var scores = [LocalValidationScore]()
        var bestIndex: Int?, best = Double.infinity
        for width in bandwidths {
            _ = try width.rank(count: count)
            var predicted = [Double?](repeating: nil, count: count)
            var loss = MatrixAccumulator(), failed = 0
            for fold in folds {
                try Task.checkCancellation()
                let train = fold.training
                if case .nearest(let k) = width, k > train.count {
                    failed += fold.test.count
                    continue
                }
                if method == .localLinear && train.count < 2 {
                    failed += fold.test.count
                    continue
                }
                let tx = train.map { x[$0] }, ty = train.map { y[$0] }
                let predict: (Double) throws -> Double
                switch method {
                case .kernel:
                    let m = try KernelRegression(x: tx, y: ty)
                    predict = { try m.fit(at: $0, bandwidth: width, kernel: kernel).estimate }
                case .localLinear:
                    let m = try LocalLinearSmoother(x: tx, y: ty)
                    predict = { try m.fit(at: $0, bandwidth: width, kernel: kernel).estimate }
                }
                for i in fold.test {
                    do {
                        let value = try predict(x[i]), error = y[i] - value
                        predicted[i] = value
                        loss.addProduct(error, error)
                    } catch LocalRegressionError.zeroBandwidth, LocalRegressionError.insufficientSpread {
                        failed += 1
                    }
                }
            }
            guard loss.value.isFinite else { throw LocalRegressionError.numericalFailure }
            if failed == 0 && loss.value < best {
                bestIndex = scores.count
                best = loss.value
            }
            scores.append(.init(bandwidth: width, predictions: predicted, failed: failed,
                                sumSquaredError: failed == 0 ? loss.value : nil))
        }
        return .init(scores: scores, bestIndex: bestIndex)
    }
}
