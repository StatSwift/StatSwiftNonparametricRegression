import Foundation
import StatSwiftMatrixCore

/// 一個候選頻寬的廣義交叉驗證結果，由完整樣本的平滑矩陣 H 計算，不刪除任何觀察。
public struct LocalGCVScore: Sendable, Equatable {
    public let bandwidth: LocalBandwidth
    /// n·RSS/(n − tr H)²。內插或有任何一點無法估計時為 nil。
    public let score: Double?
    /// 完整樣本的殘差平方和 RSS。有任何一點無法估計時為 nil。
    public let sumSquaredError: Double?
    /// 平滑矩陣的跡 tr H。有任何一點無法估計時為 nil。
    public let trace: Double?
    /// 殘差變異估計 RSS/(n − tr H)。與 score 同時為 nil。
    public let residualVariance: Double?
    /// 無法估計的觀察筆數。
    public let failed: Int
}

/// 廣義交叉驗證的候選分數。沒有合格的候選時，bestIndex 與 best 為 nil。
public struct LocalGCVValidation: Sendable, Equatable {
    public let scores: [LocalGCVScore]
    public let bestIndex: Int?
    public var best: LocalGCVScore? { bestIndex.map { scores[$0] } }

    /// 只比較有分數的候選，同分時保留輸入較早者。
    init(scores: [LocalGCVScore]) {
        var best: (index: Int, score: Double)?
        for (i, candidate) in scores.enumerated() {
            guard let score = candidate.score else { continue }
            if best.map({ score < $0.score }) ?? true { best = (i, score) }
        }
        self.scores = scores
        bestIndex = best?.index
    }
}

/// 逐筆累加殘差與平滑矩陣的對角線。1 − Hᵢᵢ 由呼叫端直接提供，避免接近內插時以相近的數相減。
struct GCVAccumulator {
    /// n − tr H 不大於 n 的這個比例時視為內插。
    static let interpolation = 1e-6
    private var loss = MatrixAccumulator(), trace = MatrixAccumulator(), freedom = MatrixAccumulator()
    var failed = 0

    mutating func add(residual: Double, leverage: Double, complement: Double) {
        loss.addProduct(residual, residual)
        trace.add(leverage)
        freedom.add(complement)
    }

    func score(_ bandwidth: LocalBandwidth, count: Int) throws -> LocalGCVScore {
        guard failed == 0 else {
            return .init(bandwidth: bandwidth, score: nil, sumSquaredError: nil, trace: nil, residualVariance: nil, failed: failed)
        }
        let n = Double(count), rss = loss.value, df = freedom.value
        guard rss.isFinite, trace.value.isFinite, df.isFinite else { throw LocalRegressionError.numericalFailure }
        guard df > Self.interpolation * n else {
            return .init(bandwidth: bandwidth, score: nil, sumSquaredError: rss, trace: trace.value, residualVariance: nil, failed: 0)
        }
        let variance = rss / df, value = variance * (n / df)
        guard value.isFinite else { throw LocalRegressionError.numericalFailure }
        return .init(bandwidth: bandwidth, score: value, sumSquaredError: rss, trace: trace.value, residualVariance: variance, failed: 0)
    }
}

extension LocalLinearSmoother {
    /// 以廣義交叉驗證選頻寬。每個候選都使用完整樣本，鄰居數包含該位置自己的觀察。
    /// 內插與有任何一點無法估計的候選不參與選擇，同分時保留輸入較早者。
    public func generalizedCrossValidation(_ bandwidths: [LocalBandwidth], kernel: LocalKernel = .gaussian) throws
        -> LocalGCVValidation {
        guard !bandwidths.isEmpty else { throw LocalRegressionError.invalidBandwidth }
        let ranks = try bandwidths.map { try $0.rank(count: count) }
        let sorted = ranks.contains { $0 != nil }
        var sums = [GCVAccumulator](repeating: .init(), count: bandwidths.count)
        for index in groups.indices {
            try Task.checkCancellation()
            let group = groups[index]
            let distances = sorted ? x.map { abs($0 - group.x) }.sorted() : []
            for j in bandwidths.indices {
                let h: Double
                if let k = ranks[j] { h = distances[k - 1] }
                else if case .fixed(let width) = bandwidths[j] { h = width }
                else { throw LocalRegressionError.invalidBandwidth }
                do {
                    let m = try local(group.x, h, kernel, centeredAtObservation: true)
                    // 自己的核權重為 1，所以單位權重的影響量就是 Hᵢᵢ。
                    // 同位置有 c 筆時，每筆的 Hᵢᵢ 不超過 1/c，只有單獨一筆才可能接近 1。
                    if group.rows.count == 1 && m.unitLeverage > 0.5 {
                        let (residual, complement) = try highLeverage(index, h, kernel)
                        sums[j].add(residual: residual, leverage: 1 - complement, complement: complement)
                    } else {
                        for i in group.rows {
                            sums[j].add(residual: y[i] - m.centerValue, leverage: m.unitLeverage, complement: 1 - m.unitLeverage)
                        }
                    }
                } catch LocalRegressionError.zeroBandwidth, LocalRegressionError.insufficientSpread {
                    sums[j].failed += group.rows.count
                }
            }
        }
        return LocalGCVValidation(scores: try bandwidths.indices.map { try sums[$0].score(bandwidths[$0], count: count) })
    }

    /// 高槓桿的單筆位置。令 g 為刪除該筆後的配適在此處的單位影響量，則 1 − Hᵢᵢ = 1/(1 + g)，
    /// 殘差是留一預測誤差乘以 1 − Hᵢᵢ，兩者都不必以相近的數相減。
    private func highLeverage(_ index: Int, _ h: Double, _ kernel: LocalKernel) throws -> (residual: Double, complement: Double) {
        let point = groups[index].x, row = groups[index].rows[0]
        // 刪除後的高斯權重以最近的位置為基準，這裡是換回原權重的倍數。
        var scale = 1.0
        if kernel == .gaussian {
            let nearest = [index - 1, index + 1].filter(groups.indices.contains).map { abs(groups[$0].x - point) / h }.min() ?? .infinity
            scale = exp(-0.5 * nearest * nearest)
        }
        // 其他觀察沒有可表示的權重，或只剩一個位置時，直線通過這筆觀察。
        guard scale > 0 else { return (0, 0) }
        do {
            let m = try local(point, h, kernel, row)
            let complement = scale / (scale + m.unitLeverage)
            return ((y[row] - m.centerValue) * complement, complement)
        } catch LocalRegressionError.insufficientSpread {
            return (0, 0)
        }
    }
}
