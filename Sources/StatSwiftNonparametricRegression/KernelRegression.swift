import Foundation
import StatSwiftMatrixCore

/// Nadaraya–Watson 局部常數估計。頻寬以原始 x 的單位表示。
public struct KernelEstimate: Sendable, Equatable {
    public let position, estimate, bandwidth: Double
    /// 計算中權重大於零的觀察筆數，同一位置的觀察分開計數。
    public let contributingCount: Int
    /// 核權重的 Kish 有效筆數。
    public let effectiveCount: Double
}

/// 一維 Nadaraya–Watson 核迴歸。需要有限、成對的觀測資料。
public struct KernelRegression: Sendable {
    public var count: Int { x.count }
    private let x, y: [Double]
    private let order: [Int]
    private let responseScale: Double

    public init(x: [Double], y: [Double]) throws {
        guard !x.isEmpty, x.count == y.count, x.allSatisfy(\.isFinite), y.allSatisfy(\.isFinite)
        else { throw LocalRegressionError.invalidData }
        self.x = x
        self.y = y
        order = x.indices.sorted { x[$0] < x[$1] }
        // 極大反應值先以二的冪縮小，保留加總的空間。
        let limit = Double.greatestFiniteMagnitude / Double(x.count)
        responseScale = y.contains { abs($0) >= limit }
            ? Double(sign: .plus, exponent: Int.bitWidth - x.count.leadingZeroBitCount, significand: 1)
            : 1
    }

    /// 在查詢位置作核加權平均。排除索引指原資料的列序。
    public func fit(at point: Double, bandwidth: LocalBandwidth, kernel: LocalKernel = .gaussian,
                    excluding row: Int? = nil) throws -> KernelEstimate {
        guard point.isFinite, row.map(x.indices.contains) != false else { throw LocalRegressionError.invalidData }
        let remaining = count - (row == nil ? 0 : 1)
        guard remaining > 0 else { throw LocalRegressionError.insufficientSpread }
        let rank = try bandwidth.rank(count: remaining)
        let nearest = neighborhood(at: point, rank: rank ?? 1, excluding: row)
        let h: Double
        if case .fixed(let width) = bandwidth { h = width }
        else { h = nearest.radius }
        guard h > 0 else { throw LocalRegressionError.zeroBandwidth }
        guard h.isFinite else { throw LocalRegressionError.numericalFailure }

        var mass = MatrixAccumulator(), squares = MatrixAccumulator(), sum = MatrixAccumulator()
        var contributors = 0
        var low = Double.infinity, high = -Double.infinity
        for i in x.indices where i != row {
            let w = weight(kernel, at: point, location: x[i], anchor: nearest.anchor, width: h)
            guard w.isFinite else { throw LocalRegressionError.numericalFailure }
            if w == 0 { continue }
            contributors += 1
            mass.add(w)
            squares.addProduct(w, w)
            sum.addProduct(w, y[i] / responseScale)
            low = min(low, y[i])
            high = max(high, y[i])
        }
        guard contributors > 0 else { throw LocalRegressionError.insufficientSpread }
        let estimate = (sum.value / mass.value) * responseScale
        let effective = mass.value * mass.value / squares.value
        guard estimate.isFinite, effective.isFinite else { throw LocalRegressionError.numericalFailure }
        return KernelEstimate(position: point, estimate: min(high, max(low, estimate)), bandwidth: h,
                              contributingCount: contributors, effectiveCount: min(Double(contributors), max(1, effective)))
    }

    /// 結果維持查詢順序，包含重複位置。
    public func fit(at grid: [Double], bandwidth: LocalBandwidth, kernel: LocalKernel = .gaussian) throws -> [KernelEstimate] {
        _ = try bandwidth.rank(count: count)
        return try grid.map { point in
            try Task.checkCancellation()
            return try fit(at: point, bandwidth: bandwidth, kernel: kernel)
        }
    }

    // 只排序一次。由插入位置向左右取 k 筆，並列也逐筆計入。
    private func neighborhood(at point: Double, rank: Int, excluding row: Int?) -> (anchor: Double, radius: Double) {
        var lower = 0, upper = count
        while lower < upper {
            let mid = lower + (upper - lower) / 2
            if x[order[mid]] < point { lower = mid + 1 } else { upper = mid }
        }
        var left = lower - 1, right = lower
        var anchor = 0.0, radius = 0.0
        for step in 0..<rank {
            if left >= 0 && order[left] == row { left -= 1 }
            if right < count && order[right] == row { right += 1 }
            let index: Int
            if right == count || (left >= 0 && preferLeft(x[order[left]], x[order[right]], at: point)) {
                index = order[left]
                left -= 1
            } else {
                index = order[right]
                right += 1
            }
            if step == 0 { anchor = x[index] }
            radius = abs(x[index] - point)
        }
        return (anchor, radius)
    }

    // 左右距離各自捨入後可能相同。直接累加 (right - point) + (left - point)
    // 的四個項，保留查詢位置相對於兩點中點的小偏移。
    private func distanceDifference(_ left: Double, _ right: Double, at point: Double) -> Double {
        var delta = MatrixAccumulator()
        delta.add(left)
        delta.add(-point)
        delta.add(right)
        delta.add(-point)
        return delta.value
    }

    private func preferLeft(_ left: Double, _ right: Double, at point: Double) -> Bool {
        let a = point - left, b = right - point
        if a != b { return a < b }
        return distanceDifference(left, right, at: point) >= 0
    }

    private func weight(_ kernel: LocalKernel, at point: Double, location: Double, anchor: Double, width: Double) -> Double {
        let distance = abs(location - point)
        let minimum = abs(anchor - point)
        switch kernel {
        case .uniform:
            return distance <= width ? 1 : 0
        case .tricube:
            guard distance < width else { return 0 }
            // 先除以最大的核權重。利用 1-u³=(1-u)(1+u+u²)，保留邊界附近的差。
            let u = distance / width, v = minimum / width
            let ratio = ((width - distance) / (width - minimum)) * ((1 + u + u*u) / (1 + v + v*v))
            return ratio * ratio * ratio
        case .gaussian:
            if location == anchor { return 1 }
            // 高斯指數的平方差拆成距離差與距離和，令最近點的權重為 1。
            let d = distance.isFinite ? distance / width : abs(location / width - point / width)
            let m = minimum.isFinite ? minimum / width : abs(anchor / width - point / width)
            let gap: Double
            if (location < point) == (anchor < point) {
                gap = abs(location - anchor)
            } else if distance.isFinite && minimum.isFinite {
                gap = abs(distanceDifference(min(location, anchor), max(location, anchor), at: point))
            } else {
                return exp(-0.5 * (d - m) * (d + m))
            }
            if gap == 0 { return 1 }
            if !d.isFinite && distance.isFinite {
                // d/h 溢位時，(d−m)(d+m)/(2h²) 仍可能有限。
                let mean = 0.5*distance + 0.5*minimum
                let exponent = gap.exponent + mean.exponent - 2*width.exponent
                let fraction = gap.significand * mean.significand / (width.significand * width.significand)
                return exp(-Double(sign: .plus, exponent: exponent, significand: fraction))
            }
            let scaledGap = gap.isFinite ? gap / width : abs(location / width - anchor / width)
            return exp(-scaledGap * (0.5*d + 0.5*m))
        }
    }
}

/// 留一交叉驗證的候選分數。只有每一列都能預測的頻寬才參與選擇。
public struct KernelValidation: Sendable, Equatable {
    public let scores: [LocalCVScore]
    public let bestIndex: Int?
    public var best: LocalCVScore? { bestIndex.map { scores[$0] } }
}

extension KernelRegression {
    /// 逐筆排除。先排除再選最近鄰和正規化權重，避免窄頻寬下以兩個近似值相減。
    public func leaveOneOut(_ bandwidth: LocalBandwidth, kernel: LocalKernel = .gaussian) throws -> [Double] {
        guard count > 1 else { throw LocalRegressionError.insufficientSpread }
        return try x.indices.map { i in
            try Task.checkCancellation()
            return try fit(at: x[i], bandwidth: bandwidth, kernel: kernel, excluding: i).estimate
        }
    }

    /// 以留一預測的殘差平方和選頻寬，同分時保留第一個候選。
    public func crossValidation(_ bandwidths: [LocalBandwidth], kernel: LocalKernel = .gaussian) throws -> KernelValidation {
        guard count > 1 else { throw LocalRegressionError.insufficientSpread }
        guard !bandwidths.isEmpty else { throw LocalRegressionError.invalidBandwidth }
        for width in bandwidths { _ = try width.rank(count: count - 1) }
        var scores = [LocalCVScore]()
        var bestIndex: Int?
        var bestLoss = Double.infinity
        for width in bandwidths {
            var loss = MatrixAccumulator()
            var failed = 0
            for i in x.indices {
                try Task.checkCancellation()
                do {
                    let prediction = try fit(at: x[i], bandwidth: width, kernel: kernel, excluding: i)
                    let residual = y[i] - prediction.estimate
                    loss.addProduct(residual, residual)
                } catch LocalRegressionError.zeroBandwidth, LocalRegressionError.insufficientSpread {
                    failed += 1
                }
            }
            guard loss.value.isFinite else { throw LocalRegressionError.numericalFailure }
            if failed == 0 && loss.value < bestLoss {
                bestLoss = loss.value
                bestIndex = scores.count
            }
            scores.append(.init(bandwidth: width, sumSquaredError: failed == 0 ? loss.value : nil, failed: failed))
        }
        return KernelValidation(scores: scores, bestIndex: bestIndex)
    }
}

extension KernelRegression {
    /// 以廣義交叉驗證選頻寬。每個候選都使用完整樣本，鄰居數包含該位置自己的觀察。
    /// 內插與有任何一點無法估計的候選不參與選擇，同分時保留輸入較早者。
    public func generalizedCrossValidation(_ bandwidths: [LocalBandwidth], kernel: LocalKernel = .gaussian) throws
        -> LocalGCVValidation {
        guard !bandwidths.isEmpty else { throw LocalRegressionError.invalidBandwidth }
        let ranks = try bandwidths.map { try $0.rank(count: count) }
        return LocalGCVValidation(scores: try zip(bandwidths, ranks).map { bandwidth, rank in
            var sums = GCVAccumulator()
            for i in x.indices {
                try Task.checkCancellation()
                let h: Double
                if case .fixed(let width) = bandwidth { h = width }
                else { h = neighborhood(at: x[i], rank: rank ?? 1, excluding: nil).radius }
                guard h > 0 else {
                    sums.failed += 1
                    continue
                }
                guard h.isFinite else { throw LocalRegressionError.numericalFailure }
                // 自己的權重為 1。只累加其他觀察的權重與反應差，殘差和 1 − Hᵢᵢ 都不必以相近的數相減。
                var others = MatrixAccumulator(), contrast = MatrixAccumulator()
                for j in x.indices where j != i {
                    let w = weight(kernel, at: x[i], location: x[j], anchor: x[i], width: h)
                    guard w.isFinite else { throw LocalRegressionError.numericalFailure }
                    if w == 0 { continue }
                    others.add(w)
                    contrast.addProduct(w, y[i] / responseScale - y[j] / responseScale)
                }
                let mass = 1 + others.value
                sums.add(residual: contrast.value / mass * responseScale, leverage: 1 / mass, complement: others.value / mass)
            }
            return try sums.score(bandwidth, count: count)
        })
    }
}
