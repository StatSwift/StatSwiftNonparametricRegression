import Foundation
import StatSwiftMatrixCore

/// 局部直線的截距與原尺度斜率，依此順序排列的二階共變異矩陣。
public struct LocalLinearCovariance: Sendable, Equatable {
    public let interceptVariance, interceptSlopeCovariance, slopeVariance: Double
    public var interceptStandardError: Double { interceptVariance.squareRoot() }
    public var slopeStandardError: Double { slopeVariance.squareRoot() }
}

public struct LocalLinearWeights: Sendable, Equatable {
    public let fit: LocalLinearEstimate
    /// 與原始觀察的列序相同。排除列或核權重為零者的係數為零。
    public let intercept, slope: [Double]

    /// 固定設計、頻寬及獨立同方差誤差下的條件共變異數。
    public func covariance(noiseVariance: Double) throws -> LocalLinearCovariance {
        try covariance(independentVariances: Array(repeating: noiseVariance, count: slope.count))
    }

    /// 允許各列有不同的已知變異數，列與列之間須獨立。
    public func covariance(independentVariances v: [Double]) throws -> LocalLinearCovariance {
        guard v.count == intercept.count, v.allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw LocalRegressionError.invalidData
        }
        var aa = MatrixAccumulator(), ab = MatrixAccumulator(), bb = MatrixAccumulator()
        for i in v.indices {
            let s = v[i].squareRoot(), a = s * intercept[i], b = s * slope[i]
            aa.addProduct(a, a)
            ab.addProduct(a, b)
            bb.addProduct(b, b)
        }
        guard aa.value.isFinite, ab.value.isFinite, bb.value.isFinite else {
            throw LocalRegressionError.numericalFailure
        }
        return .init(interceptVariance: aa.value, interceptSlopeCovariance: ab.value, slopeVariance: bb.value)
    }
}

extension LocalLinearSmoother {
    /// 與 fit 使用同一頻寬及核規則，另回傳截距與斜率對每筆反應的線性係數。
    public func equivalentWeights(at point: Double, bandwidth: LocalBandwidth,
                                  kernel: LocalKernel = .gaussian, excluding row: Int? = nil) throws
        -> LocalLinearWeights {
        let model = try fit(at: point, bandwidth: bandwidth, kernel: kernel, excluding: row)
        let u = x.map { ($0 - point) / model.bandwidth }
        var minimum = 0.0
        if kernel == .gaussian {
            minimum = .infinity
            for i in u.indices where i != row { minimum = min(minimum, abs(u[i])) }
        }
        var w = [Double](repeating: 0, count: count)
        var mass = MatrixAccumulator(), first = MatrixAccumulator()
        for i in u.indices where i != row {
            w[i] = kernel.weight(u[i], minimum: minimum)
            if w[i] == 0 { continue }
            mass.add(w[i])
            first.addProduct(w[i], u[i])
        }
        let center = first.value / mass.value
        var spread = MatrixAccumulator()
        for i in u.indices where w[i] > 0 {
            let d = u[i] - center
            spread.addProduct(w[i] * d, d)
        }
        guard spread.value.isFinite, spread.value > 0 else { throw LocalRegressionError.numericalFailure }
        var a = [Double](repeating: 0, count: count), b = a
        for i in u.indices where w[i] > 0 {
            let scaledSlope = w[i] * (u[i] - center) / spread.value
            a[i] = (w[i] / mass.value).addingProduct(-center, scaledSlope)
            b[i] = scaledSlope / model.bandwidth
            guard a[i].isFinite, b[i].isFinite else { throw LocalRegressionError.numericalFailure }
        }
        return LocalLinearWeights(fit: model, intercept: a, slope: b)
    }
}

/// 固定設計、固定頻寬規則的平滑矩陣診斷。未修改 GCV 的分母。
public struct LocalResidualDiagnostics: Sendable, Equatable {
    public let trace, squaredFrobeniusNorm, residualDegreesOfFreedom, sumSquaredError: Double
    /// RSS / ‖I − H‖²。近乎內插時為 nil。
    public let noiseVariance: Double?
}

public enum LocalSmoothingMethod: Sendable, Equatable {
    case kernel, localLinear

    /// 只保留一列係數，避免儲存完整的 n × n 矩陣。
    public func residualDiagnostics(x: [Double], y: [Double], bandwidth: LocalBandwidth,
                                    kernel: LocalKernel = .gaussian) throws -> LocalResidualDiagnostics {
        let row: (Double) throws -> [Double]
        switch self {
        case .localLinear:
            let linear = try LocalLinearSmoother(x: x, y: y)
            row = { try linear.equivalentWeights(at: $0, bandwidth: bandwidth, kernel: kernel).intercept }
        case .kernel:
            let constant = try KernelRegression(x: x, y: y)
            row = { point in
                let h = try constant.fit(at: point, bandwidth: bandwidth, kernel: kernel).bandwidth
                // 每筆查詢位置本身都是觀察，最大的核權重為 1。
                var sum = MatrixAccumulator()
                var weights = x.map { location -> Double in
                    let distance = abs(location - point)
                    if kernel == .uniform { return distance <= h ? 1 : 0 }
                    if kernel == .tricube {
                        guard distance < h else { return 0 }
                        let t = distance / h, v = (h - distance) / h * (1 + t + t * t)
                        return v * v * v
                    }
                    let t = distance.isFinite ? distance / h : abs(location / h - point / h)
                    return kernel.weight(t)
                }
                for w in weights { sum.add(w) }
                for i in weights.indices { weights[i] /= sum.value }
                return weights
            }
        }
        var trace = MatrixAccumulator(), squared = MatrixAccumulator()
        var freedom = MatrixAccumulator(), loss = MatrixAccumulator()
        for i in x.indices {
            try Task.checkCancellation()
            let weights = try row(x[i])
            trace.add(weights[i])
            // 由 sum(hᵢⱼ)=1 累加非對角項。接近內插時，避免相近的數相減。
            var complement = MatrixAccumulator(), residual = MatrixAccumulator()
            for j in x.indices {
                let a = weights[j]
                squared.addProduct(a, a)
                if i == j || a == 0 { continue }
                freedom.addProduct(a, a)
                complement.add(a)
                residual.addProduct(a, y[i] - y[j])
            }
            freedom.addProduct(complement.value, complement.value)
            loss.addProduct(residual.value, residual.value)
        }
        let df = freedom.value
        let variance: Double? = df > Double(x.count) * Double.ulpOfOne ? loss.value / df : nil
        guard [df, loss.value, trace.value, squared.value, variance ?? 0].allSatisfy(\.isFinite)
        else { throw LocalRegressionError.numericalFailure }
        return .init(trace: trace.value, squaredFrobeniusNorm: squared.value,
                     residualDegreesOfFreedom: df, sumSquaredError: loss.value, noiseVariance: variance)
    }
}
