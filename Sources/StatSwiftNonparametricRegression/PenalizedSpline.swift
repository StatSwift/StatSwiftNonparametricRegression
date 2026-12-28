import Foundation

/// 單一自變數的懲罰三次迴歸樣條，最小化 Σwᵢ(yᵢ−f(xᵢ))²+λ∫f″²。
/// 節點為 `.everyPosition` 時就是平滑樣條。
public struct PenalizedSplineFit: Sendable {
    /// 相同的模型，以截距加上一個置中的平滑項表示。
    public let model:GAMFit

    public var knots:[Double] { model.smooths[0].knots }
    /// λ，以 x 原本的單位計算。
    public var smoothingParameter:Double { model.smooths[0].smoothingParameter }
    /// 平滑矩陣的跡，含截距。
    public var effectiveDegreesOfFreedom:Double { model.effectiveDegreesOfFreedom }
    public var fitted:[Double] { model.fitted }
    /// 誤差變異的估計 Σwᵢeᵢ²/(n−tr)。沒有殘差自由度時為 nil。
    public var residualVariance:Double? { model.scale }

    public init(x:[Double],y:[Double],weights:[Double]?=nil,knots:SplineKnots = .count(10),
                smoothing:GAMSmoothing = .automatic(.restrictedLikelihood)) throws {
        model=try GAMFit(y:y,smooths:[GAMSmooth(x,knots:knots)],weights:weights,smoothing:smoothing)
    }

    /// 可以在資料範圍外求值，此時沿最外側節點的切線延伸。
    public func predict(at x:Double) throws -> GAMPrediction { try model.predict(at:GAMPoint(smooths:[x])) }

    public func predict(at grid:[Double]) throws -> [GAMPrediction] {
        try model.predict(at:grid.map { GAMPoint(smooths:[$0]) })
    }

    /// 曲線的逐點區間，不是整條曲線的同時信賴帶。
    public func confidenceInterval(at x:Double,level:Double=0.95) throws -> ClosedRange<Double> {
        try model.confidenceInterval(at:GAMPoint(smooths:[x]),level:level)
    }
}
