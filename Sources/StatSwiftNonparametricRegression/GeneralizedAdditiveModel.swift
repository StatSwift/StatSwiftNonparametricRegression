import Foundation
import StatSwiftMatrixCore
import StatSwiftDistributions

public enum GAMError: Error, Sendable, Equatable {
    /// 沒有平滑項、長度不一致、有非有限值，或權重不為正。
    case invalidData
    /// 反應不符合分配，例如 poisson 的負數或非整數。
    case invalidResponse
    /// 節點少於 3 個，或沒有嚴格遞增。
    case invalidKnots
    /// 相異位置少於節點數，或少於 3 個。
    case tooFewPositions
    /// 觀察筆數少於係數個數。
    case tooFewObservations
    /// 設計矩陣的欄線性相依，例如兩個平滑項使用相同的自變數。
    case notIdentifiable
    /// 指定的平滑參數個數不對，或不是非負的有限值。
    case invalidSmoothingParameters
    /// 反應恰好落在模型上，殘差只剩捨入誤差，無法選平滑參數。
    case exactFit
    /// 迭代再加權最小平方不收斂，例如邏輯斯模型的資料可以完全分開。
    case notConverged
    /// 平滑參數的搜尋沒有收斂。
    case smoothingNotConverged
    /// 信賴水準必須大於 0 且小於 1。
    case invalidLevel
    /// 沒有殘差自由度，無法估計誤差變異。
    case noResidualDegreesOfFreedom
    /// 預測點的自變數個數與模型不同，或有非有限值。
    case invalidPoint
    case numericalFailure
}

/// 反應的分配，一律使用標準連結。
public enum GAMFamily: Sendable, Equatable, CaseIterable {
    /// 常態，恆等連結，變異數為 φ/權重。
    case gaussian
    /// 二項，logit 連結。反應是成功比例，權重是試驗次數。
    case binomial
    /// 卜瓦松，log 連結。
    case poisson
}

/// 選擇平滑參數的準則。
public enum GAMCriterion: Sendable, Equatable, CaseIterable {
    /// 限制概似。gaussian 是精確的，其他分配用 Laplace 近似。
    case restrictedLikelihood
    /// 預測誤差。gaussian 用 GCV，binomial 與 poisson 的尺度已知，用 UBRE。
    case predictionError
}

public enum GAMSmoothing: Sendable, Equatable {
    case automatic(GAMCriterion)
    /// 每個平滑項的 λ，依平滑項的次序。0 表示不懲罰。
    case fixed([Double])
}

/// 一個自變數的平滑項。
public struct GAMSmooth: Sendable, Equatable {
    public let x:[Double]
    public let knots:SplineKnots

    public init(_ x:[Double],knots:SplineKnots = .count(10)) { self.x=x; self.knots=knots }
}

/// 一個預測點。自變數的次序與建立模型時相同。
public struct GAMPoint: Sendable, Equatable {
    public let smooths,linear:[Double]
    public let offset:Double

    public init(smooths:[Double],linear:[Double]=[],offset:Double=0) {
        self.smooths=smooths; self.linear=linear; self.offset=offset
    }
}

public struct GAMPrediction: Sendable, Equatable {
    /// 線性預測值，含 offset。
    public let linearPredictor:Double
    /// 線性預測值的標準誤。沒有殘差自由度時為 nil。
    public let standardError:Double?
    /// 反應的平均。
    public let mean:Double
}

/// 一個平滑項在一個位置的貢獻，以觀察位置的平均為零。
public struct GAMEffect: Sendable, Equatable {
    public let position,estimate:Double
    public let standardError:Double?
}

public struct GAMSmoothResult: Sendable, Equatable {
    public let knots:[Double]
    /// λ，懲罰是 λ∫f″²，以自變數原本的單位計算。
    public let smoothingParameter:Double
    /// 這一項的有效自由度，介於 1 與節點數減 1。等於 1 時是直線。
    public let effectiveDegreesOfFreedom:Double
    /// λ 停在搜尋範圍的邊界。
    public let atSearchLimit:Bool
}

/// 廣義加成模型 g(E y)=α+Σγₗzₗ+Σfⱼ(xⱼ)。每個 fⱼ 是懲罰的自然三次樣條。
public struct GAMFit: Sendable {
    public let family:GAMFamily
    public let smoothing:GAMSmoothing
    public let intercept:Double
    public let interceptStandardError:Double?
    /// 線性項的係數，次序與輸入相同。
    public let linearCoefficients:[Double]
    public let linearStandardErrors:[Double]?
    public let smooths:[GAMSmoothResult]
    /// 反應尺度的配適值與線性預測值。
    public let fitted,linearPredictor:[Double]
    /// 模型的總有效自由度 tr(F)。
    public let effectiveDegreesOfFreedom:Double
    /// n−tr(F)。
    public let residualDegreesOfFreedom:Double
    /// gaussian 時是加權殘差平方和。
    public let deviance:Double
    /// gaussian 為離差除以殘差自由度，沒有殘差自由度時為 nil。其他分配固定為 1。
    public let scale:Double?
    /// 選定平滑參數處的準則值。`.fixed` 時為 nil。
    public let score:Double?

    private let bases:[CubicSplineBasis]
    private let constraints:[SumToZero]
    private let blocks:[GAMBlock]
    private let beta:[Double]
    private let inverse:ColumnMatrix

    /// linear 的每個元素是一欄數值自變數。weights 對 binomial 是試驗次數，對其他分配是先驗權重。
    public init(y:[Double],smooths:[GAMSmooth],linear:[[Double]]=[],family:GAMFamily = .gaussian,
                weights:[Double]?=nil,offset:[Double]?=nil,
                smoothing:GAMSmoothing = .automatic(.restrictedLikelihood)) throws {
        let n=y.count
        let w=weights ?? [Double](repeating:1,count:n),o=offset ?? [Double](repeating:0,count:n)
        let columns=linear+smooths.map(\.x)+[y,w,o]
        guard n>0,!smooths.isEmpty,columns.allSatisfy({ $0.count==n && $0.allSatisfy(\.isFinite) }),
              w.allSatisfy({ $0>0 }) else { throw GAMError.invalidData }
        try Self.check(y,w,family)
        if case .fixed(let given)=smoothing {
            guard given.count==smooths.count,given.allSatisfy({ $0.isFinite && $0>=0 })
            else { throw GAMError.invalidSmoothingParameters }
        }

        let bases=try smooths.map { try CubicSplineBasis(x:$0.x,knots:$0.knots) }
        let p=1+linear.count+bases.reduce(0) { $0+$1.count-1 }
        guard p<=n else { throw GAMError.tooFewObservations }
        var design=ColumnMatrix(rows:n,columns:p)
        for i in 0..<n {
            design[i,0]=1
            for (j,z) in linear.enumerated() { design[i,1+j]=z[i] }
        }
        var constraints=[SumToZero](),blocks=[GAMBlock](),start=1+linear.count
        for (smooth,basis) in zip(smooths,bases) {
            try Task.checkCancellation()
            let rows=smooth.x.map(basis.row(at:))
            let sums=(0..<basis.count).map { j in
                var s=MatrixAccumulator()
                for r in rows { s.add(r[j]) }
                return s.value
            }
            let z=SumToZero(sums),width=basis.count-1
            for (i,r) in rows.enumerated() {
                for (k,v) in z.reduce(r).enumerated() { design[i,start+k]=v }
            }
            let root=basis.penaltyRoot.map(z.reduce)
            var turned=ColumnMatrix(rows:width,columns:root.count)
            for (r,row) in root.enumerated() { for k in 0..<width { turned[k,r]=row[k] } }
            let determinant=TriangularForm(turned,[Double](repeating:0,count:width)).logDeterminant
            blocks.append(.init(start:start,width:width,root:root,logDeterminant:determinant))
            constraints.append(z)
            start+=width
        }
        guard design.values.allSatisfy(\.isFinite),blocks.allSatisfy({ $0.logDeterminant.isFinite })
        else { throw GAMError.numericalFailure }

        let problem=try GAMProblem(family:family,y:y,weights:w,offset:o,design:design,blocks:blocks)
        let state:GAMState
        switch smoothing {
        case .automatic(let criterion): state=try problem.select(criterion)
        case .fixed(let lambda):
            guard let s=try problem.evaluate(lambda,from:nil,criterion:nil) else { throw GAMError.notConverged }
            guard s.smallestPivot>problem.dependence else {
                let extreme=zip(lambda,problem.blocks).contains { $0>$1.reference*exp(GAMProblem.upper) }
                throw extreme ? GAMError.numericalFailure : .notIdentifiable
            }
            state=s
        }

        let free=Double(n)-state.effectiveParameters
        var scale:Double?=1
        if !family.knownScale { scale=free>GCVAccumulator.interpolation*Double(n) ? state.deviance/free : nil }
        let mean=state.eta.map(family.mean)
        guard mean.allSatisfy(\.isFinite),scale?.isFinite ?? true else { throw GAMError.numericalFailure }

        self.family=family; self.smoothing=smoothing
        self.bases=bases; self.constraints=constraints; self.blocks=problem.blocks
        beta=state.beta; inverse=state.inverse
        fitted=mean; linearPredictor=state.eta
        effectiveDegreesOfFreedom=state.effectiveParameters; residualDegreesOfFreedom=free
        deviance=state.deviance; self.scale=scale; score=state.score
        intercept=beta[0]; linearCoefficients=Array(beta[1..<(1+linear.count)])
        let errors=scale.map { s in
            (0...linear.count).map { j in (s*(j..<p).reduce(0) { $0+state.inverse[j,$1]*state.inverse[j,$1] }).squareRoot() }
        }
        interceptStandardError=errors?[0]; linearStandardErrors=errors.map { Array($0.dropFirst()) }
        var automatic=false
        if case .automatic=smoothing { automatic=true }
        self.smooths=problem.blocks.indices.map { j in
            let b=problem.blocks[j],place=log(state.lambda[j]/b.reference)
            return .init(knots:bases[j].knots,smoothingParameter:state.lambda[j],
                         effectiveDegreesOfFreedom:Double(b.width)-state.shrinkage[j],
                         atSearchLimit:automatic && (place<GAMProblem.lower+1e-6 || place>GAMProblem.upper-1e-6))
        }
    }

    private static func check(_ y:[Double],_ w:[Double],_ family:GAMFamily) throws {
        func whole(_ v:Double) -> Bool { abs(v-v.rounded())<=1e-7*max(1,abs(v)) }
        let valid:Bool
        switch family {
        case .gaussian: valid=true
        case .poisson: valid=y.allSatisfy { $0>=0 && whole($0) }
        case .binomial: valid=zip(y,w).allSatisfy { y,w in y>=0 && y<=1 && whole(w) && whole(w*y) }
        }
        guard valid else { throw GAMError.invalidResponse }
    }

    private func standardError(_ row:[(Int,Double)]) -> Double? {
        guard let scale else { return nil }
        var sum=MatrixAccumulator()
        for c in 0..<inverse.columns {
            var s=0.0
            for (j,v) in row where j<=c { s=s.addingProduct(v,inverse[j,c]) }
            sum.addProduct(s,s)
        }
        return (scale*sum.value).squareRoot()
    }

    private func entries(_ smooth:Int,_ x:Double) -> [(Int,Double)] {
        constraints[smooth].reduce(bases[smooth].row(at:x)).enumerated().map { (blocks[smooth].start+$0,$1) }
    }

    private func value(_ row:[(Int,Double)]) -> Double {
        var s=MatrixAccumulator()
        for (j,v) in row { s.addProduct(v,beta[j]) }
        return s.value
    }

    /// 可以在資料範圍外求值，此時每個平滑項沿最外側節點的切線延伸。
    public func predict(at point:GAMPoint) throws -> GAMPrediction {
        guard point.smooths.count==smooths.count,point.linear.count==linearCoefficients.count,point.offset.isFinite,
              (point.smooths+point.linear).allSatisfy(\.isFinite) else { throw GAMError.invalidPoint }
        var row=[(0,1.0)]+point.linear.enumerated().map { (1+$0,$1) }
        for (j,x) in point.smooths.enumerated() { row+=entries(j,x) }
        let eta=value(row)+point.offset,error=standardError(row),mean=family.mean(eta)
        guard eta.isFinite,mean.isFinite,error?.isFinite ?? true else { throw GAMError.numericalFailure }
        return .init(linearPredictor:eta,standardError:error,mean:mean)
    }

    public func predict(at points:[GAMPoint]) throws -> [GAMPrediction] {
        try points.map { p in
            try Task.checkCancellation()
            return try predict(at:p)
        }
    }

    /// 反應平均的逐點區間。先在線性預測值的尺度計算，再轉換兩端。
    public func confidenceInterval(at point:GAMPoint,level:Double=0.95) throws -> ClosedRange<Double> {
        let c=try critical(level),p=try predict(at:point)
        let r=try Self.range(p.linearPredictor,p.standardError,c)
        let low=family.mean(r.lowerBound),high=family.mean(r.upperBound)
        guard low.isFinite,high.isFinite,low<=high else { throw GAMError.numericalFailure }
        return low...high
    }

    /// 第 index 個平滑項在 x 的貢獻，在線性預測值的尺度。標準誤不含截距的不確定性。
    public func effect(ofSmooth index:Int,at x:Double) throws -> GAMEffect {
        guard smooths.indices.contains(index),x.isFinite else { throw GAMError.invalidPoint }
        let row=entries(index,x),estimate=value(row),error=standardError(row)
        guard estimate.isFinite,error?.isFinite ?? true else { throw GAMError.numericalFailure }
        return .init(position:x,estimate:estimate,standardError:error)
    }

    /// 平滑項貢獻的逐點區間。
    public func effectInterval(ofSmooth index:Int,at x:Double,level:Double=0.95) throws -> ClosedRange<Double> {
        let c=try critical(level),e=try effect(ofSmooth:index,at:x)
        return try Self.range(e.estimate,e.standardError,c)
    }

    /// gaussian 用自由度 n−tr(F) 的 t 分位數，尺度已知的分配用常態分位數。
    private func critical(_ level:Double) throws -> Double {
        guard level>0,level<1 else { throw GAMError.invalidLevel }
        guard scale != nil else { throw GAMError.noResidualDegreesOfFreedom }
        let law:ContinuousDistribution=family.knownScale ? .normal() : .studentT(degreesOfFreedom:residualDegreesOfFreedom)
        return try law.quantile((1-level)/2,upperTail:true)
    }

    private static func range(_ estimate:Double,_ error:Double?,_ c:Double) throws -> ClosedRange<Double> {
        guard let error else { throw GAMError.noResidualDegreesOfFreedom }
        let low=estimate.addingProduct(-c,error),high=estimate.addingProduct(c,error)
        guard low.isFinite,high.isFinite,low<=high else { throw GAMError.numericalFailure }
        return low...high
    }
}
