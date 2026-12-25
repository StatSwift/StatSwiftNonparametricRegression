import Foundation
import StatSwiftMatrixCore
import StatSwiftDistributions

public enum LoessError: Error, Sendable, Equatable {
    /// 穩健配適至少要兩次，第一次不含穩健權重。
    case invalidIterations
    /// 過半的觀察被配適到捨入誤差以內，其他觀察仍有殘差，無法決定穩健尺度。
    case zeroRobustScale
    /// 信賴水準必須大於 0 且小於 1。
    case invalidLevel
    /// 穩健配適不提供信賴區間。
    case robustInterval
    /// 每一點都被完全配適，無法估計殘差標準誤。
    case noResidualDegreesOfFreedom
}

public enum LoessDegree: Int, Sendable, Equatable, CaseIterable {
    case linear=1, quadratic=2
}

public enum LoessFamily: Sendable, Equatable {
    /// 只做一次加權最小平方。
    case gaussian
    /// 以 bisquare 權重重複配適。iterations 是配適總次數，包含第一次。
    case symmetric(iterations:Int = 4)
}

public struct LoessPrediction: Sendable, Equatable {
    public let position, estimate:Double
    /// `residualScale` 為 nil 時沒有標準誤。
    public let standardError:Double?
    /// 局部半徑。span 大於 1 時已含 √span 的放大。
    public let bandwidth:Double
    /// 核權重、先驗權重與穩健權重的乘積為正的筆數。
    public let contributingCount:Int
}

/// 單一預測變數的 LOESS。每個位置都直接求解，不使用 kd 樹內插。
public struct LoessFit: Sendable {
    public let span:Double
    public let degree:LoessDegree
    public let family:LoessFamily
    /// 每個位置的鄰域筆數 q。
    public let neighbors:Int
    /// 依輸入次序排列。
    public let fitted, residuals:[Double]
    /// 最後一次配適使用的 bisquare 權重，不含先驗權重。gaussian 時全為 1。
    public let robustnessWeights:[Double]
    /// tr(L)。L 是第一次配適的平滑矩陣，不含穩健權重。
    public let traceHat:Double
    /// tr(LᵀL)。
    public let equivalentParameters:Double
    /// δ₁=tr((I−L)(I−L)ᵀ)、δ₂=tr(((I−L)(I−L)ᵀ)²)。
    public let oneDelta, twoDelta:Double
    /// 殘差標準誤。每一點都被完全配適，或穩健配適中 ψ′ 的平均不為正時為 nil。
    public let residualScale:Double?
    /// t 區間使用的自由度 δ₁²/δ₂，不取整。每一點都被完全配適時為 nil。
    public let degreesOfFreedom:Double?

    let core:LoessCore
    let prior, finalWeights:[Double]

    /// span 大於 0。小於 1 時取 q=⌊n·span+10⁻⁵⌋ 筆，與 `LocalBandwidth.fraction` 的向上取整不同。
    public init(x:[Double],y:[Double],weights:[Double]?=nil,span:Double=0.75,
                degree:LoessDegree = .quadratic,family:LoessFamily = .gaussian) throws {
        let data=try LocalLinearSmoother(x:x,y:y)
        let n=data.count
        let prior=weights ?? [Double](repeating:1,count:n)
        guard prior.count==n,prior.allSatisfy({ $0.isFinite && $0>0 }) else { throw LocalRegressionError.invalidData }
        guard span.isFinite,span>0 else { throw LocalRegressionError.invalidBandwidth }
        let q=span>=1 ? n : min(n,Int((Double(n)*span+1e-5).rounded(.down)))
        guard q>0 else { throw LocalRegressionError.invalidBandwidth }
        var iterations=1
        if case .symmetric(let total)=family {
            guard total>=2 else { throw LoessError.invalidIterations }
            iterations=total
        }
        let core=LoessCore(data:data,neighbors:q,stretch:max(1,span).squareRoot(),degree:degree)
        let rows=try core.rows(prior)
        let trace=try core.traces(rows)
        var centered=core.apply(rows,data.y)
        var robust=[Double](repeating:1,count:n),combined=prior
        // 殘差小於此值時無法與捨入誤差區分。
        let noise=64*Double.ulpOfOne*(y.map { abs($0) }.max() ?? 0)
        for _ in 1..<iterations {
            robust=try Self.bisquare(zip(data.y,centered).map { $0-$1 },noise:noise)
            combined=zip(prior,robust).map { $0*$1 }
            centered=core.apply(try core.rows(combined),data.y)
        }
        let r=zip(data.y,centered).map { $0-$1 }
        let fit=centered.map { $0+data.y0 }
        guard fit.allSatisfy(\.isFinite),r.allSatisfy(\.isFinite) else { throw LocalRegressionError.numericalFailure }

        var scale:Double?,df:Double?
        if trace.one>Double(n)*Double.ulpOfOne {
            var final:[Double]?=r
            if iterations>1 {
                final=try Self.pseudovalues(fit:centered,residuals:r,prior:prior,robust:robust,noise:noise)
                    .map { pseudo in zip(pseudo,core.apply(rows,pseudo)).map { $0-$1 } }
            }
            if let final {
                var sum=MatrixAccumulator()
                for i in final.indices { sum.addProduct(prior[i]*final[i],final[i]) }
                let s=(sum.value/trace.one).squareRoot()
                guard s.isFinite else { throw LocalRegressionError.numericalFailure }
                scale=s
            }
            let d=trace.one*trace.one/trace.two
            guard d.isFinite else { throw LocalRegressionError.numericalFailure }
            df=d
        }
        self.span=span; self.degree=degree; self.family=family; neighbors=q
        fitted=fit; residuals=r; robustnessWeights=robust
        traceHat=trace.hat; equivalentParameters=trace.squared; oneDelta=trace.one; twoDelta=trace.two
        residualScale=scale; degreesOfFreedom=df
        self.core=core; self.prior=prior; finalWeights=combined
    }

    /// 可以在資料範圍外求值，此時沿用最近 q 筆的局部多項式。
    public func predict(at point:Double) throws -> LoessPrediction {
        guard point.isFinite else { throw LocalRegressionError.invalidData }
        let row=try core.row(at:point,finalWeights)
        let estimate=core.dot(row,core.data.y)+core.data.y0
        var error:Double?
        if let residualScale {
            var sum=MatrixAccumulator()
            for (k,l) in row.values.enumerated() {
                sum.addProduct(l/prior[core.order[row.start+k]],l)
            }
            let e=residualScale*sum.value.squareRoot()
            guard e.isFinite else { throw LocalRegressionError.numericalFailure }
            error=e
        }
        guard estimate.isFinite else { throw LocalRegressionError.numericalFailure }
        return .init(position:point,estimate:estimate,standardError:error,bandwidth:row.bandwidth,
                     contributingCount:row.contributors)
    }

    public func predict(at grid:[Double]) throws -> [LoessPrediction] {
        try grid.map { t in
            try Task.checkCancellation()
            return try predict(at:t)
        }
    }

    /// 平均反應的逐點信賴區間，使用自由度 δ₁²/δ₂ 的 t 分位數。只有 `.gaussian` 配適可用。
    public func confidenceInterval(at point:Double,level:Double=0.95) throws -> ClosedRange<Double> {
        try interval(at:point,quantile:criticalT(level))
    }

    /// 每個位置各自的信賴區間，不是整條曲線的同時信賴帶。
    public func confidenceInterval(at grid:[Double],level:Double=0.95) throws -> [ClosedRange<Double>] {
        let t=try criticalT(level)
        return try grid.map { point in
            try Task.checkCancellation()
            return try interval(at:point,quantile:t)
        }
    }

    private func criticalT(_ level:Double) throws -> Double {
        guard level>0,level<1 else { throw LoessError.invalidLevel }
        guard family == .gaussian else { throw LoessError.robustInterval }
        guard let degreesOfFreedom else { throw LoessError.noResidualDegreesOfFreedom }
        return try ContinuousDistribution.studentT(degreesOfFreedom:degreesOfFreedom)
            .quantile((1-level)/2,upperTail:true)
    }

    private func interval(at point:Double,quantile t:Double) throws -> ClosedRange<Double> {
        let p=try predict(at:point)
        guard let error=p.standardError else { throw LoessError.noResidualDegreesOfFreedom }
        let low=p.estimate.addingProduct(-t,error),high=p.estimate.addingProduct(t,error)
        guard low.isFinite,high.isFinite,low<=high else { throw LocalRegressionError.numericalFailure }
        return low...high
    }

    static func median(_ values:[Double]) -> Double {
        let v=values.sorted(),m=v.count/2
        return v.count%2==1 ? v[m] : v[m-1]+(v[m]-v[m-1])/2
    }

    /// c=6·median|r|。|r| 不超過 0.001c 時權重為 1，超過 0.999c 時為 0，其他為 (1−(r/c)²)²。
    static func bisquare(_ residuals:[Double],noise:Double) throws -> [Double] {
        let size=residuals.map { abs($0) },middle=median(size)
        guard middle.isFinite else { throw LocalRegressionError.numericalFailure }
        if middle<=noise {
            guard size.allSatisfy({ $0<=noise }) else { throw LoessError.zeroRobustScale }
            return size.map { _ in 1 }
        }
        let c=6*middle
        return size.map { r in
            if r>0.999*c { return 0 }
            if r<=0.001*c { return 1 }
            let u=r/c,v=1-u*u
            return v*v
        }
    }

    /// 穩健配適的殘差標準誤由虛擬值 ŷ+ρ·r/mean(ψ′) 再做一次不含穩健權重的配適求得。
    /// ψ′ 的平均不為正時這個估計沒有意義，回傳 nil。
    static func pseudovalues(fit:[Double],residuals:[Double],prior:[Double],robust:[Double],
                             noise:Double) throws -> [Double]? {
        let size=residuals.indices.map { abs(residuals[$0])*prior[$0].squareRoot() }
        let middle=median(size)
        if residuals.allSatisfy({ abs($0)<=noise }) { return zip(fit,residuals).map { $0+$1 } }
        guard middle>noise*(prior.max() ?? 1).squareRoot() else { throw LoessError.zeroRobustScale }
        let c=6*middle
        var sum=MatrixAccumulator()
        for i in size.indices {
            let u=size[i]/c
            // bisquare 的 ψ(r)=r(1−u²)²，導數為 (1−u²)(1−5u²)，√robust 即 1−u²。
            sum.addProduct(1-5*u*u,robust[i].squareRoot())
        }
        guard sum.value.isFinite else { throw LocalRegressionError.numericalFailure }
        guard sum.value>0 else { return nil }
        let factor=Double(size.count)/sum.value
        return fit.indices.map { fit[$0]+factor*robust[$0]*residuals[$0] }
    }
}

/// 平滑矩陣的一列。只保存有正核權重的連續區段，欄位依 x 排序。
struct LoessRow: Sendable {
    let start:Int
    let values:[Double]
    let bandwidth:Double
    let contributors:Int
}

struct LoessCore: Sendable {
    let data:LocalLinearSmoother
    let neighbors:Int
    let stretch:Double
    let degree:LoessDegree
    let order:[Int]
    /// 各相異位置在 order 裡的起點，最後補上總筆數。
    let starts:[Int]

    init(data:LocalLinearSmoother,neighbors:Int,stretch:Double,degree:LoessDegree) {
        self.data=data; self.neighbors=neighbors; self.stretch=stretch; self.degree=degree
        order=data.groups.flatMap(\.rows)
        var s=[0]
        for g in data.groups { s.append(s[s.count-1]+g.rows.count) }
        starts=s
    }

    /// 在每個相異位置求一列，相同位置共用。
    func rows(_ weights:[Double]) throws -> [LoessRow] {
        try data.groups.map { g in
            try Task.checkCancellation()
            return try row(at:g.x,weights)
        }
    }

    func dot(_ row:LoessRow,_ y:[Double]) -> Double {
        var sum=MatrixAccumulator()
        for (k,l) in row.values.enumerated() { sum.addProduct(l,y[order[row.start+k]]) }
        return sum.value
    }

    func apply(_ rows:[LoessRow],_ y:[Double]) -> [Double] {
        var result=[Double](repeating:0,count:data.count)
        for (g,row) in rows.enumerated() {
            let value=dot(row,y)
            for i in data.groups[g].rows { result[i]=value }
        }
        return result
    }

    /// 設計矩陣乘上權重的平方根後做 QR。各欄由前一個正交欄乘以 u 產生，並重複正交化一次。
    /// 查詢位置 u=0 的多項式值隨同樣的行運算更新，因此不必形成交叉乘積矩陣或反矩陣。
    func row(at point:Double,_ weights:[Double]) throws -> LoessRow {
        let d=data.nearestDistance(neighbors,from:point)
        guard d>0 else { throw LocalRegressionError.zeroBandwidth }
        let h=d*stretch
        guard h.isFinite else { throw LocalRegressionError.numericalFailure }
        var first=0,last=data.groups.count
        while first<last,abs(data.groups[first].x-point)>=h { first+=1 }
        while last>first,abs(data.groups[last-1].x-point)>=h { last-=1 }
        let lower=starts[first],upper=starts[last]
        // 權重只差一個倍數時解不變，除以最大值以避免溢位。
        var top=0.0
        for k in lower..<upper { top=max(top,weights[order[k]]) }
        guard top>0 else { throw LocalRegressionError.insufficientSpread }

        var values=[Double](repeating:0,count:upper-lower)
        var u=[Double](),root=[Double](),members=[Int](),contributors=0
        for g in first..<last {
            let position=(data.groups[g].x-point)/h,kernel=LocalKernel.tricube.weight(position)
            var total=MatrixAccumulator()
            for k in starts[g]..<starts[g+1] {
                let w=kernel*(weights[order[k]]/top)
                values[k-lower]=w
                total.add(w)
                if w>0 { contributors+=1 }
            }
            guard total.value>0 else { continue }
            u.append(position); root.append(total.value.squareRoot()); members.append(g)
        }
        guard u.count>degree.rawValue else { throw LocalRegressionError.insufficientSpread }

        var basis=[[Double]](),center=[Double]()
        var column=root,atCenter=1.0
        for j in 0...degree.rawValue {
            if j>0 {
                column=zip(basis[j-1],u).map { $0*$1 }
                atCenter=0
            }
            let before=Self.norm(column)
            for _ in 0..<2 {
                for k in basis.indices {
                    var p=MatrixAccumulator()
                    for i in column.indices { p.addProduct(basis[k][i],column[i]) }
                    let projection=p.value
                    for i in column.indices { column[i]=column[i].addingProduct(-projection,basis[k][i]) }
                    atCenter=atCenter.addingProduct(-projection,center[k])
                }
            }
            let after=Self.norm(column)
            guard before.isFinite,after.isFinite else { throw LocalRegressionError.numericalFailure }
            guard after>100*Double.ulpOfOne*before else { throw LocalRegressionError.insufficientSpread }
            basis.append(column.map { $0/after })
            center.append(atCenter/after)
        }
        for (i,g) in members.enumerated() {
            var a=MatrixAccumulator()
            for j in basis.indices { a.addProduct(basis[j][i],center[j]) }
            let factor=a.value/root[i]
            for k in starts[g]..<starts[g+1] { values[k-lower]*=factor }
        }
        guard values.allSatisfy(\.isFinite) else { throw LocalRegressionError.numericalFailure }
        return .init(start:lower,values:values,bandwidth:h,contributors:contributors)
    }

    private static func norm(_ v:[Double]) -> Double {
        var s=MatrixAccumulator()
        for a in v { s.addProduct(a,a) }
        return s.value.squareRoot()
    }

    /// 令 M=(I−L)(I−L)ᵀ。對角線直接加總平方，避免接近完全配適時相減。
    func traces(_ rows:[LoessRow]) throws -> (hat:Double,squared:Double,one:Double,two:Double) {
        func entry(_ row:LoessRow,_ column:Int) -> Double {
            let k=column-row.start
            return row.values.indices.contains(k) ? row.values[k] : 0
        }
        var hat=MatrixAccumulator(),squared=MatrixAccumulator(),one=MatrixAccumulator(),two=MatrixAccumulator()
        for g in rows.indices {
            try Task.checkCancellation()
            let a=rows[g]
            for i in starts[g]..<starts[g+1] {
                hat.add(entry(a,i))
                var diagonal=MatrixAccumulator()
                if !a.values.indices.contains(i-a.start) { diagonal.add(1) }
                for (k,l) in a.values.enumerated() {
                    squared.addProduct(l,l)
                    let r=a.start+k==i ? 1-l : l
                    diagonal.addProduct(r,r)
                }
                one.add(diagonal.value)
                two.addProduct(diagonal.value,diagonal.value)
            }
            for h in 0...g {
                let b=rows[h]
                var cross=MatrixAccumulator()
                let low=max(a.start,b.start),high=min(a.start+a.values.count,b.start+b.values.count)
                if low<high { for k in low..<high { cross.addProduct(a.values[k-a.start],b.values[k-b.start]) } }
                for i in starts[g]..<starts[g+1] {
                    for j in starts[h]..<starts[h+1] where j<i {
                        let m=cross.value-entry(a,j)-entry(b,i)
                        two.addProduct(2*m,m)
                    }
                }
            }
        }
        guard hat.value.isFinite,squared.value.isFinite,one.value.isFinite,two.value.isFinite
        else { throw LocalRegressionError.numericalFailure }
        return (hat.value,squared.value,one.value,two.value)
    }
}
