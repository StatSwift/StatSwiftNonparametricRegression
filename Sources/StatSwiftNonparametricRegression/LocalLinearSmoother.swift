import Foundation
import StatSwiftMatrixCore

public enum LocalRegressionError: Error, Sendable, Equatable {
    case invalidData, invalidBandwidth, zeroBandwidth, insufficientSpread, numericalFailure
}

public enum LocalKernel: Sendable, Equatable, CaseIterable {
    /// 標準差等於頻寬，使用全部有限觀察。
    case gaussian
    /// 距離不超過頻寬的觀察等權，納入邊界。
    case uniform
    /// |u|<1 時權重為 (1−|u|³)³，其他為零。
    case tricube

    /// 高斯核以最近一點的距離 minimum 為基準，避免全部權重同時下溢。其他核不使用 minimum。
    func weight(_ u:Double,minimum:Double=0) -> Double {
        switch self {
        case .uniform: return abs(u)<=1 ? 1:0
        case .tricube:
            guard abs(u)<1 else { return 0 }
            let v=1-abs(u)*u*u
            return v*v*v
        case .gaussian:
            if abs(u)==minimum { return 1 }
            return exp(-0.5*(abs(u)-minimum)*(abs(u)+minimum))
        }
    }
}

public enum LocalBandwidth: Sendable, Equatable {
    case fixed(Double)
    case nearest(Int)
    /// 對當次訓練集的筆數乘以 f 後向上取整，使用第 k 小的絕對距離。
    case fraction(Double)

    func rank(count:Int) throws -> Int? {
        switch self {
        case .fixed(let h):
            guard h.isFinite,h>0 else { throw LocalRegressionError.invalidBandwidth }
            return nil
        case .nearest(let k):
            guard k>0,k<=count else { throw LocalRegressionError.invalidBandwidth }
            return k
        case .fraction(let f):
            guard f>0,f<=1 else { throw LocalRegressionError.invalidBandwidth }
            let k=max(1,Int(ceil(f*Double(count))))
            return k>1 && Double(k-1)/Double(count)>=f ? k-1:k
        }
    }
}

public struct LocalLinearEstimate: Sendable, Equatable {
    public let position, estimate, slope, bandwidth:Double
    public let contributingCount:Int
    /// 核權重的 Kish 有效筆數。這與局部迴歸平滑矩陣的自由度不同。
    public let effectiveCount:Double
    let centerValue, unitLeverage:Double
}

struct ObservationGroup: Sendable {
    let x:Double
    let rows:[Int]
    let sum:Double
}

public struct LocalLinearSmoother: Sendable {
    public let count:Int
    public var distinctPositions:Int { groups.count }
    let groups:[ObservationGroup]
    let y0:Double
    let y:[Double]
    let x:[Double]

    public init(x:[Double],y:[Double]) throws {
        guard x.count==y.count,x.count>=2,x.allSatisfy(\.isFinite),y.allSatisfy(\.isFinite)
        else { throw LocalRegressionError.invalidData }
        let order=x.indices.sorted { x[$0]<x[$1] }
        let anchor=y[order[x.count/2]]
        let v=y.map { $0-anchor }
        guard v.allSatisfy(\.isFinite) else { throw LocalRegressionError.numericalFailure }
        var start=0,g=[ObservationGroup]()
        while start<x.count {
            let u=x[order[start]]
            var sum=MatrixAccumulator(),end=start
            while end<x.count,x[order[end]]==u {
                sum.add(v[order[end]])
                end+=1
            }
            guard sum.value.isFinite else { throw LocalRegressionError.numericalFailure }
            g.append(.init(x:u,rows:Array(order[start..<end]),sum:sum.value))
            start=end
        }
        count=x.count; groups=g; y0=anchor; self.y=v; self.x=x
    }

    public func fit(at point:Double,bandwidth:LocalBandwidth,kernel:LocalKernel = .gaussian,
                    excluding row:Int?=nil) throws -> LocalLinearEstimate {
        guard point.isFinite,row.map(x.indices.contains) != false else { throw LocalRegressionError.invalidData }
        let h:Double
        if let k=try bandwidth.rank(count:count-(row==nil ? 0:1)) {
            h=nearestDistance(k,from:point,excluding:row)
        } else if case .fixed(let width)=bandwidth { h=width }
        else { throw LocalRegressionError.invalidBandwidth }
        return try local(point,h,kernel,row)
    }

    public func fit(at grid:[Double],bandwidth:LocalBandwidth,kernel:LocalKernel = .gaussian) throws
        -> [LocalLinearEstimate] {
        try grid.map { t in
            try Task.checkCancellation()
            return try fit(at:t,bandwidth:bandwidth,kernel:kernel)
        }
    }

    /// 第 k 小的絕對距離，並列者各算一筆。
    func nearestDistance(_ k:Int,from point:Double,excluding row:Int?=nil) -> Double {
        x.indices.compactMap { i in i==row ? nil : abs(x[i]-point) }.sorted()[k-1]
    }

    /// 權重以查詢位置為中心，距離除以頻寬。相同位置只需求一次核函數。
    func local(_ point:Double,_ h:Double,_ kernel:LocalKernel,_ omitted:Int?=nil,
               centeredAtObservation:Bool=false) throws -> LocalLinearEstimate {
        guard h>0 else { throw LocalRegressionError.zeroBandwidth }
        guard h.isFinite else { throw LocalRegressionError.numericalFailure }
        let skip=omitted.map { x[$0] }
        let n=groups.count
        var minimum=0.0
        if kernel == .gaussian && !centeredAtObservation {
            minimum=Double.infinity
            for g in groups where skip != g.x || g.rows.count>1 {
                minimum=min(minimum,abs(g.x-point)/h)
            }
            guard minimum.isFinite else { throw LocalRegressionError.numericalFailure }
        }
        func contribution(_ g:ObservationGroup) -> (Double,Double) {
            if let omitted, skip==g.x {
                var z=MatrixAccumulator()
                for i in g.rows where i != omitted { z.add(y[i]) }
                return (Double(g.rows.count-1),z.value)
            }
            return (Double(g.rows.count),g.sum)
        }
        var s=MatrixAccumulator(),su=MatrixAccumulator(),suu=MatrixAccumulator()
        var sy=MatrixAccumulator(),suy=MatrixAccumulator(),ssw=MatrixAccumulator()
        var contributors=0,distinct=0
        for j in 0..<n {
            let g=groups[j]
            let u=(g.x-point)/h
            let w=kernel.weight(u,minimum:minimum)
            if w==0 { continue }
            let (c,z)=contribution(g)
            if c==0 { continue }
            contributors+=Int(c); distinct+=1
            let total=c*w,wu=w*u
            s.add(total); su.addProduct(total,u); suu.addProduct(total*u,u)
            sy.addProduct(w,z); suy.addProduct(wu,z); ssw.addProduct(total,w)
        }
        guard distinct>1,s.value>0 else { throw LocalRegressionError.insufficientSpread }
        let avgX=su.value/s.value,avgY=sy.value/s.value
        var xx=suu.value.addingProduct(-avgX,su.value)
        var xy=suy.value.addingProduct(-avgX,sy.value)
        if xx<=1e-6*suu.value || abs(xy)<=1e-6*abs(suy.value) {
            // 座標過於集中或兩個乘積接近時，第二趟直接加總中心化乘積。
            var a=MatrixAccumulator(),b=MatrixAccumulator()
            for g in groups {
                let u=(g.x-point)/h,w=kernel.weight(u,minimum:minimum)
                if w==0 { continue }
                let (c,z)=contribution(g)
                let d=u-avgX
                a.addProduct(w*c*d,d)
                b.addProduct(w*d,z.addingProduct(-c,avgY))
            }
            xx=a.value;xy=b.value
        }
        guard xx>0 else { throw LocalRegressionError.insufficientSpread }
        let slope=xy/xx
        let center=avgY.addingProduct(-avgX,slope)
        let estimate=center+y0, derivative=slope/h
        let kish=s.value*s.value/ssw.value
        guard estimate.isFinite,derivative.isFinite,kish.isFinite else { throw LocalRegressionError.numericalFailure }
        let influence=1/s.value+avgX*avgX/xx
        return .init(position:point,estimate:estimate,slope:derivative,bandwidth:h,contributingCount:contributors,
                     effectiveCount:kish,centerValue:center,unitLeverage:influence)
    }
}
