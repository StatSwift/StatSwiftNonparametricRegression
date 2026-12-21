import Foundation
import StatSwiftMatrixCore

public struct LocalCVScore: Sendable, Equatable {
    public let bandwidth:LocalBandwidth
    public let sumSquaredError:Double?
    public let failed:Int
}

public struct LocalLinearValidation: Sendable, Equatable {
    public let scores:[LocalCVScore]
    public let bestIndex:Int?
    public var best:LocalCVScore? { bestIndex.map { scores[$0] } }
}

extension LocalLinearSmoother {
    /// 每筆恰好被刪除一次，輸出次序和原始觀察相同。
    public func leaveOneOut(_ bandwidth:LocalBandwidth,kernel:LocalKernel = .gaussian) throws -> [Double] {
        var result=[Double](repeating:0,count:count)
        _=try validate([bandwidth],kernel:kernel,strict:true) { i,prediction in
            let value=prediction+self.y0
            guard value.isFinite else { throw LocalRegressionError.numericalFailure }
            result[i]=value
        }
        return result
    }

    /// 只比較所有樣本都能預測的候選頻寬，分數相同時保留輸入較早者。
    public func crossValidation(_ bandwidths:[LocalBandwidth],kernel:LocalKernel = .gaussian) throws
        -> LocalLinearValidation {
        try validate(bandwidths,kernel:kernel,strict:false) { _,_ in }
    }

    private func validate(_ candidates:[LocalBandwidth],kernel:LocalKernel,strict:Bool,
                          prediction:(Int,Double) throws -> Void) throws -> LocalLinearValidation {
        guard count>=3 else { throw LocalRegressionError.insufficientSpread }
        guard !candidates.isEmpty else { throw LocalRegressionError.invalidBandwidth }
        let ranks=try candidates.map { try $0.rank(count:count-1) }
        let sorted=ranks.contains { $0 != nil }
        var losses=[MatrixAccumulator](repeating:.init(),count:candidates.count)
        var failures=[Int](repeating:0,count:candidates.count)
        for group in groups {
            try Task.checkCancellation()
            // 原距離序列包含一個會被刪除的零，刪除後第 k 個值位在原陣列零起算索引 k。
            let distances=sorted ? x.map { abs($0-group.x) }.sorted() : []
            var previous:(width:Double,model:LocalLinearEstimate)?
            for j in candidates.indices {
                let h:Double
                if let k=ranks[j] { h=distances[k] }
                else if case .fixed(let width)=candidates[j] { h=width }
                else { throw LocalRegressionError.invalidBandwidth }
                do {
                    let m:LocalLinearEstimate
                    if let previous,previous.width==h {
                        m=previous.model
                    } else {
                        m=try local(group.x,h,kernel,centeredAtObservation:true)
                        previous=(h,m)
                    }
                    let leverage=m.unitLeverage
                    let direct=1-leverage<=1e-6 || !leverage.isFinite
                    for i in group.rows {
                        let value:Double
                        if direct {
                            // 高槓桿時避免用兩個極接近的數相減，直接重算刪除後的模型。
                            value=try local(group.x,h,kernel,i).centerValue
                        } else {
                            value=m.centerValue.addingProduct(-leverage,y[i])/(1-leverage)
                        }
                        guard value.isFinite else { throw LocalRegressionError.numericalFailure }
                        try prediction(i,value)
                        let e=value-y[i]
                        losses[j].addProduct(e,e)
                    }
                } catch let error as LocalRegressionError {
                    guard !strict,error == .zeroBandwidth || error == .insufficientSpread else { throw error }
                    failures[j]+=group.rows.count
                }
            }
        }
        var best:Int?
        let scores=try candidates.indices.map { i -> LocalCVScore in
            if failures[i]>0 {
                return .init(bandwidth:candidates[i],sumSquaredError:nil,failed:failures[i])
            }
            let value=losses[i].value
            guard value.isFinite else { throw LocalRegressionError.numericalFailure }
            if let current=best {
                if value<losses[current].value { best=i }
            } else { best=i }
            return .init(bandwidth:candidates[i],sumSquaredError:value,failed:0)
        }
        return .init(scores:scores,bestIndex:best)
    }
}
