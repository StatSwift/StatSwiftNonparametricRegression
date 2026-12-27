import Foundation
import Testing
import StatSwiftNonparametricRegression

private func close(_ a:[Double],_ b:[Double],_ tolerance:Double) -> Bool {
    a.count==b.count && zip(a,b).allSatisfy { abs($0-$1)<=tolerance*max(1,abs($1)) }
}

@Test("配適值、平滑矩陣的跡、delta、標準誤與穩健權重和 R 的 loess 一致",arguments:loessReferences)
func loessReference(_ r:LoessReference) throws {
    let d=r.data
    let m=try LoessFit(x:d.x,y:d.y,weights:d.weights,span:r.span,degree:r.degree,family:r.family)
    #expect(close(m.fitted,r.fitted,1e-12))
    #expect(close(m.residuals,zip(d.y,r.fitted).map { $0-$1 },1e-12))
    let scale=try #require(m.residualScale),df=try #require(m.degreesOfFreedom)
    #expect(close([m.traceHat,m.equivalentParameters,m.oneDelta,m.twoDelta,scale,df],r.summary,1e-12))
    let p=try m.predict(at:d.at)
    #expect(close(p.map(\.estimate),r.estimate,1e-12))
    #expect(close(try p.map { try #require($0.standardError) },r.standardError,1e-12))
    let robust=r.robustness.isEmpty ? [Double](repeating:1,count:d.x.count) : r.robustness
    #expect(close(m.robustnessWeights,robust,1e-12))
}

@Test("非穩健配適的逐點信賴區間和 R 一致",arguments:loessIntervalReferences)
func loessInterval(_ r:LoessIntervalReference) throws {
    let base=try #require(loessReferences.first { $0.name==r.name })
    let d=base.data
    let m=try LoessFit(x:d.x,y:d.y,weights:d.weights,span:base.span,degree:base.degree)
    let band=try m.confidenceInterval(at:d.at,level:r.level)
    #expect(close(band.map(\.lowerBound),r.lower,1e-12))
    #expect(close(band.map(\.upperBound),r.upper,1e-12))
    #expect(try m.confidenceInterval(at:d.at[2],level:r.level)==band[2])
}

@Test("穩健配適、完全配適與無效信賴水準不提供區間")
func loessIntervalFailures() throws {
    let d=LoessData.cars
    let robust=try LoessFit(x:d.x,y:d.y,family:.symmetric())
    #expect(try robust.predict(at:15).standardError != nil)
    #expect(throws:LoessError.robustInterval) { try robust.confidenceInterval(at:15) }
    #expect(throws:LoessError.robustInterval) { try robust.confidenceInterval(at:d.at) }
    let m=try LoessFit(x:d.x,y:d.y)
    for level in [0,1,-0.5,2,.nan] {
        #expect(throws:LoessError.invalidLevel) { try m.confidenceInterval(at:15,level:level) }
    }
    #expect(throws:LocalRegressionError.invalidData) { try m.confidenceInterval(at:.infinity) }
    let saturated=try LoessFit(x:(0..<8).map(Double.init),y:[3,1,4,1,5,9,2,6],span:0.5)
    #expect(throws:LoessError.noResidualDegreesOfFreedom) { try saturated.confidenceInterval(at:3) }
}

@Test("一次、無穩健迭代且先驗權重相等時，與相同頻寬的 LocalLinearSmoother 一致",arguments:[0.4,0.6,1])
func loessMatchesLocalLinear(_ span:Double) throws {
    for d in [LoessData.cars,.outliers] {
        let m=try LoessFit(x:d.x,y:d.y,span:span,degree:.linear)
        let line=try LocalLinearSmoother(x:d.x,y:d.y)
        for t in d.x+d.at {
            let p=try m.predict(at:t),q=try line.fit(at:t,bandwidth:.nearest(m.neighbors),kernel:.tricube)
            #expect(p.bandwidth==q.bandwidth && p.contributingCount==q.contributingCount)
            #expect(abs(p.estimate-q.estimate)<=1e-12*max(1,abs(q.estimate)))
        }
        let fitted=try d.x.map { try line.fit(at:$0,bandwidth:.nearest(m.neighbors),kernel:.tricube).estimate }
        #expect(close(m.fitted,fitted,1e-12))
    }
}

@Test("鄰域筆數向下取整，span 大於 1 時半徑乘以 span 的平方根")
func loessNeighborhood() throws {
    let x=(0..<10).map(Double.init),y=x.map { sin($0) }
    // 10×0.55=5.5，LOESS 取 5 筆，既有的 fraction 取 6 筆。
    let m=try LoessFit(x:x,y:y,span:0.55,degree:.linear)
    #expect(m.neighbors==5)
    #expect(try m.predict(at:0).bandwidth==4)
    let line=try LocalLinearSmoother(x:x,y:y)
    #expect(try line.fit(at:0,bandwidth:.fraction(0.55),kernel:.tricube).bandwidth==5)
    // 相同半徑下，一次 LOESS 就是 tricube 的局部線性估計。
    for t in [0.0,2.3,8,11] {
        let p=try m.predict(at:t),q=try line.fit(at:t,bandwidth:.fixed(p.bandwidth),kernel:.tricube)
        #expect(abs(p.estimate-q.estimate)<1e-13 && p.contributingCount==q.contributingCount)
    }
    // 0.29×100 的浮點乘積略小於 29，加上 1e-5 後仍取 29 筆。
    let long=(0..<100).map(Double.init)
    #expect(try LoessFit(x:long,y:long,span:0.29).neighbors==29)
    let wide=try LoessFit(x:x,y:y,span:4)
    #expect(wide.neighbors==10)
    #expect(try wide.predict(at:0).bandwidth==18)
}

@Test("重建局部多項式，大平移與權重倍數不改變推論")
func loessInvariance() throws {
    let d=LoessData.weighted,w=try #require(d.weights)
    let square=d.x.map { 1-2*$0+0.5*$0*$0 }
    let exact=try LoessFit(x:d.x,y:square,weights:w,span:0.8)
    #expect(close(exact.fitted,square,1e-13))
    #expect(abs(try exact.predict(at:16).estimate-97)<1e-11)
    // 配適誤差只有捨入誤差時，穩健權重全為 1。
    let robust=try LoessFit(x:d.x,y:square,weights:w,span:0.8,family:.symmetric())
    #expect(robust.robustnessWeights.allSatisfy { $0==1 } && close(robust.fitted,square,1e-13))

    let base=try LoessFit(x:d.x,y:d.y,weights:w,span:0.6,family:.symmetric())
    let moved=try LoessFit(x:d.x.map { $0+0x1p30 },y:d.y,weights:w.map { $0*0x1p600 },span:0.6,family:.symmetric())
    #expect(close(moved.fitted,base.fitted,1e-12) && abs(moved.oneDelta-base.oneDelta)<1e-12)
    let a=try base.predict(at:6.25),b=try moved.predict(at:6.25+0x1p30)
    #expect(abs(try #require(a.standardError)-(try #require(b.standardError)))<1e-12)
    #expect(abs(try #require(moved.residualScale)/0x1p300-(try #require(base.residualScale)))<1e-12)
}

@Test("每點都被完全配適時沒有殘差自由度與標準誤")
func loessSaturated() throws {
    let x=(0..<8).map(Double.init),y=[3.0,1,4,1,5,9,2,6]
    // 內部各點只有自己與左右鄰點有正權重，端點則有三點，二次式通過全部觀察。
    let m=try LoessFit(x:x,y:y,span:0.5)
    #expect(close(m.fitted,y,1e-13) && abs(m.traceHat-8)<1e-13)
    #expect(m.residualScale==nil && m.degreesOfFreedom==nil)
    #expect(try m.predict(at:3).standardError==nil)
}

@Test("ψ′ 的平均為負時保留配適值與自由度，不輸出標準誤")
func loessNegativeSlope() throws {
    let y=[-0.5,0.9,-0.4,-4.5,0.5,2.3,-0.2,-0.8,-1.4]
    let m=try LoessFit(x:(0..<9).map(Double.init),y:y,span:0.7,degree:.linear,family:.symmetric(iterations:2))
    // Validation/loess.R 最後一段。R 的 ψ′ 平均為 −0.402，仍回報 s=2.44。
    let fitted=[0.115205163770391583,-0.179547233446760879,-0.423689437788264844,-0.165085996927326478,
                0.077000895482881582,0.408798156657519562,0.151962769058284430,-0.673979769156744624,
                -1.530206333356889825]
    #expect(close(m.fitted,fitted,1e-12))
    let df=try #require(m.degreesOfFreedom)
    #expect(m.residualScale==nil && abs(df-5.3540733522056527)<1e-12)
    #expect(try m.predict(at:3).standardError==nil)
}

@Test("半徑為零、局部秩不足、穩健尺度為零與無效輸入都丟錯")
func loessFailures() throws {
    let x=[0.0,1,1,1,1,2,3,4,5,6],y=[1.0,2,3,1,6,9,2,4,3,1]
    #expect(throws:LocalRegressionError.zeroBandwidth) { try LoessFit(x:[1,1,1,2,3,4],y:[1,2,3,1,6,9],span:0.5) }
    #expect(throws:LocalRegressionError.insufficientSpread) { try LoessFit(x:x,y:y,span:0.5) }
    #expect(throws:LocalRegressionError.insufficientSpread) { try LoessFit(x:[0,0,1,1],y:[1,2,3,4],span:2) }
    // 三個位置中有兩個只差一個捨入單位，二次項無法辨識。
    #expect(throws:LocalRegressionError.insufficientSpread) {
        try LoessFit(x:[0,1,1+Double.ulpOfOne],y:[1,2,3],span:2)
    }
    for span in [0,-1,0.05,.nan,.infinity] {
        #expect(throws:LocalRegressionError.invalidBandwidth) { try LoessFit(x:x,y:y,span:span) }
    }
    for w in [[1.0],[Double](repeating:0,count:10),[Double](repeating:.nan,count:10)] {
        #expect(throws:LocalRegressionError.invalidData) { try LoessFit(x:x,y:y,weights:w) }
    }
    #expect(throws:LocalRegressionError.invalidData) { try LoessFit(x:x,y:[1]) }
    #expect(throws:LocalRegressionError.invalidData) { try LoessFit(x:[0,1,.infinity],y:[1,2,3]) }
    #expect(throws:LoessError.invalidIterations) { try LoessFit(x:x,y:y,family:.symmetric(iterations:1)) }
    let long=(0..<30).map(Double.init)
    var spike=[Double](repeating:2,count:30)
    spike[29]=50
    #expect(throws:LoessError.zeroRobustScale) { try LoessFit(x:long,y:spike,span:0.3,family:.symmetric()) }
    let m=try LoessFit(x:x,y:y,span:1)
    #expect(throws:LocalRegressionError.invalidData) { try m.predict(at:.nan) }
}
