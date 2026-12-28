import Foundation
import Testing
import StatSwiftNonparametricRegression

private func close(_ a:[Double],_ b:[Double],_ tolerance:Double) -> Bool {
    a.count==b.count && zip(a,b).allSatisfy { abs($0-$1)<=tolerance*max(1,abs($1)) }
}

private let smooths=[GAMSmooth(GAMData.x0,knots:.count(8)),GAMSmooth(GAMData.x1,knots:.count(8)),
                     GAMSmooth(GAMData.x2,knots:.count(12)),GAMSmooth(GAMData.x3,knots:.count(8))]

/// 預測點，與 Validation/gam.R 的 new 相同。前兩個自變數在最後一點超出資料範圍。
private let points:[(x:[Double],group:Double,exposure:Double)]=[
    ([0.1,0.2,0.3,0.4],0,1),([0.5,0.5,0.5,0.5],1,1.5),([0.93,0.07,0.61,0.88],1,1),([1.2,-0.1,0.15,0.5],0,0.7)]

private extension GAMReference {
    var family:GAMFamily {
        name.hasPrefix("gaussian") ? .gaussian : name.hasPrefix("binomial") ? .binomial : .poisson
    }
    var criterion:GAMCriterion? {
        name.hasSuffix("fixed") ? nil : name.hasSuffix("predictionError") ? .predictionError : .restrictedLikelihood
    }

    func model(_ smoothing:GAMSmoothing) throws -> GAMFit {
        switch family {
        case .gaussian:
            return try GAMFit(y:GAMData.normal,smooths:smooths,linear:[GAMData.group],
                              weights:GAMData.prior,smoothing:smoothing)
        case .binomial:
            return try GAMFit(y:zip(GAMData.success,GAMData.trials).map { $0/$1 },smooths:smooths,
                              family:.binomial,weights:GAMData.trials,smoothing:smoothing)
        case .poisson:
            return try GAMFit(y:GAMData.counts,smooths:smooths,linear:[GAMData.group],family:.poisson,
                              offset:GAMData.exposure.map { log($0) },smoothing:smoothing)
        }
    }

    var grid:[GAMPoint] {
        points.map { .init(smooths:$0.x,linear:family == .binomial ? [] : [$0.group],
                           offset:family == .poisson ? log($0.exposure) : 0) }
    }

    func check(_ m:GAMFit,_ tolerance:Double) throws {
        let scale=try #require(m.scale)
        #expect(close(m.smooths.map(\.effectiveDegreesOfFreedom),termEDF,tolerance))
        #expect(close([m.effectiveDegreesOfFreedom,m.deviance,scale],Array(summary.prefix(3)),tolerance))
        #expect(close([m.intercept]+m.linearCoefficients,parametric,tolerance))
        let errors=[try #require(m.interceptStandardError)]+(try #require(m.linearStandardErrors))
        #expect(close(errors,parametricError,tolerance))
        let p=try m.predict(at:grid)
        #expect(close(p.map(\.linearPredictor),linearPredictor,tolerance))
        #expect(close(try p.map { try #require($0.standardError) },standardError,tolerance))
        let e=try (0..<4).flatMap { j in try points.map { try m.effect(ofSmooth:j,at:$0.x[j]) } }
        #expect(close(e.map(\.estimate),effect,tolerance))
        #expect(close(try e.map { try #require($0.standardError) },effectError,tolerance))
        #expect(close([0,6,49,119].map { m.fitted[$0] },fitted,tolerance))
    }
}

private let selectedReferences=gamReferences.filter { $0.criterion != nil }

@Test("指定相同的平滑參數時，係數、標準誤、有效自由度與預測和 mgcv 一致",arguments:gamReferences)
func gamFixed(_ r:GAMReference) throws {
    let m=try r.model(.fixed(r.lambda))
    try r.check(m,1e-9)
    #expect(m.score==nil)
    #expect(m.smooths.map(\.smoothingParameter)==r.lambda)
}

@Test("自己選平滑參數時，準則值和 mgcv 一致，其他結果隨之一致",arguments:selectedReferences)
func gamAutomatic(_ r:GAMReference) throws {
    let m=try r.model(.automatic(try #require(r.criterion)))
    #expect(close([try #require(m.score)],[r.summary[3]],1e-9))
    try r.check(m,3e-6)
    // 有效自由度等於 1 的項已經是直線，λ 再大結果都相同，不比較 λ。
    for (s,(lambda,edf)) in zip(m.smooths,zip(r.lambda,r.termEDF)) {
        if edf>1.001 { #expect(abs(log(s.smoothingParameter/lambda))<1e-5) } else { #expect(s.effectiveDegreesOfFreedom<1.001) }
    }
}

@Test("觀察很少時，搜尋能通過準則的凹處，也不停在較差的局部最小點",arguments:smallReferences)
func gamSmallSamples(_ r:SmallReference) throws {
    let m=try GAMFit(y:r.y,smooths:r.x.map { GAMSmooth($0,knots:.count(r.knots)) },linear:r.linear,
                     family:r.poisson ? .poisson : .gaussian)
    #expect(close([try #require(m.score)],[r.summary[0]],1e-9))
    #expect(close([m.effectiveDegreesOfFreedom],[r.summary[1]],1e-5))
    #expect(close(m.fitted,r.fitted,1e-5))
}

@Test("平滑參數很大時等於加權的線性迴歸，等於零時等於不懲罰的自然樣條")
func gamLimits() throws {
    let x=CarsData.speed,y=CarsData.dist
    // R 的 lm(dist ~ speed)
    let line=try GAMFit(y:y,smooths:[GAMSmooth(x)],smoothing:.fixed([1e12]))
    let a = -17.579094890510948,b=3.9324087591240873
    #expect(close(line.fitted,x.map { a+b*$0 },1e-7))
    #expect(abs(line.effectiveDegreesOfFreedom-2)<1e-7)
    // R 的 lm(dist ~ splines::ns(speed, knots = c(10, 15, 20), Boundary.knots = c(4, 25)))
    let free=try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.at([4,10,15,20,25]))],smoothing:.fixed([0]))
    #expect(abs(free.effectiveDegreesOfFreedom-5)<1e-10)
    #expect(close([free.deviance]+(try free.predict(at:[4,12,25,30].map { GAMPoint(smooths:[$0]) }).map(\.linearPredictor)),
                  naturalSplineReference,1e-10))
}

@Test("平滑項的平均為零，總預測等於截距、線性項、平滑項與 offset 的和")
func gamDecomposition() throws {
    let r=try #require(gamReferences.first { $0.name=="poisson fixed" })
    let m=try r.model(.fixed(r.lambda))
    for (j,s) in smooths.enumerated() {
        let sum=try s.x.map { try m.effect(ofSmooth:j,at:$0).estimate }.reduce(0,+)
        #expect(abs(sum)<1e-10)
    }
    for p in r.grid {
        let parts=try p.smooths.enumerated().map { try m.effect(ofSmooth:$0.offset,at:$0.element).estimate }
        let q=try m.predict(at:p)
        #expect(abs(q.linearPredictor-(m.intercept+m.linearCoefficients[0]*p.linear[0]+parts.reduce(0,+)+p.offset))<1e-12)
        #expect(abs(q.mean-exp(q.linearPredictor))<=1e-12*q.mean)
    }
}

@Test("節點以外沿切線延伸")
func gamExtrapolation() throws {
    let m=try GAMFit(y:CarsData.dist,smooths:[GAMSmooth(CarsData.speed)])
    let f:(Double) throws -> Double = { try m.effect(ofSmooth:0,at:$0).estimate }
    let left=try [-2,1,4].map(f),right=try [35,30,25].map(f)
    #expect(abs(left[0]-2*left[1]+left[2])<1e-10)
    #expect(abs(right[0]-2*right[1]+right[2])<1e-10)
    // 左邊界兩側的斜率相同。
    let inside=try (f(4+1e-5)-f(4))/1e-5,outside=try f(4)-f(3)
    #expect(abs(inside-outside)<1e-4)
}

@Test("信賴區間以線性預測值計算後再轉換，常態用 t，已知尺度用 z")
func gamIntervals() throws {
    let g=try #require(gamReferences.first { $0.name=="gaussian fixed" }),m=try g.model(.fixed(g.lambda))
    let p=try m.predict(at:g.grid[0]),i=try m.confidenceInterval(at:g.grid[0])
    let half=(i.upperBound-i.lowerBound)/2/(try #require(p.standardError))
    #expect(half>1.96 && half<2)
    #expect(abs((i.upperBound+i.lowerBound)/2-p.mean)<1e-12*abs(p.mean))

    let b=try #require(gamReferences.first { $0.name=="binomial fixed" }),k=try b.model(.fixed(b.lambda))
    let q=try k.predict(at:b.grid[0]),j=try k.confidenceInterval(at:b.grid[0]),error=try #require(q.standardError)
    let z=1.959963984540054
    #expect(close([j.lowerBound,j.upperBound],[-z,z].map { 1/(1+exp(-(q.linearPredictor+$0*error))) },1e-12))
    let e=try k.effect(ofSmooth:2,at:0.3),r=try k.effectInterval(ofSmooth:2,at:0.3)
    #expect(close([r.lowerBound,r.upperBound],[-z,z].map { e.estimate+$0*e.standardError! },1e-12))
    #expect(throws:GAMError.invalidLevel) { try m.confidenceInterval(at:g.grid[0],level:1) }
    #expect(throws:GAMError.invalidPoint) { try m.predict(at:GAMPoint(smooths:[0,0,0],linear:[0])) }
    #expect(throws:GAMError.invalidPoint) { try m.effect(ofSmooth:4,at:0) }
}

@Test("不合法的輸入與無法估計的模型回報具體的錯誤")
func gamErrors() throws {
    let x=(0..<12).map(Double.init),y=x.map { sin($0) }
    let s=[GAMSmooth(x,knots:.count(5))]
    #expect(throws:GAMError.invalidData) { try GAMFit(y:y,smooths:[]) }
    #expect(throws:GAMError.invalidData) { try GAMFit(y:[.nan]+y.dropFirst(),smooths:s) }
    #expect(throws:GAMError.invalidData) { try GAMFit(y:y,smooths:s,weights:[0]+[Double](repeating:1,count:11)) }
    #expect(throws:GAMError.invalidData) { try GAMFit(y:y,smooths:s,linear:[[1,2]]) }
    #expect(throws:GAMError.invalidResponse) { try GAMFit(y:y,smooths:s,family:.poisson) }
    #expect(throws:GAMError.invalidResponse) { try GAMFit(y:x.map { _ in 0.5 },smooths:s,family:.binomial) }
    #expect(throws:GAMError.invalidKnots) { try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.count(2))]) }
    #expect(throws:GAMError.invalidKnots) { try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.at([0,5,5,11]))]) }
    #expect(throws:GAMError.tooFewPositions) { try GAMFit(y:y,smooths:[GAMSmooth(x.map { $0<6 ? 0 : 1 },knots:.everyPosition)]) }
    #expect(throws:GAMError.tooFewPositions) { try GAMFit(y:y,smooths:[GAMSmooth(x.map { $0.truncatingRemainder(dividingBy:4) })]) }
    #expect(throws:GAMError.tooFewObservations) { try GAMFit(y:y,smooths:[s[0],GAMSmooth(y,knots:.count(10))]) }
    #expect(throws:GAMError.invalidSmoothingParameters) { try GAMFit(y:y,smooths:s,smoothing:.fixed([1,1])) }
    #expect(throws:GAMError.invalidSmoothingParameters) { try GAMFit(y:y,smooths:s,smoothing:.fixed([-1])) }
    // 同一個自變數放兩次、線性項重複截距、不懲罰時兩個節點之間沒有資料。
    #expect(throws:GAMError.notIdentifiable) { try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.count(4)),GAMSmooth(x,knots:.count(5))]) }
    #expect(throws:GAMError.notIdentifiable) { try GAMFit(y:y,smooths:s,linear:[x.map { _ in 2 }]) }
    #expect(throws:GAMError.notIdentifiable) {
        try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.at([0,3.1,3.2,3.3,3.4,3.5,3.6,3.7,11]))],smoothing:.fixed([0]))
    }
    #expect(throws:GAMError.exactFit) { try GAMFit(y:x.map { 1+2*$0 },smooths:s) }
}

@Test("成功與失敗可以完全分開時，不懲罰的模型不收斂")
func gamSeparation() {
    let x=(0..<20).map(Double.init),y=x.map { $0<10 ? 0.0 : 1 }
    #expect(throws:GAMError.notConverged) {
        try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.count(4))],family:.binomial,smoothing:.fixed([0]))
    }
}

@Test("係數和觀察一樣多且不懲罰時沒有殘差自由度，仍可預測但沒有標準誤")
func gamSaturated() throws {
    let x=(0..<6).map(Double.init),y=[1.0,3,2,5,4,6]
    let m=try GAMFit(y:y,smooths:[GAMSmooth(x,knots:.everyPosition)],smoothing:.fixed([0]))
    #expect(close(m.fitted,y,1e-12))
    #expect(m.scale==nil && m.interceptStandardError==nil)
    let p=GAMPoint(smooths:[2.5])
    #expect(try m.predict(at:p).standardError==nil)
    #expect(throws:GAMError.noResidualDegreesOfFreedom) { try m.confidenceInterval(at:p) }
}

@Test("結果不受 y 平移、x 換單位與觀察順序影響")
func gamInvariance() throws {
    let x=CarsData.speed,y=CarsData.dist
    let m=try GAMFit(y:y,smooths:[GAMSmooth(x)])
    let moved=try GAMFit(y:y.map { $0+1000 },smooths:[GAMSmooth(x)])
    #expect(close(moved.fitted.map { $0-1000 },m.fitted,1e-6))
    let scaled=try GAMFit(y:y,smooths:[GAMSmooth(x.map { $0*1000 })])
    #expect(close(scaled.fitted,m.fitted,1e-6))
    #expect(abs(log(scaled.smooths[0].smoothingParameter/m.smooths[0].smoothingParameter/1e9))<1e-5)
    let reversed=try GAMFit(y:y.reversed(),smooths:[GAMSmooth(x.reversed())])
    #expect(close(reversed.fitted.reversed(),m.fitted,1e-6))
}
