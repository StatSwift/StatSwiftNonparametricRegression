import Foundation
import Testing
import StatSwiftNonparametricRegression

private func close(_ a:[Double],_ b:[Double],_ tolerance:Double) -> Bool {
    a.count==b.count && zip(a,b).allSatisfy { abs($0-$1)<=tolerance*max(1,abs($1)) }
}

private func check(_ m:PenalizedSplineFit,_ r:SplineReference,_ tolerance:Double) throws {
    #expect(close([m.effectiveDegreesOfFreedom,try #require(m.residualVariance)],r.summary,tolerance))
    #expect(close(m.fitted,r.fitted,tolerance))
    #expect(close(try m.predict(at:[3,10.5,21,27]).map(\.mean),r.at,tolerance))
}

private let selectedReferences=splineReferences.filter { $0.name != "smoothing" }
private let smoothingReferences=splineReferences.filter { $0.name=="smoothing" }

@Test("懲罰迴歸樣條和 mgcv 一致",arguments:selectedReferences)
func penalizedSpline(_ r:SplineReference) throws {
    let criterion:GAMCriterion=r.name=="predictionError" ? .predictionError : .restrictedLikelihood
    try check(PenalizedSplineFit(x:CarsData.speed,y:CarsData.dist,smoothing:.fixed([r.lambda])),r,1e-11)
    let m=try PenalizedSplineFit(x:CarsData.speed,y:CarsData.dist,smoothing:.automatic(criterion))
    try check(m,r,1e-6)
    #expect(abs(log(m.smoothingParameter/r.lambda))<1e-5)
}

@Test("每個相異位置都是節點時，等於 Reinsch 公式的加權平滑樣條",arguments:smoothingReferences)
func smoothingSpline(_ r:SplineReference) throws {
    let w=(0..<50).map { $0%2==0 ? 1.0 : 2 }
    let m=try PenalizedSplineFit(x:CarsData.speed,y:CarsData.dist,weights:w,knots:.everyPosition,
                                 smoothing:.fixed([r.lambda]))
    #expect(m.knots==Set(CarsData.speed).sorted())
    try check(m,r,1e-11)
}

@Test("區間與底層的加成模型相同")
func penalizedSplineInterval() throws {
    let m=try PenalizedSplineFit(x:CarsData.speed,y:CarsData.dist)
    let i=try m.confidenceInterval(at:12.5,level:0.9),p=try m.predict(at:12.5)
    let same=try m.model.confidenceInterval(at:GAMPoint(smooths:[12.5]),level:0.9)
    #expect(i==same)
    #expect(i.contains(p.mean))
}
