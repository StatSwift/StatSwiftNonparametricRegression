import Foundation
import Testing
import StatSwiftNonparametricRegression

@Test func localEndpointCovariance() throws {
    let m = try LocalLinearSmoother(x: [0,1,2], y: [2,4,6])
    let w = try m.equivalentWeights(at: 0, bandwidth: .fixed(2), kernel: .uniform)
    let a = [5.0/6, 1.0/3, -1.0/6], b = [-0.5, 0, 0.5]
    for i in a.indices {
        #expect(abs(w.intercept[i] - a[i]) < 1e-14)
        #expect(abs(w.slope[i] - b[i]) < 1e-14)
    }
    let v = try w.covariance(noiseVariance: 1)
    #expect(w.fit.effectiveCount == 3)
    #expect(abs(v.interceptVariance - 5.0/6) < 1e-14)
    #expect(abs(v.slopeVariance - 0.5) < 1e-14)
    #expect(abs(v.interceptSlopeCovariance + 0.5) < 1e-14)
    let h = try w.covariance(independentVariances: [1, 4, 9])
    #expect(abs(h.interceptVariance - 50.0/36) < 1e-14)
    #expect(abs(h.slopeVariance - 2.5) < 1e-14)
    #expect(throws: LocalRegressionError.invalidData) { try w.covariance(noiseVariance: -1) }
    #expect(throws: LocalRegressionError.invalidData) { try w.covariance(independentVariances: [1]) }
}

@Test func localReproduction() throws {
    func dot(_ u: [Double], _ v: [Double]) -> Double { zip(u,v).map { $0 * $1 }.reduce(0,+) }
    let x = [3.0,0,1,1,5,7], y = [2.0,1,3,4,7,1]
    let m = try LocalLinearSmoother(x: x, y: y)
    for k in LocalKernel.allCases {
        let w = try m.equivalentWeights(at: 2.1, bandwidth: .fraction(1), kernel: k, excluding: 2)
        #expect(w.intercept[2] == 0 && w.slope[2] == 0)
        #expect(abs(w.intercept.reduce(0,+) - 1) < 1e-12)
        #expect(abs(w.slope.reduce(0,+)) < 1e-12)
        #expect(abs(dot(w.intercept, x) - 2.1) < 1e-12)
        #expect(abs(dot(w.slope, x) - 1) < 1e-12)
        #expect(abs(dot(w.intercept, y) - w.fit.estimate) < 1e-12)
        #expect(abs(dot(w.slope, y) - w.fit.slope) < 1e-12)
    }
}

@Test func localResidualFreedom() throws {
    // H 的兩列分別是 (2/3,1/3) 與 (1/3,2/3)。
    let c = try LocalSmoothingMethod.kernel.residualDiagnostics(
        x: [0,1], y: [0,2], bandwidth: .fixed(1 / sqrt(2 * log(2.0))))
    #expect(abs(c.trace - 4.0/3) < 1e-14)
    #expect(abs(c.squaredFrobeniusNorm - 10.0/9) < 1e-14)
    #expect(abs(c.residualDegreesOfFreedom - 4.0/9) < 1e-14)
    let variance = try #require(c.noiseVariance)
    #expect(abs(variance - 2) < 1e-14)
    let d = try LocalSmoothingMethod.localLinear.residualDiagnostics(
        x: [0,1,2], y: [0,1,0], bandwidth: .fixed(2), kernel: .uniform)
    #expect(abs(d.residualDegreesOfFreedom - 1) < 1e-14)
    #expect(abs(d.sumSquaredError - 2.0/3) < 1e-14)
    let exact = try LocalSmoothingMethod.localLinear.residualDiagnostics(
        x: [0,1], y: [0,1], bandwidth: .fixed(1), kernel: .uniform)
    #expect(exact.noiseVariance == nil)
}

@Test func groupedAndTimedValidation() throws {
    let g = try LocalValidationPlan.leaveOneGroupOut(["A","B","A","B"])
    #expect(g.folds[0].test == [0,2] && g.folds[0].training == [1,3])
    let r = try g.evaluate(x: [0,0,1,1], y: [1,4,2,8], method: .kernel,
                           bandwidths: [.fixed(1),.fixed(1),.nearest(3)], kernel: .uniform)
    #expect(r.bestIndex == 0 && r.scores[2].failed == 4)
    let expected: [Double?] = [6.0,1.5,6,1.5]
    let top = try #require(r.best)
    #expect(top.predictions == expected)
    let t = [4.0,0,1,1,2,3,5]
    let plan = try LocalValidationPlan.timeBlocks(times: t, blockSize: 2, gap: 1)
    for fold in plan.folds {
        for i in fold.training { for j in fold.test { #expect(abs(t[i] - t[j]) > 1) } }
    }
    let forecast = try LocalValidationPlan.rollingOrigin(times: t, initialTraining: 2, horizon: 2, gap: 1)
    #expect(forecast.folds[0].training == [1,2,3])
    #expect(forecast.folds[0].test == [0,5])
    #expect(forecast.folds[1].test == [6])
    let y = t.map { 3 + 2 * $0 }
    let cv = try forecast.evaluate(x: t, y: y, method: .localLinear, bandwidths: [.fixed(10)], kernel: .uniform)
    let score = try #require(cv.best)
    #expect(score.predictions[1] == nil)
    let loss = try #require(score.sumSquaredError)
    #expect(loss < 1e-20)
    #expect(throws: LocalRegressionError.invalidData) { try LocalValidationPlan.leaveOneGroupOut([1,1]) }
    #expect(throws: LocalRegressionError.invalidData) {
        try LocalValidationPlan.rollingOrigin(times: t, initialTraining: 5, gap: 1)
    }
}
