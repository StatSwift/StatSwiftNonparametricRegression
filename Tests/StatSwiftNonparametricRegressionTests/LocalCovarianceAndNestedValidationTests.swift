import Foundation
import StatSwiftNonparametricRegression
import Testing

@Test func localFactorPropagatesCorrelatedErrors() throws {
    let m = try LocalLinearSmoother(x: [0,1,2], y: [2,4,6])
    let w = try m.equivalentWeights(at: 0, bandwidth: .fixed(2), kernel: .uniform)
    // L 的第一欄是三筆共同誤差，第二欄是隨機斜率。
    let common = try w.covariance(errorFactor: [[2,0],[2,3],[2,6]])
    #expect(abs(common.interceptVariance - 4) < 1e-12)
    #expect(abs(common.slopeVariance - 9) < 1e-12)
    #expect(abs(common.interceptSlopeCovariance) < 1e-12)

    // 一般非對角的正定 Ω。直接算 AΩAᵀ，與使用因子的結果比較。
    let matrix = [[1.0,2,-1],[2,5,1],[-1,1,14]]
    let full = try w.covariance(errorFactor: [[1,0,0],[2,1,0],[-1,3,2]])
    func product(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for i in a.indices { for j in b.indices { sum += a[i] * matrix[i][j] * b[j] } }
        return sum
    }
    #expect(abs(full.interceptVariance - product(w.intercept, w.intercept)) < 1e-12)
    #expect(abs(full.interceptSlopeCovariance - product(w.intercept, w.slope)) < 1e-12)
    #expect(abs(full.slopeVariance - product(w.slope, w.slope)) < 1e-12)
    let d = try w.covariance(errorFactor: [[1,0,0],[0,2,0],[0,0,3]])
    let independent = try w.covariance(independentVariances: [1,4,9])
    #expect(d == independent)
    #expect(throws: LocalRegressionError.invalidData) { try w.covariance(errorFactor: [[1],[2]]) }
    #expect(throws: LocalRegressionError.invalidData) { try w.covariance(errorFactor: [[1],[2],[]]) }
    #expect(throws: LocalRegressionError.invalidData) { try w.covariance(errorFactor: [[1],[2],[.nan]]) }
}

@Test func nestedGroupIsolationAndFailure() throws {
    let person = [1,1,2,2,3,3,4,4]
    let x = [0.0,1,0,1,0,1,0,1], y = [0.0,2,1,3,2,4,3,5]
    let outer = try LocalValidationPlan.leaveOneGroupOut(person)
    func run(_ response: [Double]) throws -> LocalNestedValidation {
        try outer.nestedCrossValidation(x: x, y: response, method: .kernel,
                                         bandwidths: [.fixed(1),.fixed(0.1)], kernel: .uniform) { rows in
            try LocalValidationPlan.leaveOneGroupOut(rows.map { person[$0] })
        }
    }
    let r = try run(y)
    #expect(r.selections.count == 4 && r.testCount == 8 && r.failed == 0)
    #expect(r.selections.allSatisfy { $0.bandwidth == .fixed(0.1) })
    #expect(r.predictions[0] == 2 && r.predictions[1] == 4)
    var changed = y
    changed[0] = 1000
    changed[1] = -1000
    let perturbed = try run(changed)
    #expect(perturbed.selections[0].inner == r.selections[0].inner)
    #expect(perturbed.predictions[0] == r.predictions[0])
    #expect(perturbed.sumSquaredError != r.sumSquaredError)
    let failed = try outer.nestedCrossValidation(x: x, y: y, method: .localLinear,
                                                 bandwidths: [.fixed(0.1)], kernel: .uniform) { rows in
        try LocalValidationPlan.leaveOneGroupOut(rows.map { person[$0] })
    }
    #expect(failed.failed == 8 && failed.meanSquaredError == nil)
    #expect(failed.selections.allSatisfy { $0.bandwidth == nil })
    #expect(throws: LocalRegressionError.invalidData) {
        try outer.nestedCrossValidation(x: x, y: y, method: .kernel, bandwidths: [.fixed(1)]) { _ in outer }
    }
}

@Test func nestedForecastExcludesFuture() throws {
    let t = (0..<10).map { Double($0) }
    let y = t.map { 2 * $0 + 3 }
    let outer = try LocalValidationPlan.rollingOrigin(times: t, initialTraining: 5, horizon: 2, gap: 1)
    let r = try outer.nestedCrossValidation(x: t, y: y, method: .localLinear,
                                           bandwidths: [.fixed(20),.fixed(3)], kernel: .uniform) { rows in
        try LocalValidationPlan.rollingOrigin(times: rows.map { t[$0] }, initialTraining: 2, gap: 1)
    }
    #expect(r.testCount == 4 && r.predictions[5] == nil)
    #expect(r.selections[0].outer.training == [0,1,2,3,4])
    let mse = try #require(r.meanSquaredError)
    #expect(mse < 1e-20)
}
