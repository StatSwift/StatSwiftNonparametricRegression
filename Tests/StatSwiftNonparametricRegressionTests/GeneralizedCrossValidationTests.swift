import Foundation
import Testing
import StatSwiftNonparametricRegression

private let x = [3.0, 0, 2, 1, 1, -4, 7, 4.5], y = [0.0, 1, 4, 1, 3, 2, -1, 5]

private func near(_ a: Double?, _ b: Double, _ tolerance: Double = 1e-12) -> Bool {
    a.map { abs($0 - b) <= tolerance * max(1, abs(b)) } ?? false
}

private func select(_ x: [Double], _ y: [Double], _ candidates: [LocalBandwidth],
                    _ kernel: LocalKernel, line: Bool) throws -> LocalGCVValidation {
    line ? try LocalLinearSmoother(x: x, y: y).generalizedCrossValidation(candidates, kernel: kernel)
        : try KernelRegression(x: x, y: y).generalizedCrossValidation(candidates, kernel: kernel)
}

/// 依定義逐列組出完整的平滑矩陣，不使用套件的配適結果。
private func smoothingMatrix(_ x: [Double], _ bandwidth: LocalBandwidth, _ kernel: LocalKernel, line: Bool) -> [[Double]] {
    x.map { t in
        let distances = x.map { abs($0 - t) }.sorted()
        let h = switch bandwidth {
        case .fixed(let width): width
        case .nearest(let k): distances[k - 1]
        case .fraction(let f): distances[Int((f * Double(x.count)).rounded(.up)) - 1]
        }
        let u = x.map { ($0 - t) / h }
        let w = u.map { u in
            switch kernel {
            case .gaussian: exp(-u * u / 2)
            case .uniform: abs(u) <= 1 ? 1.0 : 0
            case .tricube: pow(max(0, 1 - pow(abs(u), 3)), 3)
            }
        }
        let s = (0...2).map { p in zip(w, u).reduce(0) { $0 + $1.0 * pow($1.1, Double(p)) } }
        return zip(w, u).map { w, u in
            line ? w * (s[2] - u * s[1]) / (s[0] * s[2] - s[1] * s[1]) : w / s[0]
        }
    }
}

@Test("三筆等距資料的 GCV、殘差平方和、跡與殘差變異等於手算值")
func gcvByHand() throws {
    let mean = try #require(select([0, 1, 2], [1, 2, 6], [.fixed(1)], .uniform, line: false).best)
    #expect(near(mean.sumSquaredError, 5.25, 1e-15) && near(mean.trace, 4.0/3, 1e-15))
    #expect(near(mean.residualVariance, 3.15, 1e-15) && near(mean.score, 5.67, 1e-15))
    #expect(mean.bandwidth == .fixed(1) && mean.failed == 0)
    // 全部等權時就是一般最小平方直線，跡為 2。
    let line = try #require(select([0, 1, 2], [1, 2, 6], [.fixed(2)], .uniform, line: true).best)
    #expect(near(line.sumSquaredError, 1.5, 1e-14) && near(line.trace, 2, 1e-15))
    #expect(near(line.residualVariance, 1.5, 1e-14) && near(line.score, 4.5, 1e-14))
}

@Test("三種核與三種頻寬的各項輸出等於直接組出的平滑矩陣，含重複橫座標", arguments: [false, true])
func gcvMatrix(line: Bool) throws {
    let candidates: [LocalBandwidth] = [.fixed(8), .fixed(4.75), .nearest(6), .fraction(0.8), .fraction(1)]
    let n = Double(x.count)
    for kernel in LocalKernel.allCases {
        let result = try select(x, y, candidates, kernel, line: line)
        #expect(result.scores.map(\.bandwidth) == candidates)
        var expected = [Double]()
        for (h, r) in zip(candidates, result.scores) {
            let m = smoothingMatrix(x, h, kernel, line: line)
            let trace = m.indices.reduce(0) { $0 + m[$1][$1] }
            let rss = zip(m, y).reduce(0) { sum, row in
                sum + pow(row.1 - zip(row.0, y).reduce(0) { $0 + $1.0 * $1.1 }, 2)
            }
            expected.append(n * rss / pow(n - trace, 2))
            #expect(near(r.trace, trace) && near(r.sumSquaredError, rss))
            #expect(near(r.residualVariance, rss / (n - trace)) && near(r.score, expected.last!))
            #expect(r.failed == 0)
        }
        #expect(result.bestIndex == expected.indices.min { expected[$0] < expected[$1] })
    }
}

@Test("殘差平方和與既有的配適值一致，跡等於單位反應的配適值總和", arguments: [false, true])
func gcvMatchesFit(line: Bool) throws {
    func fitted(_ response: [Double], _ h: LocalBandwidth, _ k: LocalKernel) throws -> [Double] {
        line ? try LocalLinearSmoother(x: x, y: response).fit(at: x, bandwidth: h, kernel: k).map(\.estimate)
            : try KernelRegression(x: x, y: response).fit(at: x, bandwidth: h, kernel: k).map(\.estimate)
    }
    for kernel in LocalKernel.allCases {
        for h in [LocalBandwidth.fixed(5), .nearest(5), .fraction(0.7)] {
            let r = try #require(select(x, y, [h], kernel, line: line).best)
            #expect(near(r.sumSquaredError, zip(try fitted(y, h, kernel), y).reduce(0) { $0 + pow($1.0 - $1.1, 2) }))
            let trace = try x.indices.reduce(0) { sum, i in
                var unit = [Double](repeating: 0, count: x.count)
                unit[i] = 1
                return sum + (try fitted(unit, h, kernel)[i])
            }
            #expect(near(r.trace, trace))
        }
    }
}

@Test("同分取輸入較早者，常數反應的殘差為零且仍可選擇", arguments: [false, true])
func gcvTies(line: Bool) throws {
    let twice = try select(x, y, [.fixed(9), .fixed(5), .fixed(5)], .tricube, line: line)
    #expect(twice.scores[1] == twice.scores[2] && twice.bestIndex != 2)
    for kernel in LocalKernel.allCases {
        let flat = try select(x, x.map { _ in 0.1 }, [.fixed(8), .fixed(6), .fraction(1)], kernel, line: line)
        #expect(flat.scores.allSatisfy { $0.score == 0 && $0.sumSquaredError == 0 && $0.residualVariance == 0 })
        #expect(flat.bestIndex == 0)
    }
}

@Test("內插的候選保留殘差平方和與跡，但沒有分數，也不能獲選")
func gcvInterpolation() throws {
    let a = [0.0, 1, 2, 3.5, 5], b = [1.0, 4, 2, 8, 3]
    // 頻寬小於最小間距時，核平均只剩自己。
    for kernel in LocalKernel.allCases {
        let r = try select(a, b, [.fixed(0.05), .fixed(4)], kernel, line: false)
        #expect(near(r.scores[0].sumSquaredError, 0, 1e-150) && r.scores[0].trace == 5 && r.scores[0].failed == 0)
        #expect(r.scores[0].score == nil && r.scores[0].residualVariance == nil && r.bestIndex == 1)
    }
    // 每個位置只用兩點時，局部直線通過自己的觀察。
    let line = try select([0, 1, 3, 4], [1, 5, 2, 3], [.fixed(1), .fixed(9)], .uniform, line: true)
    #expect(near(line.scores[0].trace, 4) && line.scores[0].sumSquaredError == 0)
    #expect(line.scores[0].score == nil && line.scores[0].failed == 0 && line.bestIndex == 1)
    let one = try select([3], [42], [.fixed(1)], .gaussian, line: false)
    #expect(one.scores[0].trace == 1 && one.scores[0].score == nil && one.best == nil && one.bestIndex == nil)
    let two = try select([0, 1], [3, 5], [.fixed(1), .nearest(2)], .gaussian, line: true)
    #expect(two.scores.allSatisfy { near($0.trace, 2) && $0.score == nil && $0.failed == 0 } && two.best == nil)
}

@Test("接近內插時 n − tr H 不以相近的數相減，與 80 位十進位計算一致")
func gcvNearInterpolation() throws {
    let a = [0.0, 1, 2, 3.5, 5], b = [1.0, 4, 2, 8, 3]
    let widths: [LocalBandwidth] = [.fixed(0.25), .fixed(0.21875), .fixed(0.1875)]
    // 依序為殘差平方和、殘差變異估計、分數。
    let reference = [
        [[4.2717068237689221e-06, 0.00318490180131843, 11.873005220769919],
         [3.1906127447970472e-08, 0.00027527466073006858, 11.874856791007151]],
        [[2.8096081747591304e-06, 0.0041896864845899755, 31.238293290951106],
         [2.0990428965910394e-08, 0.00036219867455048279, 31.249451847597506]]
    ]
    for (line, rows) in zip([false, true], reference) {
        let r = try select(a, b, widths, .gaussian, line: line)
        for (s, expected) in zip(r.scores, rows) {
            for (value, e) in zip([s.sumSquaredError, s.residualVariance, s.score], expected) {
                #expect(abs(try #require(value) / e - 1) < 1e-13)
            }
        }
        // n − tr H 約為 2.7e-6 與 1.3e-6，低於 5 × 10⁻⁶，視為內插。
        #expect(r.scores[2].score == nil && r.scores[2].sumSquaredError != nil && r.bestIndex == 0)
        // 相鄰觀察的高斯權重約 5 × 10⁻¹⁷³，平方已下溢。
        let narrow = try select([0, 1, 2, 3, 4], b, [.fixed(0.0355)], .gaussian, line: line)
        #expect(narrow.scores[0].failed == 0 && narrow.scores[0].trace == 5 && narrow.best == nil)
    }
}

@Test("任何一點無法估計時保留失敗筆數，不回報部分加總的結果")
func gcvFailures() throws {
    let a = [0.0, 0, 1, 5], b = [1.0, 2, 4, 9]
    let zero = try select(a, b, [.nearest(2), .nearest(3)], .uniform, line: false)
    #expect(zero.scores.map(\.failed) == [2, 0] && zero.bestIndex == 1)
    let incomplete = zero.scores[0]
    #expect(incomplete.score == nil && incomplete.sumSquaredError == nil)
    #expect(incomplete.trace == nil && incomplete.residualVariance == nil)
    let isolated = try select(a, b, [.fixed(1), .fixed(5)], .uniform, line: true)
    #expect(isolated.scores.map(\.failed) == [1, 0] && isolated.scores[0].trace == nil && isolated.bestIndex == 1)
    let none = try select(a, b, [.nearest(1), .fixed(0.5)], .tricube, line: true)
    #expect(none.scores.map(\.failed) == [4, 4] && none.best == nil && none.bestIndex == nil)
}

@Test("無效候選與溢位拋出錯誤，鄰居數以完整樣本為上限", arguments: [false, true])
func gcvDomain(line: Bool) throws {
    for candidates in [[], [.fixed(0)], [.fixed(9), .nearest(9)], [.fraction(1.5)]] as [[LocalBandwidth]] {
        #expect(throws: LocalRegressionError.invalidBandwidth) { try select(x, y, candidates, .gaussian, line: line) }
    }
    #expect(try select(x, y, [.nearest(8)], .gaussian, line: line).best != nil)
    #expect(throws: LocalRegressionError.numericalFailure) {
        try select([0, 1, 2], [1e200, -1e200, 1e200], [.fixed(2)], .gaussian, line: line)
    }
}

@Test("平移、列序與反應的加常數不改變結果", arguments: [false, true])
func gcvInvariance(line: Bool) throws {
    let candidates: [LocalBandwidth] = [.fixed(5), .nearest(5)]
    let order = [5, 2, 7, 0, 4, 1, 6, 3]
    for kernel in LocalKernel.allCases {
        let r = try select(x, y, candidates, kernel, line: line)
        let shifted = try select(order.map { x[$0] + 0x1p40 }, order.map { y[$0] - 0x1p44 }, candidates, kernel, line: line)
        #expect(shifted.bestIndex == r.bestIndex)
        for (a, b) in zip(r.scores, shifted.scores) {
            #expect(near(b.score, try #require(a.score)))
            #expect(near(b.trace, try #require(a.trace)))
        }
    }
}
