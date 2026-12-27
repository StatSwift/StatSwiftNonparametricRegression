import Foundation
import Testing
import StatSwiftNonparametricRegression

@Test("局部常數取核加權平均，端點估計可與局部線性及 LOESS 區分")
func kernelRegression() throws {
    let x = [0.0, 1, 2, 3, 4, 5], y = [0.0, 2, 4, 6, 8, 10]
    let m = try KernelRegression(x: x, y: y)
    let a = try m.fit(at: 0, bandwidth: .fixed(2), kernel: .uniform)
    #expect(a.position == 0 && a.bandwidth == 2)
    #expect(a.estimate == 2 && a.contributingCount == 3 && a.effectiveCount == 3)
    let line = try LocalLinearSmoother(x: x, y: y).fit(at: 0, bandwidth: .fixed(2), kernel: .uniform)
    let loess = try LoessFit(x: x, y: y, span: 1, degree: .linear)
    #expect(abs(line.estimate) < 1e-13)
    #expect(abs(try loess.predict(at: 0).estimate) < 1e-13)
}

@Test("同一位置的多筆觀察都計入平均，排除時只移除指定的一筆")
func kernelDuplicates() throws {
    let model = try KernelRegression(x: [2, 1, 1, 1], y: [30, 2, 4, 9])
    let grid = try model.fit(at: [2, 1, 2], bandwidth: .fixed(1), kernel: .tricube)
    #expect(grid.map(\.estimate) == [30, 5, 30])
    #expect(grid.map(\.contributingCount) == [1, 3, 1])
    #expect(try model.fit(at: 1, bandwidth: .fixed(0.1), kernel: .uniform, excluding: 1).estimate == 6.5)
    let single = try KernelRegression(x: [3], y: [42])
    #expect(try single.fit(at: 3, bandwidth: .fixed(1)).estimate == 42)
}

@Test("高斯核、tricube 權重與 Kish 有效筆數的手算值")
func kernelWeights() throws {
    let model = try KernelRegression(x: [0, 1, 2], y: [0, 4, 10])
    let a = exp(-0.5), b = exp(-2.0)
    let r = try model.fit(at: 0, bandwidth: .fixed(1))
    #expect(abs(r.estimate - (4*a + 10*b)/(1+a+b)) < 1e-14)
    #expect(abs(r.effectiveCount - pow(1+a+b, 2)/(1+a*a+b*b)) < 1e-14)
    let v = try model.fit(at: 0, bandwidth: .fixed(2), kernel: .tricube)
    #expect(abs(v.estimate - 4.0*343/855) < 1e-14)
    #expect(v.contributingCount == 2)
}

@Test("最近鄰及比例以觀察筆數計算，同距離的邊界全數納入")
func kernelAdaptive() throws {
    let m = try KernelRegression(x: [1, 2, -1, 10], y: [5, 9, 1, 0])
    let a = try m.fit(at: 0, bandwidth: .nearest(1), kernel: .uniform)
    #expect(a.bandwidth == 1 && a.estimate == 3 && a.contributingCount == 2)
    #expect(try m.fit(at: 0, bandwidth: .fraction(0.5), kernel: .uniform) == a)
    let b = try m.fit(at: 0, bandwidth: .fraction(0.75), kernel: .uniform)
    #expect(b.bandwidth == 2 && b.estimate == 5)
}

@Test("高斯遠尾先做相對尺度轉換，極大反應值的平均保持有限")
func kernelExtremes() throws {
    let m = try KernelRegression(x: [0, 1], y: [0, 1])
    #expect(try m.fit(at: 1000, bandwidth: .fixed(0.01)).estimate == 1)
    let distant = try m.fit(at: 1e100, bandwidth: .fixed(1e50))
    #expect(abs(distant.estimate - 1/(1+exp(-1.0))) < 2e-15)
    let big = Double.greatestFiniteMagnitude
    let c = try KernelRegression(x: [0, 0, 0], y: [big, big, big])
    #expect(try c.fit(at: 0, bandwidth: .fixed(1)).estimate == big)
    let contrast = try KernelRegression(x: [-1, 1], y: [big, -big])
    #expect(try contrast.fit(at: 0, bandwidth: .fixed(1)).estimate == 0)
}

@Test("輸入驗證、空鄰域和零頻寬分別處理")
func kernelDomain() throws {
    for (x, y) in [([Double](), []), ([1], []), ([.nan], [1]), ([0], [.infinity])] as [([Double], [Double])] {
        #expect(throws: LocalRegressionError.invalidData) { try KernelRegression(x: x, y: y) }
    }
    let m = try KernelRegression(x: [0, 1], y: [2, 5])
    #expect(throws: LocalRegressionError.zeroBandwidth) { try m.fit(at: 0, bandwidth: .nearest(1)) }
    #expect(throws: LocalRegressionError.invalidData) { try m.fit(at: .infinity, bandwidth: .fixed(1)) }
    #expect(throws: LocalRegressionError.invalidData) { try m.fit(at: 1, bandwidth: .fixed(1), excluding: 2) }
    #expect(throws: LocalRegressionError.insufficientSpread) { try m.fit(at: 4, bandwidth: .fixed(2), kernel: .uniform) }
    #expect(throws: LocalRegressionError.insufficientSpread) { try m.fit(at: 3, bandwidth: .fixed(2), kernel: .tricube) }
    for h in [LocalBandwidth.fixed(0), .fixed(.infinity), .nearest(3), .fraction(-0.1), .fraction(.nan)] {
        #expect(throws: LocalRegressionError.invalidBandwidth) { try m.fit(at: 0, bandwidth: h) }
    }
}

@Test("大座標的高斯核保留兩側距離差，不因相減溢位而錯判")
func kernelGeometry() throws {
    let opposite = try KernelRegression(x: [-1e100, 1e100], y: [0, 1])
    let r = try opposite.fit(at: 1, bandwidth: .fixed(1e50))
    #expect(abs(r.estimate - 1 / (1 + exp(-2.0))) < 2e-15)
    let large = try KernelRegression(x: [-1e308, 0], y: [1, 0])
    let b = try large.fit(at: 1e308, bandwidth: .fixed(1e308))
    #expect(abs(b.estimate - 1 / (1 + exp(1.5))) < 2e-15)
    let tied = try opposite.fit(at: 0, bandwidth: .fixed(1e-300))
    #expect(tied.estimate == 0.5 && tied.effectiveCount == 2)
}

@Test("留一法維持原列序，固定與自適應頻寬均等於實際刪除一列後重新配適")
func kernelLeaveOneOut() throws {
    let x = [3.0, 0, 2, 1, 1, -4, 7], y = [0.0, 1, 4, 1, 3, 2, -1]
    let model = try KernelRegression(x: x, y: y)
    let candidates: [LocalBandwidth] = [.fixed(8), .nearest(5), .fraction(0.7)]
    for k in LocalKernel.allCases {
        let cv = try model.crossValidation(candidates, kernel: k)
        #expect(cv.scores.count == candidates.count)
        for (j, h) in candidates.enumerated() {
            let predictions = try model.leaveOneOut(h, kernel: k)
            var loss = 0.0
            for i in x.indices {
                var xx = x, yy = y
                xx.remove(at: i)
                yy.remove(at: i)
                let refit = try KernelRegression(x: xx, y: yy).fit(at: x[i], bandwidth: h, kernel: k)
                #expect(abs(predictions[i] - refit.estimate) < 1e-13)
                loss += (predictions[i] - y[i]) * (predictions[i] - y[i])
            }
            let score = try #require(cv.scores[j].sumSquaredError)
            #expect(abs(score - loss) <= 1e-13 * max(1, loss))
            #expect(cv.scores[j].failed == 0)
        }
    }
}

@Test("交叉驗證保留失敗筆數、忽略不完整候選，同分取最先輸入者")
func kernelBandwidthSearch() throws {
    let m = try KernelRegression(x: [2,0,0,4], y: [3,1,5,11])
    let h = LocalBandwidth.fixed(2)
    let predictions = try m.leaveOneOut(h, kernel: .uniform)
    #expect(predictions == [17.0/3,4,2,3])
    let cv = try m.crossValidation([.fixed(1), h, h, .nearest(1)], kernel: .uniform)
    #expect(cv.scores.map(\.failed) == [2,0,0,2])
    #expect(cv.scores[0].sumSquaredError == nil)
    #expect(cv.bestIndex == 1 && cv.best?.bandwidth == h)
    let failed = try m.crossValidation([.fixed(1),.nearest(1)], kernel: .tricube)
    #expect(failed.best == nil && failed.bestIndex == nil)
    #expect(throws: LocalRegressionError.zeroBandwidth) { try m.leaveOneOut(.nearest(1)) }
    #expect(throws: LocalRegressionError.invalidBandwidth) { try m.crossValidation([]) }
    #expect(throws: LocalRegressionError.invalidBandwidth) { try m.crossValidation([.nearest(4)]) }
}

@Test("極窄的高斯頻寬仍能排除目標列並保留同距離的鄰居")
func kernelNarrowLOO() throws {
    let m = try KernelRegression(x: [0,1,2], y: [1,7,5])
    #expect(try m.leaveOneOut(.fixed(0.001)) == [7,3,7])
    let singleton = try KernelRegression(x: [0], y: [1])
    #expect(throws: LocalRegressionError.insufficientSpread) { try singleton.leaveOneOut(.fixed(1)) }
    let huge = try KernelRegression(x: [0,1], y: [1e200, -1e200])
    #expect(throws: LocalRegressionError.numericalFailure) { try huge.crossValidation([.fixed(1)]) }
}

@Test("在 tricube 邊界附近將正權重一起縮放，微小反應值仍可估計")
func kernelTinyResponses() throws {
    let x = 1.0.nextDown
    let m = try KernelRegression(x: [-x, x], y: [1e-300, 3e-300])
    let e = try m.fit(at: 0, bandwidth: .fixed(1), kernel: .tricube)
    #expect(abs(e.estimate / 2e-300 - 1) < 1e-14)
    #expect(e.effectiveCount == 2)
}

@Test("高斯核的標準化距離即使超過 Double，有限的相對權重仍須保留")
func kernelScaledDistance() throws {
    // t * (x₂ - x₁) / h² = 1，二次修正項小於最小可表示值。
    let t = Double(sign: .plus, exponent: 1020, significand: 1)
    let h = Double(sign: .plus, exponent: -20, significand: 1)
    let d = Double(sign: .plus, exponent: -1060, significand: 1)
    let m = try KernelRegression(x: [0, d], y: [0, 1])
    let r = try m.fit(at: t, bandwidth: .fixed(h))
    #expect(abs(r.estimate - 1/(1+exp(-1.0))) < 1e-14)
}
