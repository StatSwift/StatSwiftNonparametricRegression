// 由 validate-kernel.py 編譯。讀 R 內建的 mtcars 兩個數值欄位，結果寫到標準輸出。
import Foundation
import StatSwiftNonparametricRegression

let input = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let rows = input.split(whereSeparator: \.isNewline).dropFirst().map { line in
    line.split(separator: ",").compactMap { Double($0) }
}
precondition(rows.count == 32 && rows.allSatisfy { $0.count == 2 })
let x = rows.map { $0[0] }, y = rows.map { $0[1] }
let grid = (30...110).map { Double($0) / 20 }
let kernelFit = try KernelRegression(x: x, y: y)
let line = try LocalLinearSmoother(x: x, y: y)
let loess = try LoessFit(x: x, y: y, span: 0.75, degree: .linear)
let quadratic = try LoessFit(x: x, y: y, span: 0.75, degree: .quadratic)
let robust = try LoessFit(x: x, y: y, span: 0.75, degree: .linear, family: .symmetric())

let widths: [LocalBandwidth] = [.fixed(0.75), .nearest(12), .fraction(0.75)]
for kernel in [LocalKernel.gaussian, .uniform, .tricube] {
    let cv = try kernelFit.crossValidation(widths, kernel: kernel)
    for (index, h) in widths.enumerated() {
        for value in try kernelFit.fit(at: grid, bandwidth: h, kernel: kernel) {
            print("point", value.estimate, value.bandwidth, value.contributingCount, value.effectiveCount)
        }
        for value in try kernelFit.leaveOneOut(h, kernel: kernel) { print("loo", value) }
        guard let score = cv.scores[index].sumSquaredError else { fatalError("無法完成留一預測") }
        print("loss", score)
    }
}
for t in grid {
    let mean = try kernelFit.fit(at: t, bandwidth: .nearest(24), kernel: .tricube)
    let local = try line.fit(at: t, bandwidth: .nearest(24), kernel: .tricube)
    print("curve", t, mean.estimate, local.estimate, try loess.predict(at: t).estimate,
          try quadratic.predict(at: t).estimate, try robust.predict(at: t).estimate)
}
