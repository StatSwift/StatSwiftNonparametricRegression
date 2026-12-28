// 由 gcv.R 編譯。讀兩欄數值資料，把每個候選頻寬的 GCV 結果寫到標準輸出。
import Foundation
import StatSwiftNonparametricRegression

let input = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let rows = input.split(whereSeparator: \.isNewline).dropFirst().map { line in
    line.split(separator: ",").compactMap { Double($0) }
}
precondition(rows.count > 2 && rows.allSatisfy { $0.count == 2 })
let x = rows.map { $0[0] }, y = rows.map { $0[1] }
let kernelFit = try KernelRegression(x: x, y: y)
let line = try LocalLinearSmoother(x: x, y: y)

// 順序與 gcv.R 的 widths 相同。
let widths: [LocalBandwidth] = [.fixed(0.75), .fixed(1.25), .nearest(24), .nearest(30), .fraction(0.8), .fraction(1)]
for kernel in [LocalKernel.gaussian, .uniform, .tricube] {
    for (name, result) in [("constant", try kernelFit.generalizedCrossValidation(widths, kernel: kernel)),
                           ("linear", try line.generalizedCrossValidation(widths, kernel: kernel))] {
        guard let best = result.bestIndex else { fatalError("沒有合格的候選") }
        for (index, r) in result.scores.enumerated() {
            guard let score = r.score, let rss = r.sumSquaredError, let trace = r.trace, let variance = r.residualVariance
            else { fatalError("候選沒有分數") }
            print(name, kernel, index + 1, score, rss, trace, variance, best + 1)
        }
    }
}
