import Foundation
import Testing
import StatSwiftNonparametricRegression

@Test("可選用 Rice 配套檔逐一核對 76 個鄰近比例",.enabled(if:ProcessInfo.processInfo.environment["STATSWIFT_FLOW_OCC"] != nil))
func traffic() throws {
    let path=try #require(ProcessInfo.processInfo.environment["STATSWIFT_FLOW_OCC"])
    let table=try String(contentsOfFile:path,encoding:.utf8).split(whereSeparator:\.isNewline)
    #expect(table.count==1741)
    let values=try table.dropFirst().map { line -> [Double] in
        let fields=line.split(separator:"\t",omittingEmptySubsequences:false)
        guard fields.count==7,let a=Double(fields[1]),let b=Double(fields[5]) else {
            throw LocalRegressionError.invalidData
        }
        return [a,b]
    }
    let m=try LocalLinearSmoother(x:values.map { $0[0] },y:values.map { $0[1] })
    #expect(m.distinctPositions==897)
    let study=try m.crossValidation((5...80).map { .fraction(Double($0)/100) })
    #expect(study.scores.count==76 && study.bestIndex==0)
    #expect(abs(try #require(study.scores[0].sumSquaredError)-0.3593388869640134)<2e-12)
    #expect(abs(try #require(study.scores[23].sumSquaredError)-0.41981625045203097)<2e-12)
    #expect(abs(try #require(study.scores[75].sumSquaredError)-0.4634731033172859)<2e-12)
    let small=try m.crossValidation([.fraction(0.008),.fraction(0.009),.fraction(0.010)])
    #expect(small.scores[0].failed==32 && small.bestIndex==1)
    #expect(abs(try #require(small.scores[1].sumSquaredError)-0.29901121685194343)<2e-12)
}
