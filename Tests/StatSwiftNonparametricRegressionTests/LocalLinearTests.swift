import Foundation
import Testing
import StatSwiftNonparametricRegression

private let x=[0.0,1,1,2,4,5], y=[1.0,2,3,1,6,9]

@Test("局部截距、局部斜率和有效觀察數與加權 QR 解一致")
func localFit() throws {
    let model=try LocalLinearSmoother(x:x,y:y)
    let g=try model.fit(at:1.5,bandwidth:.fixed(2))
    #expect(abs(g.estimate-2.51549622)<5e-9 && abs(g.slope-1.24661062)<5e-9)
    #expect(g.contributingCount==6 && abs(g.effectiveCount-5.1603575197142035)<2e-14)
    let c=try model.fit(at:1.5,bandwidth:.fixed(2),kernel:.tricube)
    #expect(abs(c.estimate-1.75)<1e-14 && abs(c.slope+0.74399636)<5e-9)
    #expect(c.contributingCount==4 && abs(c.effectiveCount-3.3726924121536745)<2e-14)
    let b=try model.fit(at:1.5,bandwidth:.fixed(0.5),kernel:.uniform)
    #expect(b.estimate==1.75 && b.slope == -1.5 && b.contributingCount==3)
}

@Test("局部直線重建，帶重複點與大平移")
func lineReproduction() throws {
    let m=try LocalLinearSmoother(x:x,y:x.map { 2+3*$0 })
    let shifted=try LocalLinearSmoother(x:x.map { 1e14+$0 },y:x.map { -1e12+2+3*$0 })
    for kernel:LocalKernel in [.gaussian,.uniform,.tricube] {
        for p in [0.0,1.5,3,5] {
            let r=try m.fit(at:p,bandwidth:.fixed(3.5),kernel:kernel)
            let s=try shifted.fit(at:1e14+p,bandwidth:.fixed(3.5),kernel:kernel)
            #expect(abs(r.estimate-2-3*p)<1e-12 && abs(r.slope-3)<1e-12)
            #expect(abs(s.estimate+1e12-2-3*p)<1e-12 && abs(s.slope-3)<1e-12)
        }
    }
}

@Test("最近鄰以完整距離分界，邊界並列按核函數規則納入")
func nearestRules() throws {
    let m=try LocalLinearSmoother(x:x,y:y)
    let r=try m.fit(at:2,bandwidth:.nearest(4),kernel:.uniform)
    #expect(r.bandwidth==2 && r.contributingCount==5)
    let b=try m.fit(at:2,bandwidth:.fraction(0.6),kernel:.uniform)
    #expect(r==b)
    #expect(throws:LocalRegressionError.zeroBandwidth) { try m.fit(at:1,bandwidth:.nearest(2)) }
    #expect(throws:LocalRegressionError.insufficientSpread) { try m.fit(at:1,bandwidth:.fixed(1),kernel:.tricube) }
    #expect(throws:LocalRegressionError.invalidBandwidth) { try m.fit(at:1,bandwidth:.fixed(-1)) }
    #expect(throws:LocalRegressionError.invalidData) { try LocalLinearSmoother(x:x,y:[1,2]) }
    #expect(throws:LocalRegressionError.invalidData) { try LocalLinearSmoother(x:[0,1],y:[1,.nan]) }
    #expect(throws:LocalRegressionError.invalidData) { try m.fit(at:1,bandwidth:.fixed(2),excluding:6) }
}

@Test("一次刪去一列，驗算重複橫座標、最近鄰分母和留一平方誤差")
func leaveOneOut() throws {
    let m=try LocalLinearSmoother(x:x,y:y)
    let all:[LocalBandwidth]=[.fraction(0.5),.fraction(0.8),.fraction(1),.fixed(3),.nearest(4)]
    let result=try m.crossValidation(all)
    #expect(result.scores.count==5)
    let reference=[16.685629762966222,16.928014345933185,17.65898142493193]
    for j in reference.indices {
        let s=try #require(result.scores[j].sumSquaredError)
        #expect(abs(s-reference[j])<2e-12)
    }
    for k:LocalKernel in [.gaussian,.uniform,.tricube] {
        for (j,h) in (k == .gaussian ? all : [.fixed(10)]).enumerated() {
            let predictions=try m.leaveOneOut(h,kernel:k)
            var ss=0.0
            for i in y.indices {
                var a=x,b=y
                a.remove(at:i); b.remove(at:i)
                let direct=try LocalLinearSmoother(x:a,y:b).fit(at:x[i],bandwidth:h,kernel:k)
                #expect(abs(predictions[i]-direct.estimate)<1e-12)
                #expect(abs(try m.fit(at:x[i],bandwidth:h,kernel:k,excluding:i).estimate-direct.estimate)<1e-12)
                ss+=pow(predictions[i]-y[i],2)
            }
            if k == .gaussian { #expect(abs(try #require(result.scores[j].sumSquaredError)-ss)<1e-12) }
        }
    }
}

@Test("無法估計的頻寬保留失敗筆數，不能靠略過資料勝出")
func incompleteCV() throws {
    let m=try LocalLinearSmoother(x:x,y:y)
    let comparison=try m.crossValidation([.fixed(0.01),.fixed(10)],kernel:.uniform)
    #expect(comparison.bestIndex==1 && comparison.scores[0].failed==6)
    #expect(comparison.scores[0].sumSquaredError==nil)
    let r=try m.crossValidation([.fixed(0.01)],kernel:.uniform)
    #expect(r.bestIndex==nil)
    #expect(throws:LocalRegressionError.invalidBandwidth) { try m.crossValidation([]) }
    #expect(throws:LocalRegressionError.invalidBandwidth) { try m.crossValidation([.nearest(6)]) }
}
