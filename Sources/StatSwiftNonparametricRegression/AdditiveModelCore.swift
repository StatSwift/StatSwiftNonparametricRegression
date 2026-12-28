import Foundation
import StatSwiftMatrixCore
import StatSwiftDistributions

/// 指數族在標準連結下的計算。w 是先驗權重，η 是線性預測值。
extension GAMFamily {
    /// 尺度參數固定為 1。
    var knownScale:Bool { self != .gaussian }

    func mean(_ eta:Double) -> Double {
        switch self {
        case .gaussian: eta
        case .poisson: exp(eta)
        case .binomial: 1/(1+exp(-eta))
        }
    }

    /// 變異函數與它對 η 的導數。標準連結下 dμ/dη 等於變異函數。
    func variance(_ eta:Double) -> (value:Double,slope:Double) {
        switch self {
        case .gaussian: return (1,0)
        case .poisson: let m=exp(eta); return (m,m)
        case .binomial:
            let e=exp(-abs(eta)),v=e/((1+e)*(1+e))
            return (v,-v*tanh(eta/2))
        }
    }

    func residual(_ y:Double,_ eta:Double) -> Double {
        self == .binomial ? y*mean(-eta)-(1-y)*mean(eta) : y-mean(eta)
    }

    func deviance(_ y:Double,_ eta:Double) -> Double {
        switch self {
        case .gaussian: return (y-eta)*(y-eta)
        case .poisson:
            let m=mean(eta)
            return 2*((y>0 ? y*(log(y)-eta) : 0)-(y-m))
        case .binomial:
            // log μ 與 log(1−μ) 直接由 η 計算，μ 接近 0 或 1 時不必相減。
            return 2*((y>0 ? y*(log(y)+Self.softplus(-eta)) : 0)+(y<1 ? (1-y)*(log(1-y)+Self.softplus(eta)) : 0))
        }
    }

    /// log(1+eᵗ)。
    private static func softplus(_ t:Double) -> Double { max(t,0)+log1p(exp(-abs(t))) }

    func start(_ y:Double,_ w:Double) -> Double {
        switch self {
        case .gaussian: return y
        case .poisson: return log(y+0.1)
        case .binomial: return log((w*y+0.5)/(w*(1-y)+0.5))
        }
    }

    /// 飽和模型的對數概似。gaussian 的尺度另外處理。
    func saturated(_ y:Double,_ w:Double) -> Double {
        switch self {
        case .gaussian: return log(w)/2
        case .poisson:
            return w*((y>0 ? y*log(y) : 0)-y-DistributionFunctions.logGammaPositive(y+1))
        case .binomial:
            let a=(w*y).rounded(),b=w.rounded()-a
            let choose=DistributionFunctions.logGammaPositive(a+b+1)-DistributionFunctions.logGammaPositive(a+1)
                - DistributionFunctions.logGammaPositive(b+1)
            return choose+(a>0 ? a*log(a/(a+b)) : 0)+(b>0 ? b*log(b/(a+b)) : 0)
        }
    }
}

/// 一個平滑項在設計矩陣裡的位置與懲罰。
struct GAMBlock: Sendable {
    let start,width:Int
    /// 置中後的 E，EᵀE 是這一項的懲罰矩陣。列數等於懲罰的秩。
    let root:[[Double]]
    /// EEᵀ 的對數行列式，即懲罰矩陣非零特徵值乘積的對數。
    let logDeterminant:Double
    /// 使懲罰與資料量級相當的 λ，是搜尋的原點。
    var reference=1.0

    var rank:Int { root.count }

    func applyRoot(_ b:[Double]) -> [Double] {
        root.map { row in
            var s=0.0
            for k in 0..<width { s=s.addingProduct(row[k],b[start+k]) }
            return s
        }
    }
}

/// 一組平滑參數下的懲罰概似解，以及選擇準則對 log λ 的梯度。
struct GAMState: Sendable {
    let lambda,beta,eta:[Double]
    /// R⁻¹，RᵀR=XᵀWX+Sλ。係數的共變異數是 φR⁻¹R⁻ᵀ。
    let inverse:ColumnMatrix
    let smallestPivot:Double
    let deviance:Double
    /// 各平滑項的 λⱼ·tr((XᵀWX+Sλ)⁻¹Sⱼ)。
    let shrinkage:[Double]
    let effectiveParameters:Double
    /// 最佳化的目標函數，與 score 的最小點相同。
    let objective:Double
    let gradient:[Double]
    let score:Double?
}

struct GAMProblem: Sendable {
    let family:GAMFamily
    let y,weights,offset:[Double]
    let design:ColumnMatrix
    var blocks:[GAMBlock]
    /// gaussian 的設計只分解一次。
    private let reduced:TriangularForm?
    private let saturated:Double
    private let magnitude:Double
    /// 只有截距時的係數，忽略 offset 在各筆之間的差異。
    private let intercept:Double

    /// 搜尋範圍是 log(λ/reference)。到上限時平滑項已經是直線，誤差遠小於標準誤。再大則捨入誤差會隨 √λ 變大。
    static let lower = -23.0,upper=25.0
    static let maxIterations=100

    var count:Int { y.count }
    var parameters:Int { design.columns }
    /// 對角元素相對於欄長小於這個值時，視為欄線性相依。
    var dependence:Double { 1000*Double(parameters)*Double.ulpOfOne }
    var unpenalized:Int { parameters-blocks.reduce(0) { $0+$1.rank } }

    init(family:GAMFamily,y:[Double],weights:[Double],offset:[Double],design:ColumnMatrix,blocks:[GAMBlock]) throws {
        self.family=family; self.y=y; self.weights=weights; self.offset=offset; self.design=design
        self.blocks=blocks
        var ls=MatrixAccumulator(),size=MatrixAccumulator()
        for i in y.indices {
            ls.add(family.saturated(y[i],weights[i]))
            size.addProduct(weights[i]*y[i],y[i])
        }
        saturated=ls.value; magnitude=size.value
        let total=weights.reduce(0,+)
        let average=zip(y,weights).reduce(0) { $0+$1.0*$1.1 }/total,shift=zip(offset,weights).reduce(0) { $0+$1.0*$1.1 }/total
        intercept=family.start(average,total)-shift
        guard saturated.isFinite,magnitude.isFinite else { throw GAMError.numericalFailure }

        let eta=zip(y,weights).map { family.start($0,$1) }
        guard let working=Self.working(family,y,weights,offset,design,eta) else { throw GAMError.numericalFailure }
        for j in blocks.indices {
            let b=blocks[j]
            let data=(b.start..<(b.start+b.width)).reduce(0) { $0+working.matrix.dot($1,$1) }
            let penalty=b.root.joined().reduce(0) { $0+$1*$1 }
            self.blocks[j].reference=data/penalty
            guard self.blocks[j].reference.isFinite,self.blocks[j].reference>0 else { throw GAMError.numericalFailure }
        }
        reduced=family == .gaussian ? TriangularForm(working.matrix,working.response) : nil
        let first=Self.solve(self.blocks,self.blocks.map(\.reference),working.matrix,working.response)
        guard first.smallestPivot>dependence else { throw GAMError.notIdentifiable }
    }

    /// 加權後的設計矩陣與工作反應。
    private static func working(_ family:GAMFamily,_ y:[Double],_ w:[Double],_ offset:[Double],
                                _ x:ColumnMatrix,_ eta:[Double]) -> (matrix:ColumnMatrix,response:[Double])? {
        var a=x,z=[Double](repeating:0,count:y.count),root=z
        for i in y.indices {
            let v=family.variance(eta[i]).value
            root[i]=(w[i]*v).squareRoot()
            let residual=family.residual(y[i],eta[i])
            // 權重小到下溢而殘差也同樣小的觀察，對這一步沒有貢獻。
            if v<1e-300,abs(residual)<1e-300 { root[i]=0; continue }
            z[i]=root[i]*(eta[i]-offset[i]+residual/v)
            guard root[i]>0,root[i].isFinite,z[i].isFinite else { return nil }
        }
        for j in 0..<x.columns { for i in 0..<x.rows { a.values[j*x.rows+i]*=root[i] } }
        return (a,z)
    }

    /// 懲罰列放在資料列之上，再做 QR。
    private static func solve(_ blocks:[GAMBlock],_ lambda:[Double],_ a:ColumnMatrix,_ z:[Double]) -> TriangularForm {
        let extra=blocks.reduce(0) { $0+$1.rank }
        var m=ColumnMatrix(rows:extra+a.rows,columns:a.columns)
        var row=0
        for (b,l) in zip(blocks,lambda) {
            let s=l.squareRoot()
            for e in b.root {
                for k in 0..<b.width { m[row,b.start+k]=s*e[k] }
                row+=1
            }
        }
        for j in 0..<a.columns { for i in 0..<a.rows { m[extra+i,j]=a[i,j] } }
        return TriangularForm(m,[Double](repeating:0,count:extra)+z)
    }

    func predictor(_ beta:[Double]) -> [Double] { zip(design.multiply(beta),offset).map { $0+$1 } }

    func deviance(_ eta:[Double]) -> Double {
        var s=MatrixAccumulator()
        for i in y.indices { s.addProduct(weights[i],family.deviance(y[i],eta[i])) }
        return s.value
    }

    func penalty(_ beta:[Double],_ lambda:[Double]) -> Double {
        var s=MatrixAccumulator()
        for (b,l) in zip(blocks,lambda) { for e in b.applyRoot(beta) { s.addProduct(l*e,e) } }
        return s.value
    }

    /// 懲罰的迭代再加權最小平方。懲罰離差變大時把步長減半。不收斂時回傳 nil。
    private func fit(_ lambda:[Double],from start:[Double]?) -> (form:TriangularForm,beta:[Double],eta:[Double])? {
        if let reduced {
            let form=Self.solve(blocks,lambda,reduced.r,reduced.target),beta=form.solution
            guard beta.allSatisfy(\.isFinite) else { return nil }
            return (form,beta,predictor(beta))
        }
        var eta=start ?? zip(y,weights).map { family.start($0,$1) }
        // 第一步沒有前一個解可以比較，改和只有截距的模型比較。
        var beta=[Double](repeating:0,count:parameters)
        beta[0]=intercept
        var objective=deviance(predictor(beta))
        for iteration in 0..<Self.maxIterations {
            guard let w=Self.working(family,y,weights,offset,design,eta) else { return nil }
            let form=Self.solve(blocks,lambda,w.matrix,w.response)
            var next=form.solution
            guard next.allSatisfy(\.isFinite) else { return nil }
            var line=predictor(next),value=deviance(line)+penalty(next,lambda)
            let change=zip(line,eta).reduce(0) { max($0,abs($1.0-$1.1)) }
            let size=line.reduce(1) { max($0,abs($1)) }
            if change<=1e-9*size { return (form,next,line) }
            if iteration>0 {
                // 權重趨近零的觀察使 η 本身只到捨入誤差。此時改看牛頓步在訊息矩陣下的長度，η 仍須幾乎不動，
                // 所以可以完全分開的資料不會被當成收斂。
                let step=form.lengthOfStep(zip(next,beta).map { $0-$1 })
                if step<=1e-11*(1+w.response.reduce(0) { $0+$1*$1 }).squareRoot(),change<=1e-4*size {
                    return (form,next,line)
                }
            }
            var halvings=0
            while !(value<=objective+1e-10*(abs(objective)+1)) {
                halvings+=1
                guard halvings<=30 else { return nil }
                next=zip(next,beta).map { ($0+$1)/2 }
                line=predictor(next); value=deviance(line)+penalty(next,lambda)
            }
            beta=next; eta=line; objective=value
        }
        return nil
    }

    func evaluate(_ lambda:[Double],from start:[Double]?,criterion:GAMCriterion?) throws -> GAMState? {
        guard let solution=fit(lambda,from:start) else { return nil }
        let beta=solution.beta,p=parameters,n=Double(count)
        let inverse=solution.form.inverse
        // Mⱼ=√λⱼ·Eⱼ·R⁻¹
        let m=zip(blocks,lambda).map { b,l -> ColumnMatrix in
            var out=ColumnMatrix(rows:b.rank,columns:p)
            let s=l.squareRoot()
            for c in 0..<p { for r in 0..<b.rank {
                var sum=0.0
                for k in 0..<b.width { sum=sum.addingProduct(b.root[r][k],inverse[b.start+k,c]) }
                out[r,c]=s*sum
            } }
            return out
        }
        let shrinkage=m.map { $0.values.reduce(0) { $0+$1*$1 } }
        let tau=Double(p)-shrinkage.reduce(0,+)
        let d=deviance(solution.eta),q=penalty(beta,lambda),free=n-tau
        guard d.isFinite,q.isFinite,tau.isFinite else { return nil }
        guard let criterion else {
            return .init(lambda:lambda,beta:beta,eta:solution.eta,inverse:inverse,
                         smallestPivot:solution.form.smallestPivot,deviance:d,shrinkage:shrinkage,
                         effectiveParameters:tau,objective:0,gradient:[],score:nil)
        }
        if family == .gaussian,d+q<=pow(64*Double.ulpOfOne,2)*magnitude { throw GAMError.exactFit }

        // uⱼ=R⁻ᵀλⱼSⱼβ，dβ/dlog λⱼ=−R⁻¹uⱼ。
        let u=zip(zip(blocks,lambda),m).map { pair,m -> [Double] in
            let (b,l)=pair,s=l.squareRoot(),e=b.applyRoot(beta)
            return (0..<p).map { c in
                var sum=0.0
                for r in 0..<b.rank { sum=sum.addingProduct(m[r,c],s*e[r]) }
                return sum
            }
        }
        // 權重隨 log λ 改變，只在非 gaussian 時出現。
        var weightTrace=[Double](repeating:0,count:blocks.count),weightCross=weightTrace
        if family != .gaussian {
            let t=design.timesUpper(inverse)
            var leverage=[Double](repeating:0,count:count)
            for c in 0..<p { for i in 0..<count { leverage[i]+=t[i,c]*t[i,c] } }
            var kept=leverage
            if criterion == .predictionError {
                for m in m { for r in 0..<m.rows {
                    var line=[Double](repeating:0,count:count)
                    for c in 0..<p { for i in 0..<count { line[i]=line[i].addingProduct(m[r,c],t[i,c]) } }
                    for i in 0..<count { kept[i]-=line[i]*line[i] }
                } }
            }
            for j in blocks.indices {
                let slope=t.multiply(u[j])
                for i in 0..<count {
                    let dw = -weights[i]*family.variance(solution.eta[i]).slope*slope[i]
                    weightTrace[j]+=dw*leverage[i]
                    weightCross[j]+=dw*kept[i]
                }
            }
        }

        var objective:Double,score:Double,gradient=[Double](repeating:0,count:blocks.count)
        switch criterion {
        case .restrictedLikelihood:
            let nu=n-Double(unpenalized)
            var logs=solution.form.logDeterminant
            for (b,l) in zip(blocks,lambda) { logs-=Double(b.rank)*log(l)+b.logDeterminant }
            let penalized=d+q,constant=log(2*Double.pi)
            if family.knownScale {
                objective=penalized/2-saturated+logs/2-Double(unpenalized)*constant/2
            } else {
                objective=nu/2*(constant+log(penalized/nu)+1)-saturated+logs/2
            }
            score=objective
            for j in blocks.indices {
                let slope=lambda[j]*blocks[j].applyRoot(beta).reduce(0) { $0+$1*$1 }
                gradient[j]=(family.knownScale ? slope : nu*slope/penalized)/2
                    + (shrinkage[j]+weightTrace[j]-Double(blocks[j].rank))/2
            }
        case .predictionError:
            guard free>GCVAccumulator.interpolation*n else { return nil }
            let total=(0..<p).map { c in u.reduce(0) { $0+$1[c] } }
            if family.knownScale {
                objective=(d+2*tau-n)/2; score=(d+2*tau)/n-1
            } else {
                objective=n/2*(log(n*d)-2*log(free)); score=n*d/(free*free)
            }
            for j in blocks.indices {
                let fit=2*zip(total,u[j]).reduce(0) { $0+$1.0*$1.1 }
                var overlap=shrinkage[j]
                for l in blocks.indices {
                    for a in 0..<m[j].rows { for b in 0..<m[l].rows {
                        var s=0.0
                        for c in 0..<p { s=s.addingProduct(m[j][a,c],m[l][b,c]) }
                        overlap-=s*s
                    } }
                }
                let change=weightTrace[j]-overlap-weightCross[j]
                gradient[j]=family.knownScale ? (fit+2*change)/2 : n/2*(fit/d+2*change/free)
            }
        }
        guard objective.isFinite,gradient.allSatisfy(\.isFinite) else { return nil }
        return .init(lambda:lambda,beta:beta,eta:solution.eta,inverse:inverse,
                     smallestPivot:solution.form.smallestPivot,deviance:d,shrinkage:shrinkage,
                     effectiveParameters:tau,objective:objective,gradient:gradient,score:score)
    }

    /// 選平滑參數。準則可能有好幾個局部最小點，先在格點上找起點，再各自以 BFGS 求解，取最小者。
    func select(_ criterion:GAMCriterion) throws -> GAMState {
        let grid=Array(stride(from:-12.0,through:15,by:3)),size=blocks.count
        var seen=[[Int]:GAMState?]()
        func look(_ cell:[Int],_ start:[Double]?) throws -> GAMState? {
            if let known=seen[cell] { return known }
            try Task.checkCancellation()
            let s=try evaluate(lambda(cell.map { grid[$0] }),from:start,criterion:criterion)
            seen[cell]=s
            return s
        }
        func value(_ s:GAMState?) -> Double { s?.objective ?? .infinity }

        // 共同平移所有 λ，每個局部最小的格點是一個起點，再逐一改變各項的 λ 直到沒有進步。
        // 最大的 λ 也是起點，從所有項都接近直線開始，處理只有少數項彎曲的模型。
        var line=[GAMState?]()
        for i in grid.indices { line.append(try look([Int](repeating:i,count:size),line.last??.eta)) }
        var cells=[[Int]]()
        for i in grid.indices {
            let last=i==grid.count-1
            guard var best=line[i],
                  last && size>1 || (i==0 || value(best)<=value(line[i-1])) && (last || value(best)<value(line[i+1]))
            else { continue }
            var cell=[Int](repeating:i,count:size),moved=size>1
            while moved {
                moved=false
                let from=cell,eta=best.eta
                for j in 0..<size {
                    // 從最大的 λ 出發時，每次只改變進步最多的一項，結果才不受各項的順序影響。
                    let base=last ? from : cell
                    for g in grid.indices {
                        var other=base
                        other[j]=g
                        if let s=try look(other,eta),s.objective<best.objective { best=s; cell=other; moved=true }
                    }
                }
            }
            if !cells.contains(cell) { cells.append(cell) }
        }
        // 兩項時格點不多，全部計算，每個局部最小的格點都是起點。
        if size==2 {
            for a in grid.indices { for b in grid.indices { _=try look([a,b],line[max(a,b)]?.eta) } }
            func at(_ a:Int,_ b:Int) -> Double {
                grid.indices.contains(a) && grid.indices.contains(b) ? value(seen[[a,b]] ?? nil) : .infinity
            }
            for a in grid.indices { for b in grid.indices where !cells.contains([a,b]) {
                let v=at(a,b)
                if v.isFinite,v<at(a-1,b),v<at(a+1,b),v<at(a,b-1),v<at(a,b+1) { cells.append([a,b]) }
            } }
        }
        guard !cells.isEmpty else { throw GAMError.notConverged }
        var best:GAMState?
        for cell in cells {
            guard let start=seen[cell] ?? nil else { continue }
            if let s=try descend(from:cell.map { grid[$0] },start,criterion),s.objective<value(best) { best=s }
        }
        guard let best else { throw GAMError.smoothingNotConverged }
        return best
    }

    private func lambda(_ u:[Double]) -> [Double] { zip(u,blocks).map { exp($0)*$1.reference } }

    /// 在有界的 log λ 上以 BFGS 求局部最小。不收斂時回傳 nil。
    private func descend(from start:[Double],_ first:GAMState,_ criterion:GAMCriterion) throws -> GAMState? {
        let size=blocks.count,tolerance=1e-7+1e-10*Double(count)
        // 配適值幾乎是 0 或 1 時，梯度的捨入誤差大於上面的門檻。準則值不再下降時改用這個門檻。
        let attainable=1e-5+1e-10*Double(count)
        var idle=0
        var point=start,state=first
        func identity() -> [[Double]] { (0..<size).map { i in (0..<size).map { $0==i ? 1 : 0 } } }
        // 曲率為負的地方沒有可用的二階資訊，直接沿下降方向移動一個單位，否則梯度很小時幾乎不會前進。
        var h=identity(),fresh=true,concave=false
        for _ in 0..<200 {
            try Task.checkCancellation()
            let g=state.gradient
            let open=(0..<size).map { !(point[$0]<=Self.lower && g[$0]>0 || point[$0]>=Self.upper && g[$0]<0) }
            let largest=(0..<size).reduce(0) { open[$1] ? max($0,abs(g[$1])) : $0 }
            if largest<=tolerance || idle>=5 && largest<=attainable { return state }
            var step=(0..<size).map { i in
                open[i] ? -(0..<size).reduce(0.0) { open[$1] ? $0+h[i][$1]*g[$1] : $0 } : 0
            }
            if zip(step,g).reduce(0,{ $0+$1.0*$1.1 })>=0 {
                h=identity(); fresh=true
                step=(0..<size).map { open[$0] ? -g[$0] : 0 }
            }
            let longest=step.reduce(0) { max($0,abs($1)) }
            if longest>5 { step=step.map { $0*5/longest } }
            else if concave && longest<1 && longest>0 { step=step.map { $0/longest } }

            var next:(point:[Double],state:GAMState)?
            var scale=1.0
            for _ in 0..<40 {
                let u=zip(point,step).map { min(max($0+scale*$1,Self.lower),Self.upper) }
                let expected=zip(zip(u,point),g).reduce(0) { $0+($1.0.0-$1.0.1)*$1.1 }
                if let s=try evaluate(lambda(u),from:state.eta,criterion:criterion) {
                    let noise=1e-12*(Double(count)+abs(state.objective))
                    let reach=(0..<size).reduce(0) { open[$1] ? max($0,abs(s.gradient[$1])) : $0 }
                    if s.objective<=state.objective+1e-4*expected
                        || abs(s.objective-state.objective)<=noise && reach<largest {
                        next=(u,s); break
                    }
                }
                scale/=2
            }
            guard let next else {
                guard !fresh else { return largest<=attainable ? state : nil }
                h=identity(); fresh=true
                continue
            }
            let s=zip(next.point,point).map { $0-$1 },t=zip(next.state.gradient,g).map { $0-$1 }
            let curvature=zip(s,t).reduce(0) { $0+$1.0*$1.1 }
            if curvature>1e-12*zip(s,s).reduce(0,{ $0+$1.0*$1.1 }) {
                if fresh {
                    let c=curvature/t.reduce(0) { $0+$1*$1 }
                    h=h.map { $0.map { $0*c } }
                }
                let ht=h.map { row in zip(row,t).reduce(0) { $0+$1.0*$1.1 } }
                let scale=(1+zip(t,ht).reduce(0) { $0+$1.0*$1.1 }/curvature)/curvature
                for i in 0..<size { for j in 0..<size {
                    h[i][j]+=scale*s[i]*s[j]-(ht[i]*s[j]+s[i]*ht[j])/curvature
                } }
                fresh=false; concave=false
            } else {
                h=identity(); fresh=true; concave=true
            }
            idle=state.objective-next.state.objective>1e-12*(Double(count)+abs(state.objective)) ? 0 : idle+1
            point=next.point; state=next.state
        }
        return nil
    }
}
