import Foundation

/// 三次迴歸樣條的節點。
public enum SplineKnots: Sendable, Equatable {
    /// 在相異位置的等距分位數放置這麼多個節點，含最小值與最大值。至少 3 個，不能多於相異位置數。
    case count(Int)
    /// 自行指定，嚴格遞增，至少 3 個。最外側節點以外是直線。
    case at([Double])
    /// 每個相異位置都是節點，即平滑樣條。
    case everyPosition
}

/// 自然三次樣條，以節點上的函數值為係數。最外側兩個節點的二階導數為零，節點範圍以外沿切線延伸。
struct CubicSplineBasis: Sendable {
    let knots:[Double]
    let gaps:[Double]
    /// 內部節點的二階導數對係數的線性關係，(k−2)×k。
    let curvature:[[Double]]
    /// 滿足 EᵀE=S 的 (k−2)×k 矩陣，βᵀSβ=∫f″²。
    let penaltyRoot:[[Double]]

    var count:Int { knots.count }

    init(x:[Double],knots choice:SplineKnots) throws {
        let positions=Set(x).sorted()
        let t:[Double]
        switch choice {
        case .count(let k):
            guard k>=3 else { throw GAMError.invalidKnots }
            guard positions.count>=k else { throw GAMError.tooFewPositions }
            t=Self.quantileKnots(positions,k)
        case .at(let given):
            guard given.count>=3 else { throw GAMError.invalidKnots }
            t=given
        case .everyPosition:
            guard positions.count>=3 else { throw GAMError.tooFewPositions }
            t=positions
        }
        let h=zip(t.dropFirst(),t).map { $0-$1 }
        guard t.allSatisfy(\.isFinite),h.allSatisfy({ $0.isFinite && $0>0 }) else { throw GAMError.invalidKnots }
        knots=t; gaps=h

        // B 是二階導數的三對角 Gram 矩陣，B=LLᵀ，S=DᵀB⁻¹D，所以 E=L⁻¹D。
        let m=t.count-2
        var diagonal=[Double](repeating:0,count:m),below=diagonal
        for i in 0..<m {
            let b=(h[i]+h[i+1])/3
            if i==0 { diagonal[0]=b.squareRoot(); continue }
            below[i]=h[i]/6/diagonal[i-1]
            diagonal[i]=(b-below[i]*below[i]).squareRoot()
        }
        var root=[[Double]](repeating:[Double](repeating:0,count:t.count),count:m)
        for i in 0..<m {
            root[i][i]=1/h[i]; root[i][i+1] = -1/h[i]-1/h[i+1]; root[i][i+2]=1/h[i+1]
            for j in 0..<t.count {
                if i>0 { root[i][j]=root[i][j].addingProduct(-below[i],root[i-1][j]) }
                root[i][j]/=diagonal[i]
            }
        }
        var second=root
        for i in stride(from:m-1,through:0,by:-1) {
            for j in 0..<t.count {
                if i+1<m { second[i][j]=second[i][j].addingProduct(-below[i+1],second[i+1][j]) }
                second[i][j]/=diagonal[i]
            }
        }
        guard root.joined().allSatisfy(\.isFinite),second.joined().allSatisfy(\.isFinite)
        else { throw GAMError.numericalFailure }
        penaltyRoot=root; curvature=second
    }

    /// 相異位置的第 j/(k−1) 分位數，在相鄰次序統計量之間線性內插。
    static func quantileKnots(_ sorted:[Double],_ k:Int) -> [Double] {
        (0..<k).map { j in
            let (whole,rest)=((sorted.count-1)*j).quotientAndRemainder(dividingBy:k-1)
            guard rest>0 else { return sorted[whole] }
            let fraction=Double(rest)/Double(k-1)
            return sorted[whole]*(1-fraction)+sorted[whole+1]*fraction
        }
    }

    /// 各係數在 x 的基底函數值。
    func row(at x:Double) -> [Double] {
        let k=count
        var r=[Double](repeating:0,count:k)
        func addCurvature(_ knot:Int,_ c:Double) {
            guard knot>0,knot<k-1 else { return }
            for j in 0..<k { r[j]=r[j].addingProduct(c,curvature[knot-1][j]) }
        }
        if x<knots[0] {
            let u=(x-knots[0])/gaps[0]
            r[0]=1-u; r[1]=u
            addCurvature(1,-u*gaps[0]*gaps[0]/6)
        } else if x>knots[k-1] {
            let h=gaps[k-2],u=(x-knots[k-1])/h
            r[k-1]=1+u; r[k-2] = -u
            addCurvature(k-2,u*h*h/6)
        } else {
            var low=0,high=k-1
            while high-low>1 {
                let middle=(low+high)/2
                if knots[middle]<=x { low=middle } else { high=middle }
            }
            let h=gaps[low],a=(knots[high]-x)/h,b=(x-knots[low])/h
            r[low]=a; r[high]=b
            addCurvature(low,a*(a*a-1)*h*h/6)
            addCurvature(high,b*(b*b-1)*h*h/6)
        }
        return r
    }
}

/// 把係數限制在 cᵀβ=0 的子空間。Z 是 Householder 反射去掉第一欄，欄向量為標準正交。
struct SumToZero: Sendable {
    private let v:[Double]
    private let factor:Double

    init(_ c:[Double]) {
        var u=c
        let norm=c.reduce(0) { $0+$1*$1 }.squareRoot()
        u[0]+=c[0]<0 ? -norm : norm
        factor=2/u.reduce(0) { $0+$1*$1 }
        v=u
    }

    /// rowᵀZ。
    func reduce(_ row:[Double]) -> [Double] {
        var p=0.0
        for (a,b) in zip(v,row) { p=p.addingProduct(a,b) }
        p*=factor
        return zip(row,v).dropFirst().map { $0.addingProduct(-p,$1) }
    }
}
