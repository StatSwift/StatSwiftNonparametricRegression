import Foundation

/// 依欄儲存的稠密矩陣。
struct ColumnMatrix: Sendable {
    let rows,columns:Int
    var values:[Double]

    init(rows:Int,columns:Int) {
        self.rows=rows; self.columns=columns
        values=[Double](repeating:0,count:rows*columns)
    }

    subscript(_ i:Int,_ j:Int) -> Double {
        get { values[j*rows+i] }
        set { values[j*rows+i]=newValue }
    }

    func column(_ j:Int) -> ArraySlice<Double> { values[(j*rows)..<((j+1)*rows)] }

    /// 矩陣乘向量，逐列補償加總。
    func multiply(_ b:[Double]) -> [Double] {
        var high=[Double](repeating:0,count:rows),low=high
        for j in 0..<columns {
            let c=b[j],start=j*rows
            for i in 0..<rows {
                let a=values[start+i],term=a*c,next=high[i]+term
                low[i]+=(-term).addingProduct(a,c)+(abs(high[i])>=abs(term) ? (high[i]-next)+term : (term-next)+high[i])
                high[i]=next
            }
        }
        return zip(high,low).map { $0+$1 }
    }

    /// 右乘上三角矩陣。
    func timesUpper(_ u:ColumnMatrix) -> ColumnMatrix {
        var out=ColumnMatrix(rows:rows,columns:u.columns)
        values.withUnsafeBufferPointer { a in
            out.values.withUnsafeMutableBufferPointer { o in
                for j in 0..<u.columns {
                    for k in 0...min(j,columns-1) {
                        let c=u.values[j*u.rows+k]
                        if c==0 { continue }
                        for i in 0..<rows { o[j*rows+i]=o[j*rows+i].addingProduct(c,a[k*rows+i]) }
                    }
                }
            }
        }
        return out
    }

    /// XᵀX 的 (a,b) 內積。
    func dot(_ a:Int,_ b:Int) -> Double {
        values.withUnsafeBufferPointer { v in
            var s=0.0
            for i in 0..<rows { s=s.addingProduct(v[a*rows+i],v[b*rows+i]) }
            return s
        }
    }
}

/// 最小平方問題 ‖A·β−z‖² 經 Householder QR 化成的上三角形式。
struct TriangularForm: Sendable {
    /// p×p 上三角矩陣。
    var r:ColumnMatrix
    /// Qᵀz 的前 p 個元素。
    var target:[Double]
    /// 最小的殘差平方和，即 Qᵀz 其餘元素的平方和。
    var residual:Double
    /// 對角元素的絕對值除以該欄原長度，最小的一個。接近零表示各欄線性相依。
    var smallestPivot:Double

    /// 需要 rows≥columns。
    init(_ a:ColumnMatrix,_ z:[Double]) {
        let m=a.rows,p=a.columns
        var w=a,y=z,pivot=Double.infinity
        w.values.withUnsafeMutableBufferPointer { v in
            y.withUnsafeMutableBufferPointer { y in
                for j in 0..<p {
                    let c=j*m
                    var above=0.0,tail=0.0
                    for i in 0..<j { above=above.addingProduct(v[c+i],v[c+i]) }
                    for i in j..<m { tail=tail.addingProduct(v[c+i],v[c+i]) }
                    let norm=tail.squareRoot(),whole=(above+tail).squareRoot()
                    pivot=min(pivot,whole>0 ? norm/whole : 0)
                    guard norm>0 else { continue }
                    let alpha=v[c+j]>0 ? -norm : norm
                    v[c+j]-=alpha
                    // vᵀv=2·norm·|v_j|
                    let scale=1/(norm*abs(v[c+j]))
                    for k in (j+1)..<max(j+1,p) {
                        let d=k*m
                        var s=0.0
                        for i in j..<m { s=s.addingProduct(v[c+i],v[d+i]) }
                        s *= -scale
                        for i in j..<m { v[d+i]=v[d+i].addingProduct(s,v[c+i]) }
                    }
                    var s=0.0
                    for i in j..<m { s=s.addingProduct(v[c+i],y[i]) }
                    s *= -scale
                    for i in j..<m { y[i]=y[i].addingProduct(s,v[c+i]) }
                    v[c+j]=alpha
                }
            }
        }
        var r=ColumnMatrix(rows:p,columns:p)
        for j in 0..<p { for i in 0...j { r[i,j]=w[i,j] } }
        self.r=r
        target=Array(y.prefix(p))
        residual=y.dropFirst(p).reduce(0) { $0.addingProduct($1,$1) }
        smallestPivot=pivot
    }

    /// R⁻¹，上三角。
    var inverse:ColumnMatrix {
        let p=r.columns
        var u=ColumnMatrix(rows:p,columns:p)
        for j in 0..<p {
            u[j,j]=1/r[j,j]
            for i in stride(from:j-1,through:0,by:-1) {
                var s=0.0
                for k in (i+1)...j { s=s.addingProduct(r[i,k],u[k,j]) }
                u[i,j] = -s/r[i,i]
            }
        }
        return u
    }

    var solution:[Double] {
        let p=r.columns
        var b=target
        for i in stride(from:p-1,through:0,by:-1) {
            var s=b[i]
            for k in (i+1)..<max(i+1,p) { s=s.addingProduct(-r[i,k],b[k]) }
            b[i]=s/r[i,i]
        }
        return b
    }

    /// ‖R·b‖。
    func lengthOfStep(_ b:[Double]) -> Double {
        let p=r.columns
        var total=0.0
        for i in 0..<p {
            var s=0.0
            for j in i..<p { s=s.addingProduct(r[i,j],b[j]) }
            total=total.addingProduct(s,s)
        }
        return total.squareRoot()
    }

    /// log|RᵀR|。
    var logDeterminant:Double {
        2*(0..<r.columns).reduce(0) { $0+log(abs(r[$1,$1])) }
    }
}
