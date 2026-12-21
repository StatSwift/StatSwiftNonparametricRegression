// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "StatSwiftNonparametricRegression",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "StatSwiftNonparametricRegression", targets: ["StatSwiftNonparametricRegression"])
    ],
    dependencies: [
        .package(url: "https://github.com/StatSwift/StatSwiftMatrixCore.git",
                 revision: "a9a6f8220150dfbd48d7c30524c80ce23fb77cbe")
    ],
    targets: [
        .target(name: "StatSwiftNonparametricRegression", dependencies: [
            .product(name: "StatSwiftMatrixCore", package: "StatSwiftMatrixCore")
        ]),
        .testTarget(name: "StatSwiftNonparametricRegressionTests", dependencies: ["StatSwiftNonparametricRegression"])
    ]
)
