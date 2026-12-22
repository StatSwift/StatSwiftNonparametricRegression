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
                 revision: "003a72ddfb0ef3a698e177f5ee49b92356bdf2d2")
    ],
    targets: [
        .target(name: "StatSwiftNonparametricRegression", dependencies: [
            .product(name: "StatSwiftMatrixCore", package: "StatSwiftMatrixCore")
        ]),
        .testTarget(name: "StatSwiftNonparametricRegressionTests", dependencies: ["StatSwiftNonparametricRegression"])
    ]
)
