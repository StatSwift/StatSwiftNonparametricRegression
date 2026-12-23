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
                 revision: "364d0990735659bde9c37070dea9e37b31d9e329")
    ],
    targets: [
        .target(name: "StatSwiftNonparametricRegression", dependencies: [
            .product(name: "StatSwiftMatrixCore", package: "StatSwiftMatrixCore")
        ]),
        .testTarget(name: "StatSwiftNonparametricRegressionTests", dependencies: ["StatSwiftNonparametricRegression"])
    ]
)
