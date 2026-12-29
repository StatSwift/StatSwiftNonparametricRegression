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
                 revision: "e2aec6c350d709d54d2ca978683853059d2babb2"),
        .package(url: "https://github.com/StatSwift/StatSwiftDistributions.git",
                 revision: "be42f9f91b26f7719e7a55cd072f8e7f6deac2c4")
    ],
    targets: [
        .target(name: "StatSwiftNonparametricRegression", dependencies: [
            .product(name: "StatSwiftMatrixCore", package: "StatSwiftMatrixCore"),
            .product(name: "StatSwiftDistributions", package: "StatSwiftDistributions")
        ]),
        .testTarget(name: "StatSwiftNonparametricRegressionTests", dependencies: ["StatSwiftNonparametricRegression"])
    ]
)
