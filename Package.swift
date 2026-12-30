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
                 revision: "ba839b4aebac74e4ebcc806ae596075627513c40"),
        .package(url: "https://github.com/StatSwift/StatSwiftDistributions.git",
                 revision: "69f5f630387b9b6add75e1f953605e3f135bd26e")
    ],
    targets: [
        .target(name: "StatSwiftNonparametricRegression", dependencies: [
            .product(name: "StatSwiftMatrixCore", package: "StatSwiftMatrixCore"),
            .product(name: "StatSwiftDistributions", package: "StatSwiftDistributions")
        ]),
        .testTarget(name: "StatSwiftNonparametricRegressionTests", dependencies: ["StatSwiftNonparametricRegression"])
    ]
)
