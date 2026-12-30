<!-- statswift-guide:start 由 StatSwift 的 Tools/AgentGuides 產生，請勿手改這一段 -->
# StatSwiftNonparametricRegression

無母數迴歸。Nadaraya–Watson 核迴歸、局部線性平滑、留一交叉驗證與一次、二次和穩健 LOESS。另提供局部共變異數、分組與時間雙層驗證。

- 公開入口：`KernelRegression`、`LocalLinearSmoother`、`LoessFit`、`LocalBandwidth`、`LocalKernel`、`LocalValidationPlan`
- 直接使用：[StatSwiftDistributions](https://github.com/StatSwift/StatSwiftDistributions)、[StatSwiftMatrixCore](https://github.com/StatSwift/StatSwiftMatrixCore)
- 建置與測試：在這個 repo 的根目錄執行 `swift test`

StatSwift 一個套件一個 repo，共通規範放在主 repo [StatSwift](https://github.com/StatSwift/StatSwift)。以下的主 repo 文件，同層有 `../StatSwift` 時直接讀本機的檔案；沒有時用連結，需要 GitHub 的讀取權限。

## 必須遵守

- 未經允許不得降低精度，不能將模擬標準誤、跨軟體吻合或開發環境的計時當成精度保證或機型門檻。
- 除非使用者明確要求，禁止自動執行程式碼審查或另派代理、呼叫工具做審查。未執行的審查不得登錄為通過。
- 卡片的 `author_review` 只有作者可以填寫，代理不得加入、更新或刪除。

## 動手之前先讀

- 這個 repo 的 `README.md`：適用範圍、範例與額外的建置需求
- [專案指引](https://github.com/StatSwift/StatSwift/blob/main/AGENTS.md)：語言、測試與驗證紀錄的共通規定
- [統計方法卡規範](https://github.com/StatSwift/StatSwift/blob/main/docs/method-cards.md)：何時要更新方法卡與測試，以及怎麼寫
- [準確度優先的效能規範](https://github.com/StatSwift/StatSwift/blob/main/docs/accuracy-performance.md)

## 改完之後

其他套件可能以 commit 釘選這個套件。在主 repo 的根目錄查詢並測試受影響的下游，同層要有全部的 StatSwift repo，做法與需要的外部函式庫見[工作區驗證](https://github.com/StatSwift/StatSwift/blob/main/docs/workspace-tests.md)：

```sh
python3 Tools/workspace_tests.py --plan --affected StatSwiftNonparametricRegression
python3 Tools/workspace_tests.py --affected StatSwiftNonparametricRegression
```

沒有全部的 repo 時，在回報裡寫明下游還沒有測試。

以上內容由主 repo 的 `Tools/AgentGuides` 產生，不要直接修改。用途、入口、測試指令或相依有變時，在主 repo 更新 `Tools/package_roles.json` 與相依圖，再重新產生。
<!-- statswift-guide:end 手寫的規則放在這一行之後 -->
