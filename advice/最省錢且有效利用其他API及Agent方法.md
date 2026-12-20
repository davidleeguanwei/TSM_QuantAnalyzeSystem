結合你前面的開發規劃，在測試與正式運行階段最划算的策略是：**「歷史股價全走免費開源組合（`$0`），**[Tavily](https://tavily.com/) **採用『免費額度＋按量隨用隨付（Pay-As-You-Go）』，不綁死高價月租費」**。

透過這種精準控管，連同前面提到的 Google AI Pro 開發訂閱，你整套系統**平均每個月的總花費大約落在 NT$650 ～ NT$900 之間**。

---

一、 各模組最省錢且額度充足的方案搭配

1. 歷史股價資料層：**完全免費（`$0 / 月`）**

你其實不需要花錢訂閱 [Polygon.io](http://polygon.io/)（Massive）或 FinMind 的付費版，只要用對免費組合就能拿到完整還原權息歷史股價：

- **美股＋台股主資料源（`yfinance`）**：完全免費、免 API Key，直接支援台股（`.TW` / `.TWO`）與美股多年期歷史日線，且內建 `auto_adjust=True` 自動還原除權息，完全滿足 Submartingale 統計檢定與回合 5 歷史回測需求。
- **台股輔助資料源（[FinMind](https://finmindtrade.com/) 免費註冊版）**：免費註冊拿 Token 後每小時有 **600 次請求額度**，用來查詢台股中文公司名稱、三大法人買賣超與除權息公告已綽綽有餘（若需要更穩定的全市場還原股價回測，測試期偶爾單月購買一次 Backer 方案約 NT$699 即可，平時不需常駐訂閱）。 [[1](https://homuchen.com/posts/finmind-taiwan-stock-api-guide/), [2](https://finlab.finance/vs/finmind)]

2. 線上資訊集搜尋層（Tavily）：**免費 1,000 Credits ＋ Pay-As-You-Go 隨用隨付**

- **計費規則注意**：Tavily 免費方案每月送 **1,000 Credits**；基本搜尋（`basic`）每次扣 1 Credit，進階搜尋（`advanced`）每次扣 **2 Credits**。 [[1](https://www.tinyfish.ai/blog/tavily-pricing), [2](https://www.activepieces.com/blog/tavily-api-pricing-credits-and-rate-limits-2026)]
- **別急著訂 $30/月（約 NT$960）的 Project 方案**：直接開啟 Tavily 的 [Pay-As-You-Go](https://help.tavily.com/articles/3950309978-understanding-pay-as-you-go-and-billing-resets)**（隨用隨付，$0.008 / Credit）**。它會先扣完你每月的 1,000 免費額度，超出後才按次計費（每次進階搜尋僅 $0.016 美元，約台幣 0.5 元）。 [[1](https://www.tinyfish.ai/blog/tavily-pricing)]
- **實戰省額度技巧**：
    
    1. 在 `01_DATA_INGESTION.md` 開發測試期，先將 `search_depth` 設為 `"basic"`（額度直接變兩倍，可搜 1,000 次），等回合 4 正式上線再切回 `"advanced"`。
    2. 靠我們的「漏斗節流」設計，每天台美股各只對通過初篩的 Top 10 搜尋（每檔 2 個 Query），一個月（22 個交易日）總消耗約 1,760 Credits，扣除免費 1,000 Credits 後，實際自費只需約 **$6 美元（約 NT$195）**。 [[1](https://www.activepieces.com/blog/tavily-api-pricing-credits-and-rate-limits-2026)]
    

3. AI 推理與開發環境（Google AI）：**Google AI Pro 訂閱（約 `NT$650 / 月`）**

- 這筆費用同時包辦了你在 Antigravity 寫程式的高階模型額度，以及每月贈送的 **$10 美元 Google Cloud / GenAI API 抵免金**，足以全額覆蓋你每天跑 Gemini 2.5 Pro 股票分析的 API 費用。

---

二、 每月平均總花費預算總表

| 費用項目                                                | 推薦選擇方案                                                 | 開發與密集測試期 _(含跑歷史回測)_            | 日常穩定運行期 _(每日盤後自動掃描)_  |
| --------------------------------------------------- | ------------------------------------------------------ | ------------------------------ | --------------------- |
| **開發與 AI 推理**  <br>_(Antigravity + Gemini 2.5 Pro)_ | **Google AI Pro** + AI Studio Tier 1 _(含贈送 $10 抵免額)_   | ~NT$650                        | ~NT$650               |
| **線上新聞檢索**  <br>_(Tavily Search API)_               | **Free 1,000 Credits** + Pay-As-You-Go ($0.008/credit) | ~NT$150 – NT$300 _(視回測切點數量而定)_ | ~NT$150 – NT$200      |
| **歷史股價與財報**  <br>_(yfinance + FinMind)_             | **完全免費方案** _(FinMind 免費 Token 600次/hr)_                | NT$0                           | NT$0                  |
| **自動化排程主機**  <br>_(GitHub Actions)_                 | **GitHub 免費額度** _(公開庫免費 / 私有庫每月 2,000 分鐘)_             | NT$0                           | NT$0                  |
| **每月預估總計**                                          | —                                                      | **約 NT$800 – NT$950**          | **約 NT$800 – NT$850** |

💡 給你的最佳行動建議

在開發初期（回合 1 到回合 4），**先一毛錢都不用多花在資料與搜尋工具上**，直接用 [Tavily](https://tavily.com/) 免費的 1,000 Credits 與 `yfinance` + FinMind 免費版把整套系統跑通；等到進入回合 5 要大規模跑歷史驗證（Backtesting）時，再到 Tavily 後台綁卡開啟 Pay-As-You-Go 並設定 **$10 美元的每月花費上限（Spending Limit）**，就能在絕對不爆預算的前提下把系統調校到最佳狀態。