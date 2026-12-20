針對你的開發場景，最省錢且最有效利用 Token 額度的黃金組合是：**「訂閱一張個人版** [Google AI Pro](https://one.google.com/intl/zh-TW_tw/about/articles/3-ways-to-use-google-ai-plans/)**（每月約 NT$650），同時在** [Google AI Studio](https://aistudio.google.com/welcome) **綁定信用卡開通 Pay-as-you-go（Tier 1 按量計費）」**。 
由於你的專案同時包含「**開發期**（讓 Antigravity 幫你寫這 5 個回合的程式）」與「**執行期**（你寫好的 Python 系統每天呼叫 API 分析股票）」，這兩邊的計費機制是完全分開的： [[1](https://antigravity.google/docs/plans/?hl=zh-tw), [2](https://support.google.com/googleone/answer/14534406?hl=zh-Hant), [3](https://bilt.me/blog/google-ai-studio-pricing)]

---

一、 雙軌配額解析：如何一魚兩吃、把額度榨到極致？

1. 開發期（寫程式用）：訂閱 `Google AI Pro`（月費約 NT$650）

- **Antigravity 額度大幅解鎖**：免費版在 Antigravity 每週只有基礎額度，且只能用輕量模型（如 Gemini 4 Hydrogen）；升級成付費 [Google AI Pro](https://one.google.com/intl/zh-TW_tw/about/articles/3-ways-to-use-google-ai-plans/) 後，不僅每 5 小時就會重新整理一次高額配額，還能直接解鎖最高階推理模型（包含 Gemini 2.5 Pro 與最新的 Gemini 4 Carbon / Neon）來幫你架構與除錯。
- **隱藏版神級福利（每月 $10 美元 API 抵免金）**：訂閱 Google AI Pro 會自動解鎖 **Google Developer Program** 會員資格，裡面包含**每月 $10 美元（約 NT$320）的 Google Cloud / GenAI 免費抵免額**，可以直接領取並折抵你寫在 Python 程式裡的 Gemini API 帳單！等於實質月費直接砍半。

2. 執行期（你的股票系統跑分析用）：開啟 `Google AI Studio 付費 Tier 1`

- 為什麼不能只用免費 API？因為免費版 API 有嚴格的每分鐘請求上限（RPM 僅約 2～5 次）與每日上限，當你的系統用 `asyncio.Semaphore(3)` 並發掃描 Top 10 股票或跑歷史回測時，免費版會立刻噴出 `429 Rate Limit` 錯誤。
- **升級 Tier 1（無月費，用多少算多少）**：在 [Google AI Studio](https://aistudio.google.com/) 綁定信用卡升級為 **Pay-as-you-go（Tier 1）**，沒有任何基本月費，而且依然優先消耗免費額度，超出後才計費（剛好用上面送的 $10 美元抵免金扣抵）。
- **實際花費極低**：以你這套系統的規模，透過 `04_DASHBOARD_ALERT.md` 設計的「漏斗節流（每天只對通過初篩的 Top 10 股票呼叫 LLM）」，一檔股票輸入約 3,000 tokens、輸出約 500 tokens，每天掃描 10 檔股票的 API 成本只有 **約 $0.08 美元（不到台幣 3 元）**，一個月下來甚至用不完贈送的 $10 美元額度。

---

二、 兩大省 Token 實戰技巧（寫進開發習慣裡）

1. **在 Antigravity 寫程式時：善用「每回合開新對話」**
    - 因為你已經把架構拆成 `00` 到 `05` 共六份規格書，**每次進入下一個開發回合時，務必在 Antigravity 開啟一個全新的 Agent Session**，只 `@` 引用該回合需要的 1～2 份 `.md` 檔。
    - 切勿從回合 1 到回合 5 都在同一個超長對話框裡繼續聊，否則每次送出訊息都會把前面幾萬字的歷史程式碼重新計費一次，瞬間燒光 5 小時配額。
2. **在 Python 程式跑推論時：開啓「結構化輸出」＋「低溫度（Temperature=0.1）」**
    - 我們在 `03_AI_AGENT_EVAL.md` 已經設定 `temperature=0.1` 並強制輸出精簡 JSON（限制 300 字摘要）。這能大幅減少模型在背景進行無謂發散思考（Thinking Tokens）的消耗，同時避免輸出長篇大論的廢話（Output Token 單價通常是 Input 的 4～8 倍，精簡輸出最省錢）。

---

三、 方案選擇對照表

| 需求階段                                   | 推薦方案                                    | 費用結構                         | 為什麼最適合你？                                       |
| -------------------------------------- | --------------------------------------- | ---------------------------- | ---------------------------------------------- |
| **開發與除錯階段**  <br>_(在 Antigravity 寫程式)_ | **Google AI Pro 訂閱**                    | 約 **NT$650 / 月**             | 每 5 小時刷新高配額、可用高階推理模型，且**每月倒貼送 $10 美元 API 額度**。 |
| **系統日常運行階段**  <br>_(Python 呼叫 API 掃股)_ | AI Studio Tier 1  <br>_(Pay-as-you-go)_ | **按量計費**  <br>_(可用贈送額度全額折抵)_ | 解鎖每分鐘高並發請求限制（不卡 `429` 錯誤），且資料不會被用來訓練公開模型。      |
| **大規模歷史回測**  <br>_(一次掃幾百個歷史切點)_        | **Gemini Batch API**  <br>_(批次非同步模式)_   | **標準 API 價格再打 5 折**          | 跑回合 5 歷史驗證不需即時秒回，改走 Batch 模式可省下 50% Token 費用。  |

_(註：升級 Google AI Pro 後，記得前往 [Google Developer Program](https://developers.google.com/program) 頁面手動點擊領取每月的 Google Cloud / GenAI 抵免額，並將它綁定到你建立 Gemini API Key 的同一個 Google Cloud 專案上，系統就會自動從抵免額扣款。)_