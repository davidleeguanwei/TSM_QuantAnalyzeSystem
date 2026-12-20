一、 申請 Google Gemini API Key（推理大腦）

Gemini 透過 [Google AI Studio](https://aistudio.google.com/welcome) 提供 API 服務，免費方案（Free Tier）對個人量化開發與每日盤後掃描已非常充足。

1. **登入控制台**：前往 [Google AI Studio](https://aistudio.google.com/)，使用你的 Google 帳號登入。
2. **建立金鑰**：
    - 點擊畫面左側或右上角的 **「Get API key」**（取得 API 金鑰）。
    - 點擊 **「Create API key」**（建立 API 金鑰）。
    - 選擇 **「Create API key in new project」**（在新的專案中建立金鑰），系統會在幾秒內生成一組以 `AIzaSy...` 開頭的字串。
3. **保存金鑰**：點擊 **Copy** 複製這串金鑰並妥善保存（切勿公開上傳到 GitHub）。

---

二、 申請 Tavily API Key（線上資訊集 \(\mathcal{F}_{t}\) 搜尋引擎）

Tavily 是專為 AI Agent 設計的即時搜尋 API，免費註冊帳號（Researcher 方案）每月提供 **1,000 次免費 API 搜尋額度**，搭配你系統設計的「漏斗節流（只搜 Top 10）」與「當日快取」，完全不會超標。

1. **註冊帳號**：前往 [Tavily 官網](https://tavily.com/)，點擊右上角的 **「Sign Up」** 或 **「Get Started」**（可直接用 Google 或 GitHub 帳號一鍵登入）。
2. **進入儀表板**：登入後會直接進入 **Tavily Dashboard（Overview）** 頁面。
3. **複製金鑰**：
    - 在畫面中央的 **API Keys** 區塊，系統預設已經為你產生一組 `default` 金鑰，格式為 `tvly-...` 開頭的字串。
    - 點擊旁邊的眼睛圖示或 **Copy** 按鈕即可複製。

---

三、 選用金鑰（台股備援與手機推播）

這兩項屬於選用（Optional），即使先不填寫，系統依然能透過 `yfinance` 抓取台股並正常在 Streamlit 網頁版運作：

- **`FINMIND_TOKEN`（台股數據備援）**：前往 [FinMind 官網](https://finmindtrade.com/) 免費註冊會員，登入後在會員中心即可看到一串 API Token（免費版每小時有 600 次請求額度）。
- **`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`（每日盤後手機推播）**：
    1. 在 Telegram 搜尋官方機器人 `@BotFather`，輸入 `/newbot` 並依指示命名，即可獲得 `BOT_TOKEN`。
    2. 搜尋 `@userinfobot` 並點擊 Start，機器人會直接回傳你的數字 `Id`（即 `CHAT_ID`）。記得先去你剛建立的新機器人對話框按一下 **Start**，它才能傳訊息給你。

---

四、 設定專案的 `.env` 檔案

回到你的 **Antigravity** 專案根目錄，建立環境變數檔案並填入剛才取得的金鑰：

1. **建立 `.env` 檔**：將專案中的 `.env.example` 複製一份，並重新命名為 `.env`（注意前面有一個小數點）。
2. **填入以下內容**：

env

```
# === 必填核心金鑰 ===
GEMINI_API_KEY="AIzaSy你的Gemini金鑰貼在這裡"
TAVILY_API_KEY="tvly-你的Tavily金鑰貼在這裡"

# === 模型設定 (預設使用 Gemini 2.5 Pro) ===
DEFAULT_LLM_MODEL="gemini/gemini-2.5-pro"

# === 選用設定 (台股備援與 Telegram 推播，暫不使用可留空) ===
FINMIND_TOKEN=""
TELEGRAM_BOT_TOKEN=""
TELEGRAM_CHAT_ID=""
```

請謹慎使用程式碼。

⚠️ 安全防呆檢查（必做）

在專案根目錄檢查是否有 `.gitignore` 檔案，並確保裡面包含以下兩行，防止未來將程式碼推送到 GitHub 時意外洩漏 API Key：

text

```
.env
.cache/
```