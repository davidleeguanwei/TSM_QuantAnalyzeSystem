無論是總綱還是子規格，要讓 AI 寫出零幻覺、可直接執行的程式碼，每個 Spec 必須包含以下 **5 個強制區塊**：

1. **角色與目標（Objective & Scope）**：明確定義這個模組「做什麼」以及「不做什麼」（例如：模組二只負責純數學計算，嚴禁呼叫任何 LLM API）。
2. **嚴格的輸入與輸出契約（Input / Output Contract）**：使用 Python `Pydantic` 模型或 `TypeScript Interface` 寫死資料格式。這是串接四個階段不出錯的核心。
3. **數學公式與業務邏輯（Exact Formulas & Edge Cases）**：不要只寫「計算夏普比率」，要寫出具體公式（如無風險利率設為多少、年化天數用 252 天、遇到除數為 0 或資料筆數不足 60 筆時如何拋出例外）。
4. **技術棧與套件限制（Tech Stack Constraints）**：指定套件名稱與版本（如 `pandas`, `scipy.stats`, `pydantic v2`, `langgraph`），避免 AI 自行引入過時或冷門套件。
5. **驗收標準（Acceptance Criteria / Unit Tests）**：列出 2～3 個具體的測試案例（例如：輸入一組隨機漫步數據，模組二必須回傳 `is_submartingale = False`）。