# 02_QUANT_ENGINE: Submartingale 量化統計檢定與計分引擎規格

## 1. 模組目標與職責邊界 (Objective & Scope)
本模組接收階段一產出的 `StockRawBundle`，針對其還原權息價格序列（Adjusted Close）進行嚴格的計量統計檢定，判斷該標的在統計意義上是否具備 **Submartingale（下鞅）** 特性（即具備顯著為正的漂移項 $\mu > 0$ 且無嚴重波動率拖累或體制轉變警訊），並計算標準化的 `quant_score`（0–100 分），輸出為 `QuantCheckResult`。

### 職責邊界 (Guardrails)
- **純確定性數學運算 (Deterministic Math Only)**：本模組只使用 `numpy`、`pandas` 與 `scipy.stats` 進行計算，**嚴禁**呼叫任何 LLM API 或外部網路請求。
- **時間序列順序保證**：計算前必須強制將 `prices` 依據 `date` 由舊到新（Ascending）排序，防止因資料源順序顛倒導致報酬率正負號反轉。

---

## 2. 輸入與輸出契約 (Input / Output Contract)
- **輸入資料**：`bundle: StockRawBundle`（定義於 `models/schemas.py`，保證 `len(bundle.prices) >= 60`）
- **可選設定參數 (`QuantConfig`)**：
  - `trading_days_per_year: int = 252`（台股與美股統一採用 252 個交易日進行年化）
  - `risk_free_rate_tw: float = 0.015`（台股無風險利率預設 1.5%）
  - `risk_free_rate_us: float = 0.040`（美股無風險利率預設 4.0%）
  - `significance_level: float = 0.05`（單尾 t 檢定顯著水準 $\alpha = 0.05$）
  - `max_volatility_spike_ratio: float = 1.4`（近 20 日波動率相對於全樣本波動率的最大容許倍數）
- **輸出格式**：`QuantCheckResult`（定義於 `models/schemas.py`）

---

## 3. 核心數學公式與統計定義 (`engines/quant_filter.py`)

設還原收盤價序列為 $P_0, P_1, \dots, P_N$（共 $N+1$ 個交易日，$N = \text{sample\_days} - 1$）。

### 3.1 日對數報酬率與年化指標 (Log Returns & Annualization)
為消除算術平均造成的波動率拖累（Volatility Drag），所有報酬率計算強制使用自然對數：
1. **日對數報酬率 ($r_t$)**：
   $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right), \quad t = 1, 2, \dots, N$$
2. **日均對數報酬 ($\bar{r}$) 與日標準差 ($s$)**：
   $$\bar{r} = \frac{1}{N} \sum_{t=1}^{N} r_t, \quad s = \sqrt{\frac{1}{N-1} \sum_{t=1}^{N} (r_t - \bar{r})^2}$$
3. **年化對數報酬率 (`annualized_log_return`)**：
   $$\mu_{\text{ann}} = \bar{r} \times 252$$
4. **年化波動率 (`annualized_volatility`)**：
   $$\sigma_{\text{ann}} = s \times \sqrt{252}$$
5. **夏普比率 (`sharpe_ratio`)**：
   $$\text{Sharpe} = \frac{\mu_{\text{ann}} - R_f}{\sigma_{\text{ann}}}$$
   *(註：依據 `bundle.market` 選擇 $R_f = 0.015$ 或 $0.040$；若 $\sigma_{\text{ann}} == 0$，回傳 `0.0`)*

### 3.2 Submartingale 單尾假設檢定 (One-Tailed t-Test)
檢驗樣本的真實期望漂移 $\mu$ 是否顯著大於 0：
- **虛無假設 ($H_0$)**：$\mu \le 0$（股價為 Martingale 隨機漫步或 Supermartingale 下跌趨勢）
- **對立假設 ($H_1$)**：$\mu > 0$（股價具備顯著正向漂移，符合 Submartingale 條件）
- **檢定統計量 (`t_statistic`) 與單尾 `p_value`**：
  使用 `scipy.stats.ttest_1samp(r_array, popmean=0.0, alternative='greater')` 直接取得 `t_statistic` 與單尾 `p_value`。

### 3.3 最大回撤 (`max_drawdown`)
衡量歷史上從波峰到波谷的最大資本縮水幅度（必須為 $\le 0$ 的浮點數）：
1. 計算累積淨值曲線：$V_t = \frac{P_t}{P_0}$
2. 計算歷史滾動最高點：$M_t = \max_{0 \le k \le t} V_k$
3. 計算每日回撤比例：$DD_t = \frac{V_t - M_t}{M_t}$
4. `max_drawdown` $= \min_{0 \le t \le N} DD_t$

### 3.4 漂移穩定度與體制轉變指標 (Drift Consistency & Regime Shift Indicators)
1. **滾動視窗正報酬比例 (`positive_window_ratio`)**：
   計算 60 日滾動平均對數報酬率大於 0 的視窗佔總視窗數的比例（介於 `0.0` 到 `1.0`），避免單日暴漲掩蓋長期陰跌。
2. **近 60 日累積對數報酬 (`return_60d`)**：
   $$R_{60} = \ln\left(\frac{P_N}{P_{N-60}}\right)$$
   *(用於偵測過去 1 年雖漲但近一季已見頂反轉的動能背離)*
3. **短期波動率突增比 (`volatility_spike_ratio`)**：
   設 $s_{20}$ 為最近 20 個交易日的日對數報酬率標準差：
   $$\text{SpikeRatio} = \frac{s_{20}}{s}$$
   *(用於偵測高檔爆量劇烈震盪或動能崩盤前兆)*

---

## 4. 篩選門檻與量化綜合計分公式 (Filtering & Scoring)

### 4.1 通過初篩判定 (`is_statistically_submartingale`)
必須**同時滿足**以下五項硬性條件（含體制轉變防禦濾網），才判定為 `True`：
1. **統計顯著性**：`p_value < 0.05`（在 95% 信賴水準下拒絕隨機漫步假設）
2. **實質經濟報酬**：`annualized_log_return > 0.05`（年化對數報酬率至少大於 5%）
3. **歷史最大回撤限制**：`max_drawdown > -0.35`（過去一年最大回撤不超過 35%，排除極端暴起暴落的妖股）
4. **短期動能一致濾網**：`return_60d > 0.0`（過去 1 年上漲的同時，近 60 個交易日累積對數報酬率必須為正，排除高檔見頂反轉）
5. **波動率穩定濾網**：`volatility_spike_ratio <= 1.4`（近 20 日波動率不得超過全樣本平均波動率的 1.4 倍，排除高檔爆量劇烈震盪）

### 4.2 量化綜合評分 (`quant_score`, 0–100 分)
為方便排序並進入 Stage 3 的 AI 評估，依下列四項維度加權計算總分：

| 評分維度 | 權重 | 計算與正規化公式 (Clip 到 `[0, 1]`) |
| :--- | :---: | :--- |
| **1. 統計顯著性 ($S_{\text{stat}}$)** | **35%** | $\text{clip}\left(\frac{t\text{-stat}}{3.5}, 0.0, 1.0\right)$ *(當 $t \ge 3.5$ 時拿滿分)* |
| **2. 風險調整報酬 ($S_{\text{sharpe}}$)** | **30%** | $\text{clip}\left(\frac{\text{Sharpe}}{2.5}, 0.0, 1.0\right)$ *(夏普比率 $\ge 2.5$ 時拿滿分)* |
| **3. 漂移穩定度 ($S_{\text{cons}}$)** | **20%** | `positive_window_ratio` *(滾動視窗正報酬比例，直接介於 0–1)* |
| **4. 下檔風險控制 ($S_{\text{mdd}}$)** | **15%** | $\text{clip}\left(1.0 + \frac{\text{max\_drawdown}}{0.40}, 0.0, 1.0\right)$ *(回撤 0% 得 1 分，回撤 -40% 以下得 0 分)* |

$$\text{quant\_score} = \text{round}\Big(100 \times (0.35 S_{\text{stat}} + 0.30 S_{\text{sharpe}} + 0.20 S_{\text{cons}} + 0.15 S_{\text{mdd}}), 2\Big)$$

---

## 5. 技術實作與邊界防呆 (Edge Cases)
1. **零波動率或常數價格**：若某股票長期停牌或價格完全無波動（`s == 0` 或 `np.isnan(t_stat)`），不得拋出 `ZeroDivisionError`，應直接回傳 `t_statistic = 0.0`, `p_value = 1.0`, `is_statistically_submartingale = False`, `quant_score = 0.0`。
2. **價格非正數防呆**：若資料源異常出現 `close <= 0` 的價格，計算 `np.log` 前必須拋出 `InvalidPriceDataError`。
3. **樣本不足 61 天防呆**：因 `return_60d` 需要至少 61 筆收盤價（60 個交易日報酬），模組契約已保證 `len(bundle.prices) >= 60`；若剛好只有 60 筆，則以 `P_N / P_0` 計算區間報酬。
4. **批次處理介面**：提供 `evaluate_batch(bundles: List[StockRawBundle]) -> List[QuantCheckResult]` 函式，自動依據 `quant_score` 由高到低排序回傳。

---

## 6. 驗收標準與單元測試 (`tests/test_quant_engine.py`)
完成程式碼後，必須使用合成數據（Synthetic Data）通過以下 5 項自動化測試：
1. **強勢 Submartingale 測試**：生成 252 天幾何布朗運動數據，設定年化漂移 $\mu = 0.30$、波動率 $\sigma = 0.15$（平穩波動且近 60 日為正）。驗證 `is_statistically_submartingale == True`，且 `p_value < 0.01`、`quant_score > 75`。
2. **純隨機漫步 (Martingale) 測試**：生成 252 天零漂移（$\mu = 0.0, \sigma = 0.20$）隨機數據（固定隨機種子）。驗證 `is_statistically_submartingale == False`。
3. **體制轉變（高檔見頂動能背離）攔截測試**：前 190 天穩定上漲（使全年 $p\text{-value} < 0.05$），但最近 60 天持續下跌（`return_60d < 0`）。驗證即使全年統計顯著，`is_statistically_submartingale` 仍必須回傳 `False`。
4. **體制轉變（波動率突增崩盤）攔截測試**：前 230 天低波動上漲，最近 20 天波動率暴增超過 1.4 倍（`volatility_spike_ratio > 1.4`）。驗證 `is_statistically_submartingale` 必須回傳 `False`。
5. **零波動邊界測試**：輸入 100 天收盤價皆為 `100.0` 的序列，驗證程式正常回傳 `quant_score == 0.0` 且不產生 `NaN` 或例外崩潰。
