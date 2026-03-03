# Insurance-RAG: 旅遊不便險 LLM 治理系統


## 專案概述 (Executive Summary)

本專案針對金融保險業（產險）導入生成式 AI 時面臨的系統性風險，設計了一套具備 **「確定性治理 (Deterministic Governance)」** 的 RAG (Retrieval-Augmented Generation) 系統。

相較於傳統依賴 Prompt Engineering 的軟性約束，本系統實作了 **Deterministic Validation Loop (確定性驗證迴圈)**，將 LLM 的隨機性輸出轉化為受程式碼嚴格控管的結構化數據，徹底解決保險條款問答中常見的「跨條引用錯誤」、「數值捏造（幻覺）」與「不保事項遺漏」等致命合規風險。

---

## 核心架構與亮點 (Core Architecture & Highlights)

本系統架構分為三大層級，每層皆針對保險文本特性進行工程優化：

### 1. 資料設計層：法律結構導向的 Chunking (Precision Boundary Detection)
放棄市面常見的 LangChain 固定字數/語意切割器，改採 **One Article = One Chunk（一條文一區塊）** 策略。
* **精準邊界偵測**：針對保險 PDF 獨特的排版特徵，設計嚴格正則匹配 `(?m)^\s*(第...條)\s+`。此工程手段精準排除了內文「跨條引用（如：依據第二十七條...）」造成的誤切陷阱，確保法條上下文邏輯 100% 完整。
* **驗證賦能**：將 `article_id` 獨立提取為 Ground Truth Key，為後續的「引用層」自動化驗證提供絕對對齊基準。

### 2. 檢索與推理層：混合檢索與 Prompt Caching
* **三層檢索管線**：`BM25 (字級別中文分詞)` + `ChromaDB (Cosine 語意向量)` → `RRF (Reciprocal Rank Fusion) 融合排序` → `Claude 4.6 Sonnet 重排 (Rerank)`。
* **FinOps 成本優化**：利用 Anthropic Prompt Caching 標記 System Prompt 與 Context。經 Benchmark 實測，在快取命中時可**節省高達 97% 的輸入 Token 成本**。

### 3. 治理與防護層：Deterministic Validation Loop (本專案核心)
不依賴脆弱的 Regex 關鍵字掃描，而是透過 Anthropic Tool Use 強制模型輸出 Pydantic JSON Schema，並於程式碼層級進行 **硬性業務邏輯驗證 (Semantic & Logic Validation)**：
* **結構層 (Schema Enforcement)**：強制規範 `thought_process`、`citations`、`has_exclusion` 等欄位之型別與存在性。
* **數值層 (Numeric Consistency)**：自動提取 LLM 生成之賠償金額、延誤時數等阿拉伯數字，與檢索到之條文原文進行集合比對 (Set Intersection)，**從根本上阻斷「4小時捏造為6小時」的數值幻覺**。
* **引用層 (Citation Grounding)**：核對 LLM 引用的條號是否真實存在於本次檢索的 Metadata 範圍內，防止跨條引用。
* **自動修正閉環 (Self-Healing)**：任一驗證失敗，系統將精準攔截異常，並透過 Feedback Injection 將結構化錯誤訊息餵回 LLM 觸發 Retry (max_retries=3)，直到輸出完全合規。

---

## 專案結構 (Project Structure)

```text
├── ingestion.py        # 資料攝取層：PDF 解析、邊界約束切割、ChromaDB 向量化
├── retrieval.py        # 檢索層：BM25 + 向量混合檢索與 RRF 融合演算法
├── orchestrator.py     # 編排與治理層：Schema 定義、Tool Use 呼叫、三層防護閘門與 Retry 迴圈
├── benchmark.py        # 效能與 FinOps 測試：評估快取成本節省與防護通過率
├── requirements.txt    # 專案依賴套件
└── 海外旅行不便險條款.pdf # 測試用之產險條款 Ground Truth
技術堆疊 (Tech Stack)
LLM / SDK: Anthropic API (Claude 4.6 Sonnet), Prompt Caching, Tool Use

Validation: Pydantic V2

Vector DB: ChromaDB

Retrieval: rank_bm25, sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2)

Document Processing: pypdf, Regex

快速啟動 (Getting Started)
1. 環境安裝

Bash
git clone <repository_url>
cd <repository_folder>
pip install -r requirements.txt
2. 環境變數設定
於專案根目錄建立 .env 檔案，並填入您的 API Key：

程式碼片段
ANTHROPIC_API_KEY=your_api_key_here
3. 資料攝取與建庫 (Data Ingestion)
執行攝取腳本，系統將自動解析 PDF、進行邊界約束切割，並寫入 ChromaDB：

Bash
python ingestion.py
(支援 --force 參數以強制重建資料庫)

4. 執行問答與防護展示 (Run Orchestrator)

Bash
python orchestrator.py
執行後將自動運行預設的保險理賠測試題，您可於終端機觀察到系統的檢索過程、Schema 驗證、數值防護攔截（若觸發）以及最終合規輸出與 Token 成本分析。

5. 執行基準測試 (Benchmark)

Bash
python benchmark.py
量化評估純關鍵字搜尋與混合防護架構的差異，並展示 Prompt Caching 的實際節省費用。