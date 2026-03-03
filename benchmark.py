"""
基準測試模組

比較兩種檢索策略的效能，並量化 Prompt Caching 的成本節省：

  策略 A：純 BM25 關鍵字搜尋（無重排、無防護）
  策略 B：混合搜尋 + Claude 重排 + 幻覺防護

快取成本節省展示方式：
  - 每個查詢執行兩輪（第一輪建立快取，第二輪命中快取）
  - 比較有快取 vs. 無快取的理論費用差異

Token 計數：
  - 主要使用 Anthropic API 回傳的實際 usage 統計（最精確）
  - 輔助使用 tiktoken cl100k_base 估算（預攝取階段預估用）
"""

import os
import time
from dataclasses import dataclass, field

import tiktoken
from dotenv import load_dotenv

from orchestrator import InsuranceRAGOrchestrator

# 載入 .env 環境變數
load_dotenv()

# ── Claude Sonnet 定價──────────────
PRICING = {
    "input"       : 3.00,   # 一般輸入 token
    "output"      : 15.00,  # 輸出 token
    "cache_write" : 3.75,   # 快取建立（寫入）token（= 輸入 × 1.25）
    "cache_read"  : 0.30,   # 快取讀取 token（= 輸入 × 0.10，節省 90%）
}

# 測試查詢集（涵蓋延誤、遺失、不保事項、縮短、護照五種情境）
TEST_QUERIES = [
    "班機延誤多久可以申請理賠？最高賠付金額為何？",
    "行李遺失或損毀的保障範圍和賠償上限為何？",
    "旅遊不便險的特別不保事項有哪些？",
    "護照或旅行證件遺失的相關保障規定？",
    "旅程縮短的賠償條件與計算方式為何？",
]

# ── tiktoken 估算工具 ─────────────────────────────────────────────────
# 說明：Claude 使用自有分詞器，tiktoken 為近似估算，誤差約 ±10%
_tiktoken_enc = tiktoken.get_encoding("cl100k_base")


def estimate_tokens_tiktoken(text: str) -> int:
    """
    使用 tiktoken cl100k_base 估算文字的 token 數量。

    注意：此為 OpenAI 分詞器，對 Claude 模型為近似值。
    實際計費以 API 回傳的 usage 為準。

    參數：
        text: 任意文字字串

    回傳：
        估算 token 數量
    """
    return len(_tiktoken_enc.encode(text))


# ── 費用計算 ─────────────────────────────────────────────────────────

def calculate_cost_with_cache(usage: dict) -> float:
    """
    依 Anthropic 快取定價計算實際 API 費用（USD）。

    公式：
      cost = input_tokens       × $3.00/1M
           + output_tokens      × $15.00/1M
           + cache_write_tokens × $3.75/1M
           + cache_read_tokens  × $0.30/1M

    參數：
        usage: API 回傳的 usage 字典

    回傳：
        費用（USD，浮點數）
    """
    return (
        usage.get("input_tokens",                0) * PRICING["input"]        / 1_000_000
      + usage.get("output_tokens",               0) * PRICING["output"]       / 1_000_000
      + usage.get("cache_creation_input_tokens", 0) * PRICING["cache_write"]  / 1_000_000
      + usage.get("cache_read_input_tokens",     0) * PRICING["cache_read"]   / 1_000_000
    )


def calculate_cost_without_cache(usage: dict) -> float:
    """
    計算若未啟用 Prompt Caching 的理論費用（USD）。

    將所有輸入 token（含快取建立與讀取）均視為一般輸入計費，
    用於與啟用快取後的實際費用進行對比。

    參數：
        usage: API 回傳的 usage 字典

    回傳：
        理論費用（USD，浮點數）
    """
    total_input = (
        usage.get("input_tokens",                0)
      + usage.get("cache_creation_input_tokens", 0)
      + usage.get("cache_read_input_tokens",     0)
    )
    return (
        total_input                            * PRICING["input"]  / 1_000_000
      + usage.get("output_tokens", 0)          * PRICING["output"] / 1_000_000
    )


# ── 資料結構 ─────────────────────────────────────────────────────────

@dataclass
class QueryResult:
    """單次查詢結果記錄"""
    query              : str
    strategy           : str    # "keyword" 或 "hybrid"
    round_             : int    # 1 = 首輪（快取建立）; 2 = 次輪（快取命中）
    elapsed_sec        : float
    usage              : dict
    passed_guardrail   : bool
    context            : str    # <--- [修改] 儲存上下文以供後續 Token 估算
    cost_with_cache    : float = field(init=False)
    cost_without_cache : float = field(init=False)

    def __post_init__(self):
        self.cost_with_cache    = calculate_cost_with_cache(self.usage)
        self.cost_without_cache = calculate_cost_without_cache(self.usage)


# ── 核心測試邏輯 ─────────────────────────────────────────────────────

def run_single_query(
    orchestrator: InsuranceRAGOrchestrator,
    query       : str,
    use_hybrid  : bool,
    round_      : int,
) -> QueryResult:
    """
    執行單次查詢並記錄結果。

    參數：
        orchestrator: 已初始化的 RAG 編排器
        query       : 測試查詢字串
        use_hybrid  : True = 混合+防護；False = 純關鍵字
        round_      : 測試輪次（1 或 2）

    回傳：
        QueryResult 資料物件
    """
    strategy = "hybrid" if use_hybrid else "keyword"

    t0 = time.perf_counter()
    result = orchestrator.answer(query, use_hybrid=use_hybrid)
    elapsed = time.perf_counter() - t0

    return QueryResult(
        query            = query,
        strategy         = strategy,
        round_           = round_,
        elapsed_sec      = elapsed,
        usage            = result["usage"],
        passed_guardrail = result["passed_guardrail"],
        context          = result.get("context", "")  # <--- [修改] 提取檢索到的 context
    )


def run_benchmark() -> None:
    """
    執行完整基準測試並輸出報告。

    測試流程：
      對每個查詢 × 每種策略：
        第 1 輪：建立快取（cache_creation_input_tokens 較高）
        第 2 輪：命中快取（cache_read_input_tokens 較高，費用降低 90%）

    輸出：
      - 每輪詳細 token 統計
      - 策略 A vs B 的防護通過率與回應時間對比
      - Prompt Caching 成本節省分析（含 tiktoken 估算值）
    """
    print("=" * 72)
    print("  保險 RAG 系統 — 基準測試報告")
    print("  模型：claude sonnet")
    print("=" * 72)

    orchestrator = InsuranceRAGOrchestrator()
    all_results: list[QueryResult] = []

    for q_idx, query in enumerate(TEST_QUERIES, 1):
        print(f"\n[查詢 {q_idx}/{len(TEST_QUERIES)}] {query}")

        for strategy, use_hybrid in [("keyword", False), ("hybrid", True)]:
            label = "純關鍵字" if not use_hybrid else "混合+防護"
            for round_ in [1, 2]:
                round_label = "快取建立" if round_ == 1 else "快取命中"
                print(f"  [{label} | {round_label}]", end=" ", flush=True)

                qr = run_single_query(orchestrator, query, use_hybrid, round_)
                all_results.append(qr)

                u = qr.usage
                print(
                    f"⏱ {qr.elapsed_sec:.1f}s | "
                    f"輸入:{u.get('input_tokens',0):,} "
                    f"輸出:{u.get('output_tokens',0):,} "
                    f"快取寫:{u.get('cache_creation_input_tokens',0):,} "
                    f"快取讀:{u.get('cache_read_input_tokens',0):,} | "
                    f"費用:${qr.cost_with_cache:.6f} | "
                    f"防護:{'OK' if qr.passed_guardrail else 'NG'}"
                )

    # ── 彙總計算 ──────────────────────────────────────────────────────
    kw_r1  = [r for r in all_results if r.strategy == "keyword" and r.round_ == 1]
    kw_r2  = [r for r in all_results if r.strategy == "keyword" and r.round_ == 2]
    hyb_r1 = [r for r in all_results if r.strategy == "hybrid"  and r.round_ == 1]
    hyb_r2 = [r for r in all_results if r.strategy == "hybrid"  and r.round_ == 2]

    def total_cost(records):      return sum(r.cost_with_cache for r in records)
    def nocache_cost(records):    return sum(r.cost_without_cache for r in records)
    def pass_rate(records):       return sum(r.passed_guardrail for r in records) / len(records) * 100 if records else 0
    def avg_time(records):        return sum(r.elapsed_sec for r in records) / len(records) if records else 0
    def total_cache_read(records):return sum(r.usage.get("cache_read_input_tokens", 0) for r in records)

    # tiktoken 估算（以第一筆成功檢索到的 Context 全文來進行估算） <--- [修改] 這裡的邏輯與說明更新了
    sample_context = all_results[0].context if all_results else ""
    sample_context_tokens = estimate_tokens_tiktoken(sample_context)

    print(f"\n{'=' * 72}")
    print("  策略比較（Round 1 + Round 2 合計）")
    print(f"{'=' * 72}")

    for strategy_label, r1_set, r2_set in [
        ("純關鍵字搜尋", kw_r1, kw_r2),
        ("混合搜尋+幻覺防護", hyb_r1, hyb_r2),
    ]:
        all_s = r1_set + r2_set
        r1_cost = total_cost(r1_set)
        r2_cost = total_cost(r2_set)
        r1_nocache = nocache_cost(r1_set)
        r2_nocache = nocache_cost(r2_set)
        saving = (r1_nocache + r2_nocache) - (r1_cost + r2_cost)
        saving_pct = saving / (r1_nocache + r2_nocache) * 100 if (r1_nocache + r2_nocache) > 0 else 0

        print(f"""
┌─ {strategy_label} {'─'*(50-len(strategy_label))}┐
│  防護通過率     : {pass_rate(all_s):.0f}%
│  平均回應時間   : {avg_time(all_s):.1f} 秒
│  Round 1 費用   : ${r1_cost:.6f}  （無快取估算：${r1_nocache:.6f}）
│  Round 2 費用   : ${r2_cost:.6f}  （無快取估算：${r2_nocache:.6f}）
│  快取讀取 tokens: {total_cache_read(r2_set):,}
│  快取節省金額   : ${saving:.6f}（節省 {saving_pct:.1f}%）
└{'─'*54}┘""")

    # ── Prompt Caching 深度分析 ────────────────────────────────────
    all_r2 = kw_r2 + hyb_r2
    total_with    = total_cost(all_r2)
    total_without = nocache_cost(all_r2)
    total_saving  = total_without - total_with
    saving_ratio  = total_saving / total_without * 100 if total_without > 0 else 0

    print(f"""
{'=' * 72}
  Prompt Caching 節省分析（Round 2 快取命中輪）
{'=' * 72}
  無快取理論費用  ：${total_without:.6f}
  有快取實際費用  ：${total_with:.6f}
  節省金額        ：${total_saving:.6f}
  節省比例        ：{saving_ratio:.1f}%

  tiktoken 估算樣本（檢索上下文）：{sample_context_tokens} tokens
  ※ tiktoken 使用 cl100k_base 分詞器；Claude 分詞不同，僅供預算估算參考
  ※ 實際計費以 API usage 回傳數值為準

快取設計說明：
  ┌─────────────────────────────────────────────────┐
  │ 快取層 1：系統提示（SYSTEM_PROMPT）               │
  │   → 固定不變，所有查詢共享，長效節省              │
  │ 快取層 2：條文上下文（Retrieved Chunks）          │
  │   → 同一查詢重試時命中，多輪對話中高效復用        │
  │ 不快取：使用者查詢（每次不同）                    │
  └─────────────────────────────────────────────────┘
{'=' * 72}""")


if __name__ == "__main__":
    run_benchmark()