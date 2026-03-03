"""
主 RAG 編排模組 (Enterprise Edition for Cathay DDT)

整合完整保險問答流程（企業級強型別架構）：
  1. 混合式檢索（BM25 + 向量 + RRF + Claude 重排）
  2. Prompt Caching（系統提示 + 條文上下文均標記為可快取）
  3. Schema 強制輸出（Pydantic + Anthropic Tool Use）
  4. 幻覺防護（直接驗證結構化資料，非 Regex 解析）
  5. 最多 3 次自動重試（針對 Schema 驗證失敗或護欄攔截）

技術堆疊：
  - SDK: Anthropic Native Tools API
  - Validation: Pydantic V2
  - Caching: Ephemeral Cache Control
"""

import os
import json
from typing import Optional, List
import re  
from pydantic import BaseModel, Field

import anthropic
from dotenv import load_dotenv

from retrieval import HybridRetriever

# 載入 .env 環境變數
load_dotenv()

# ── 系統常數 ──────────────────────────────────────────────────────────
RAG_MODEL   = "claude-sonnet-4-6" # 若你的環境不支援此別名，請改回 claude-3-5-sonnet-20241022
MAX_RETRIES = 3
# Prompt Caching 標頭
CACHE_HEADER = {"anthropic-beta": "prompt-caching-2024-07-31"}

# ── Pydantic Schema 定義 (Hard Constraints) ───────────────────────────

class Citation(BaseModel):
    """單一條文引用結構"""
    article_id: str = Field(..., description="引用的條文編號，例如：'第二十七條'")
    quote: str = Field(..., description="從條文原文中摘錄的關鍵句子，必須逐字精確")

class InsuranceResponse(BaseModel):
    """
    保險理賠回答的強制結構。
    模型必須填寫此表單來回答問題，確保資料格式絕對正確。
    """
    analysis_summary: str = Field(..., description="逐步分析使用者問題與條文關聯性的內部摘要") # <-- 修改這裡
    citations: List[Citation] = Field(..., description="所有佐證答案的條文引用列表")
    answer: str = Field(..., description="給使用者的最終繁體中文回答，需包含條款細節")
    has_exclusion: bool = Field(..., description="上下文是否包含特別不保事項或除外責任")
    key_numerics: List[str] = Field(default_factory=list, description="答案中提及的所有關鍵數字（金額、天數、比例）")

# ── 系統提示 (針對 Tool Use 優化) ─────────────────────────────────────
SYSTEM_PROMPT = """你是一位專業的國泰產險條款分析師，專精於解讀「海外旅行不便險條款」。

你的任務是根據提供的「保險條款上下文」回答使用者的理賠問題。
你不能直接輸出文字，必須呼叫工具 `submit_insurance_answer` 來提交結構化的答案。

邏輯要求：
1. **事實基礎**：所有回答必須嚴格基於提供的條款原文，不可自行演繹外部知識。
2. **不保事項**：如果條款中包含「特別不保事項」或「除外責任」，必須將 `has_exclusion` 設為 True，並在答案中明確告知。
3. **引用規範**：每一個論點都必須有對應的條文引用。
4. **完整性**：回答需涵蓋申請理賠所需的文件、條件限制及賠償金額。
"""


# ════════════════════════════════════════════════════════════════════
#  幻覺防護類別 (Schema-Aware Guardrail)
# ════════════════════════════════════════════════════════════════════


class HallucinationGuardrail:
    """
    確定性幻覺防護器 (物件導向版)

    直接針對 Pydantic 物件進行驗證，不再依賴脆弱的 Regex 解析。
    新增：數值一致性檢查 (Numeric Consistency Check)
    """

    def check_citations(
        self,
        response: InsuranceResponse,
        metadata: list[dict],
    ) -> tuple[bool, str]:
        """驗證引用條文是否存在於檢索結果中"""
        if not response.citations:
            return True, "無引用"

        valid_ids = {m["article_id"] for m in metadata}
        invalid_ids = []

        for cit in response.citations:
            if cit.article_id not in valid_ids:
                invalid_ids.append(cit.article_id)

        if invalid_ids:
            return False, f"引用了未檢索到的條文（可能為幻覺）：{', '.join(invalid_ids)}"

        return True, "引用驗證通過"

    def check_exclusions(
        self,
        context: str,
        response: InsuranceResponse,
    ) -> tuple[bool, str]:
        """驗證是否正確處理不保事項"""
        exclusion_keywords = [
            "特別不保事項", "不保事項", "除外責任",
            "不在保險範圍", "不予理賠",
        ]
        context_has_exclusion = any(kw in context for kw in exclusion_keywords)

        if context_has_exclusion:
            if not response.has_exclusion:
                return False, "檢索到的條文含不保事項，但 has_exclusion 欄位錯誤標記為 False"
            
            answer_mentions = any(kw in response.answer for kw in exclusion_keywords)
            if not answer_mentions:
                return False, "條文含不保事項，但回答中未明確提示使用者"

        return True, "不保事項檢查通過"

    def check_numerics(
            self,
            context: str,
            response: InsuranceResponse
        ) -> tuple[bool, str]:
            """
            [新增功能] 數值防護閘門
            邏輯：回答與引用句中出現的所有阿拉伯數字，都必須在條文原文中找得到。
            防止：將「4小時」捏造成「6小時」、捏造賠償金額等。
            """
            pattern = r'\d+(?:,\d{3})*(?:\.\d+)?'

            # 1. 提取原文中的所有數字集合
            context_nums = set(re.findall(pattern, context))

            # 2. 將 answer 與所有引用的 quote 合併，進行全面掃描
            text_to_check = response.answer
            if response.citations:
                # 將所有 quote 串接起來一起檢查
                quotes = " ".join([cit.quote for cit in response.citations])
                text_to_check += " " + quotes

            # 3. 提取最終生成內容中的所有數字集合
            answer_nums = set(re.findall(pattern, text_to_check))

            # 4. 找出「回答/引用有，但原文沒有」的數字 (即：憑空捏造的數字)
            hallucinated_nums = answer_nums - context_nums

            real_errors = []
            for num in hallucinated_nums:
                real_errors.append(num)

            if real_errors:
                return False, f"數值檢核失敗：回覆或引用中出現了原文未提及的數字 {real_errors}（疑似捏造金額或時數）"

            return True, "數值驗證通過"

    def validate(
        self,
        response: InsuranceResponse,
        context : str,
        metadata: list[dict],
    ) -> tuple[bool, str]:
        """執行所有防護驗證"""
        checks = [
            self.check_citations(response, metadata),
            self.check_exclusions(context, response),
            self.check_numerics(context, response)  # <--- 加入這一行
        ]

        for passed, reason in checks:
            if not passed:
                return False, reason

        return True, "所有防護檢查通過"


# ════════════════════════════════════════════════════════════════════
#  主 RAG 編排器 (Tool Use 版)
# ════════════════════════════════════════════════════════════════════

class InsuranceRAGOrchestrator:
    """
    保險 RAG 主編排器 (Schema Enforcement)
    """

    def __init__(self, max_retries: int = MAX_RETRIES):
        self._client     = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self._retriever  = HybridRetriever()
        self._guardrail  = HallucinationGuardrail()
        self._max_retries = max_retries

    def _build_context(self, chunks: list[dict]) -> str:
        parts = []
        for chunk in chunks:
            article_id = chunk["metadata"]["article_id"]
            content    = chunk["document"]
            parts.append(f"【{article_id}】\n{content}")
        return "\n\n---\n\n".join(parts)

    def _get_tool_definition(self) -> dict:
        """產生符合 Anthropic 格式的工具定義"""
        return {
            "name": "submit_insurance_answer",
            "description": "提交保險理賠問題的最終結構化答案",
            "input_schema": InsuranceResponse.model_json_schema()
        }

    def answer(
        self,
        query: str,
        use_hybrid: bool = True,
    ) -> dict:
        """執行完整 RAG 流程"""
        
        # 1. 檢索
        print(f"[編排] 開始檢索：{query}")
        if use_hybrid:
            chunks = self._retriever.retrieve(query, top_k=5, use_rerank=True)
        else:
            chunks = self._retriever.keyword_only(query, top_k=5)

        # ── 新增：空結果防護閘門 (No-Context Guard) ─────────────────────────
        # 如果檢索不到任何結果（可能是資料庫連線失敗或完全無關的關鍵字）
        # 直接回傳錯誤訊息，不要浪費 Token 呼叫 LLM
        if not chunks:
            print("[編排] 檢索結果為空，中止生成，直接回覆無法查詢。")
            return {
                "answer": "抱歉，在目前的保險條款資料庫中找不到與您問題相關的資訊，無法提供準確理賠分析。請嘗試更換關鍵字或詢問其他條款內容。",
                "usage": {}, # 無使用量
                "passed_guardrail": False,
                "attempt": 0,
                "context": ""
            }
        # ────────────────────────────────────────────────────────────────

        context  = self._build_context(chunks)
        metadata = [c["metadata"] for c in chunks]

        # 2. 準備 Messages 與 Cache
        system_with_cache = [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        messages = [
            {"role": "user", "content": [
                {
                    "type": "text", 
                    "text": f"條款上下文（已快取）：\n\n{context}",
                    "cache_control": {"type": "ephemeral"}
                },
                {"type": "text", "text": f"\n使用者問題：{query}"}
            ]}
        ]

        tool_def = self._get_tool_definition()
        
        parsed_response = None
        usage = {}
        last_error = None
        
        # 3. 呼叫迴圈
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._client.messages.create(
                    model=RAG_MODEL,
                    max_tokens=2048,
                    system=system_with_cache,
                    messages=messages,
                    tools=[tool_def],
                    tool_choice={"type": "tool", "name": "submit_insurance_answer"}, # 強制使用工具
                    extra_headers=CACHE_HEADER
                )

                # 更新 Usage
                usage = {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "cache_creation_input_tokens": getattr(response.usage, "cache_creation_input_tokens", 0),
                    "cache_read_input_tokens": getattr(response.usage, "cache_read_input_tokens", 0),
                }

                # 4. 解析工具輸出
                if response.content and response.content[0].type == 'tool_use':
                    tool_use = response.content[0]
                    tool_input = tool_use.input
                    
                    # 轉換為 Pydantic 物件 (Schema Validation)
                    try:
                        parsed_response = InsuranceResponse(**tool_input)
                    except Exception as e:
                        print(f"[Schema] 結構驗證失敗：{e}")
                        messages.append({"role": "assistant", "content": response.content})
                        messages.append({
                            "role": "user", 
                            "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "content": f"Schema Error: {str(e)}", "is_error": True}]
                        })
                        continue

                    # 5. 執行護欄 (Logic Validation)
                    passed, reason = self._guardrail.validate(parsed_response, context, metadata)
                    
                    if passed:
                        # print(f"[編排] 第 {attempt} 次嘗試通過驗證 (OK)")
                        break
                    else:
                        print(f"[編排] 第 {attempt} 次護欄攔截：{reason}")
                        last_error = reason
                        # 將錯誤回饋給模型進行重試
                        messages.append({"role": "assistant", "content": response.content})
                        messages.append({
                            "role": "user",
                            "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "content": f"Guardrail Check Failed: {reason}. Please fix your answer.", "is_error": True}]
                        })
                else:
                    print("[編排] 模型未呼叫工具，強制重試")
                    messages.append({"role": "assistant", "content": response.content})
                    messages.append({"role": "user", "content": "Error: You MUST use the 'submit_insurance_answer' tool."})

            except Exception as e:
                print(f"[編排] 系統錯誤：{e}")
                if attempt == self._max_retries: 
                    break

        # 6. 回傳結果
        if parsed_response:
            return {
                "answer": parsed_response.answer, 
                "answer_object": parsed_response, 
                "usage": usage,
                "passed_guardrail": True if parsed_response and not last_error else False,
                "attempt": attempt,
                "context": context
            }
        else:
            return {
                "answer": f"抱歉，系統經過 {self._max_retries} 次嘗試仍無法生成通過驗證的回答。最後錯誤：{last_error}",
                "usage": usage,
                "passed_guardrail": False,
                "attempt": attempt,
                "context": context
            }

# ── 國泰產險指定測試 (Example QA) ──────────────────────────────────────

if __name__ == "__main__":
    orchestrator = InsuranceRAGOrchestrator()

    # 國泰指定的測試問題
    cathay_test_queries = [
        "什麼情況下可以申請旅遊延誤賠償？",
        "行李遺失後應該如何申請理賠？",
        "哪些原因屬於不可理賠範圍？"
    ]

    print(f"{'='*20} 國泰產險 RAG 測試開始 {'='*20}")

    for i, query in enumerate(cathay_test_queries, 1):
        print(f"\n[Q{i}] 問題：{query}")
        print("-" * 60)

        result = orchestrator.answer(query)
        
        if "answer_object" in result:
            obj = result["answer_object"]
            print(f"【回答】\n{obj.answer}")
            print(f"\n【引用條款】")
            for cit in obj.citations:
                print(f" • {cit.article_id}")
            
            if obj.has_exclusion:
                print("\n⚠️ 注意：本題涉及特別不保事項或除外責任")
        else:
            print(result["answer"])

        u = result["usage"]
        print(f"\n(Cost Info: In {u.get('input_tokens',0)} / Cache {u.get('cache_read_input_tokens',0)})")
        print("=" * 60)